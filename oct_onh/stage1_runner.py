import argparse
import json
from pathlib import Path

from oct_onh import onh3d_case_export
from oct_onh import volume_alignment
from oct_onh import volume_geometry as volume_pipeline
from oct_onh.excel_manifest import ManifestCase
from oct_onh.workflow_contract import (
    STAGE1_SCHEMA_VERSION,
    build_failure_payload,
    complete_status,
    fail_status,
    is_stage_complete,
    load_json_config,
    now_timestamp,
    read_json,
    read_status,
    relative_path,
    resolve_data_root,
    resolve_stage1_root,
    resolve_weights_root,
    start_status,
    stage1_layout,
    write_failure,
    write_json,
)


def _required_stage1_artifacts(stage1_root: Path) -> list[Path]:
    paths = stage1_layout(stage1_root)
    return [
        paths['stage1_results'],
        paths['volume_geometry_ready'],
        paths['volume_geometry_aligned'],
        paths['onh3d_case'],
        paths['volume_geometry_qc_top'],
        paths['volume_geometry_qc_oblique'],
        paths['volume_geometry_qc_side'],
    ]


def _normalize_manifest_case(manifest_case) -> ManifestCase | None:
    if manifest_case is None:
        return None
    if isinstance(manifest_case, ManifestCase):
        return manifest_case
    if isinstance(manifest_case, dict):
        return ManifestCase(**manifest_case)
    raise TypeError(f'Unsupported manifest_case type: {type(manifest_case)!r}')


def _center_coordinates(image_shape: tuple[int, int]) -> tuple[float, float]:
    image_height, image_width = image_shape
    return float(image_width / 2), float(image_height / 2)


def _build_stage1_slice_summaries(slice_results: list[dict]) -> list[dict]:
    return [
        {
            'slice_stem': item['slice_stem'],
            'filename': item['filename'],
            'source_slice_index_1based': item['source_slice_index_1based'],
            'array_slice_index_0based': item['array_slice_index_0based'],
            'processed_order': item['processed_order'],
            'geometry_status': 'geometry_ready',
        }
        for item in slice_results
    ]


def run_stage1(
    *,
    manifest_case=None,
    group_root=None,
    stage1_root=None,
    nnunet_results_root=None,
    force: bool = False,
    group_directory_map=None,
) -> dict:
    manifest_case = _normalize_manifest_case(manifest_case)
    if manifest_case is None:
        raise volume_pipeline.CoordinateExportError('512-only Stage1 requires a manifest_case.')
    if not volume_pipeline._is_volume_manifest_case(manifest_case):
        raise volume_pipeline.CoordinateExportError(
            '512-only Stage1 requires both disc_I and disc_U so the manifest resolves a DICOM disc slice range.'
        )
    if group_root is None:
        raise volume_pipeline.CoordinateExportError('512-only Stage1 requires a group_root.')

    stage1_root_path = resolve_stage1_root(stage1_root)
    paths = stage1_layout(stage1_root_path)
    running_status = None

    if not force and is_stage_complete(paths['status'], _required_stage1_artifacts(stage1_root_path)):
        status_payload = read_status(paths['status']) or {}
        stage1_results_payload = read_json(paths['stage1_results']) if paths['stage1_results'].exists() else {}
        return {
            'workflow_stage': 'stage1',
            'workflow_mode': '512_direct_geometry',
            'case_id': status_payload.get('case_id', manifest_case.case_id),
            'case_key': status_payload.get('case_key', manifest_case.case_id),
            'input_kind': 'volume_512_dicom',
            'stage1_root': str(stage1_root_path),
            'stage1_results_path': str(paths['stage1_results']),
            'volume_geometry_ready_path': str(paths['volume_geometry_ready']),
            'volume_geometry_aligned_path': str(paths['volume_geometry_aligned']),
            'onh3d_case_path': str(paths['onh3d_case']),
            'onh3d_case_export_status': stage1_results_payload.get('onh3d_case_export_status'),
            'preferred_stage3_input_path': str(paths['onh3d_case']),
            'status_path': str(paths['status']),
            'failure_path': str(paths['failure']),
            'skipped': True,
            'skip_reason': 'already_completed',
        }

    try:
        volume_bundle = volume_pipeline.load_volume_geometry_bundle(
            manifest_case=manifest_case,
            group_root=Path(group_root).expanduser().resolve(),
            group_directory_map=group_directory_map,
        )
        case = volume_bundle.case
        running_status = start_status(paths['status'], case.case_id, case.case_key, 'stage1')

        volume_pipeline.verify_workflow_dependencies()
        weights_root = resolve_weights_root(nnunet_results_root)
        weights_path = volume_pipeline._resolve_workflow_weights_path(weights_root)
        segmentation, inference_runtime = volume_pipeline._run_inference_on_image_stack(
            volume_bundle.processed_stack,
            weights_path,
            prefer_cuda=True,
            return_runtime_info=True,
        )
        volume_pipeline._validate_segmentation_shape(
            segmentation,
            case.image_shape[0],
            case.image_shape[1],
            len(case.slices),
        )

        extraction_start = volume_pipeline.time.perf_counter()
        slice_results = []
        for slice_case, preprocessing_item, original_image, mask_2d in zip(
            case.slices,
            volume_bundle.preprocessing,
            volume_bundle.processed_stack,
            segmentation,
        ):
            slice_results.append(
                volume_pipeline._extract_volume_geometry_slice(
                    slice_case=slice_case,
                    preprocessing_item=preprocessing_item,
                    mask_2d=mask_2d,
                    original_image=original_image,
                    spacing_metadata=volume_bundle.spacing_metadata,
                )
            )
        extraction_seconds = volume_pipeline.time.perf_counter() - extraction_start

        assembly_start = volume_pipeline.time.perf_counter()
        timings = {
            **volume_bundle.timings,
            'model_inference_seconds': inference_runtime.pop('forward_seconds'),
            'postprocessing_geometry_extraction_seconds': extraction_seconds,
        }
        geometry_artifact = volume_pipeline.build_volume_geometry_artifact(
            case=case,
            slice_results=slice_results,
            spacing_metadata=volume_bundle.spacing_metadata,
            manifest_case=manifest_case,
            inference_runtime=inference_runtime,
            timings=timings,
        )
        timings['geometry_assembly_seconds'] = volume_pipeline.time.perf_counter() - assembly_start
        geometry_artifact['timings'] = {
            **timings,
            'geometry_assembly_seconds': timings['geometry_assembly_seconds'],
        }

        write_json(paths['volume_geometry_ready'], geometry_artifact, compact=False)
        alignment_start = volume_pipeline.time.perf_counter()
        aligned_artifact = volume_alignment.derive_aligned_geometry_artifact(
            ready_artifact_path=paths['volume_geometry_ready'],
            aligned_artifact_path=paths['volume_geometry_aligned'],
            qc_paths={
                'top': paths['volume_geometry_qc_top'],
                'oblique': paths['volume_geometry_qc_oblique'],
                'side': paths['volume_geometry_qc_side'],
            },
        )
        alignment_seconds = volume_pipeline.time.perf_counter() - alignment_start
        onh3d_export_start = volume_pipeline.time.perf_counter()
        onh3d_case_artifact = onh3d_case_export.derive_onh3d_case_artifact(
            ready_artifact_path=paths['volume_geometry_ready'],
            aligned_artifact_path=paths['volume_geometry_aligned'],
            onh3d_case_path=paths['onh3d_case'],
        )
        onh3d_export_seconds = volume_pipeline.time.perf_counter() - onh3d_export_start

        image_height, image_width = case.image_shape
        x_center, y_center = _center_coordinates(case.image_shape)
        stage1_results = {
            'schema_version': STAGE1_SCHEMA_VERSION,
            'workflow_stage': 'stage1',
            'workflow_mode': '512_direct_geometry',
            'case_id': case.case_id,
            'case_key': case.case_key,
            'patient_name': case.patient_name,
            'patient_id': case.patient_id,
            'laterality': case.laterality,
            'diagnosis': case.diagnosis,
            'stage': case.stage,
            'sex_code': manifest_case.sex_code,
            'age': manifest_case.age,
            'cct': manifest_case.cct,
            'signal_strength': manifest_case.signal_strength,
            'ad': manifest_case.ad,
            'axial_length': manifest_case.axial_length,
            'md': manifest_case.md,
            'psd': manifest_case.psd,
            'vfi': manifest_case.vfi,
            'source_excel': manifest_case.source_excel,
            'source_excel_basename': manifest_case.source_excel_basename,
            'source_row_index': manifest_case.source_row_index,
            'source': 'nnunet_volume_geometry_inference',
            'input_kind': case.input_kind,
            'slice_count': len(slice_results),
            'image_width': int(image_width),
            'image_height': int(image_height),
            'x_center': x_center,
            'y_center': y_center,
            'pixel_grid_consistent': case.pixel_grid_consistent,
            'slice_stems': case.slice_stems,
            'slice_filenames': case.slice_filenames,
            'identity_hints': case.identity_hints,
            'disc_slice_start': case.disc_slice_start,
            'disc_slice_end': case.disc_slice_end,
            'array_slice_start': case.array_slice_start,
            'array_slice_end': case.array_slice_end,
            'source_volume_slice_count': case.source_volume_slice_count,
            'resolved_volume_path': str(case.resolved_volume_path),
            'resolved_volume_filename': case.resolved_volume_path.name,
            'physical_3d_status': geometry_artifact['physical_3d_status'],
            'preferred_stage3_input': {
                'artifact_kind': 'onh3d_case',
                'path': relative_path(stage1_root_path, paths['onh3d_case']),
                'export_status': onh3d_case_artifact['export_status'],
                'consumer': 'stage3',
                'relationship': 'stage12_to_stage3_canonical_handoff',
            },
            'artifacts': {
                'volume_geometry_ready': relative_path(stage1_root_path, paths['volume_geometry_ready']),
                'volume_geometry_aligned': relative_path(stage1_root_path, paths['volume_geometry_aligned']),
                'onh3d_case': relative_path(stage1_root_path, paths['onh3d_case']),
                'volume_geometry_qc_top': relative_path(stage1_root_path, paths['volume_geometry_qc_top']),
                'volume_geometry_qc_oblique': relative_path(stage1_root_path, paths['volume_geometry_qc_oblique']),
                'volume_geometry_qc_side': relative_path(stage1_root_path, paths['volume_geometry_qc_side']),
                'status': relative_path(stage1_root_path, paths['status']),
            },
            'timings': {
                **geometry_artifact['timings'],
                'alignment_seconds': alignment_seconds,
                'onh3d_case_export_seconds': onh3d_export_seconds,
            },
            'inference_runtime': geometry_artifact['inference_runtime'],
            'render_space': aligned_artifact['render_space'],
            'onh3d_case_export_status': onh3d_case_artifact['export_status'],
            'slices': _build_stage1_slice_summaries(slice_results),
            'provenance': {
                'group_root': str(Path(group_root).expanduser().resolve()),
                'resolved_volume_path_debug': str(case.resolved_volume_path),
                'generated_at': now_timestamp(),
            },
        }
        write_json(paths['stage1_results'], stage1_results, compact=False)
        complete_status(paths['status'], running_status)
        if paths['failure'].exists():
            paths['failure'].unlink()

        return {
            'workflow_stage': 'stage1',
            'workflow_mode': '512_direct_geometry',
            'case_id': case.case_id,
            'case_key': case.case_key,
            'input_kind': case.input_kind,
            'patient_name': case.patient_name,
            'laterality': case.laterality,
            'diagnosis': case.diagnosis,
            'stage': case.stage,
            'stage1_root': str(stage1_root_path),
            'stage1_results_path': str(paths['stage1_results']),
            'volume_geometry_ready_path': str(paths['volume_geometry_ready']),
            'volume_geometry_aligned_path': str(paths['volume_geometry_aligned']),
            'onh3d_case_path': str(paths['onh3d_case']),
            'onh3d_case_export_status': onh3d_case_artifact['export_status'],
            'preferred_stage3_input_path': str(paths['onh3d_case']),
            'status_path': str(paths['status']),
            'failure_path': str(paths['failure']),
            'resolved_volume_path': str(case.resolved_volume_path),
            'skipped': False,
        }
    except Exception as exc:
        fail_status(paths['status'], running_status, manifest_case.case_id, manifest_case.case_id, 'stage1', str(exc))
        write_failure(
            paths['failure'],
            build_failure_payload(
                case_id=manifest_case.case_id,
                case_key=manifest_case.case_id,
                stage='stage1',
                error=exc,
                context={
                    'group_root': str(Path(group_root).expanduser().resolve()) if group_root is not None else None,
                    'stage1_root': str(stage1_root_path),
                    'nnunet_results_root': str(resolve_weights_root(nnunet_results_root)),
                    'manifest_case': manifest_case.asdict(),
                },
            ),
        )
        raise


def _resolve_cli_paths(args) -> dict:
    config = load_json_config(args.config)
    return {
        'excel_files': args.excel_file or config.get('excel_files'),
        'excel_dir': args.excel_dir if args.excel_dir is not None else config.get('excel_dir'),
        'group_root': args.group_root if args.group_root is not None else config.get('group_root') or str(resolve_data_root()),
        'group_directory_map': config.get('group_directory_map'),
        'stage1_root': args.stage1_root if args.stage1_root is not None else config.get('stage1_root'),
        'stage1_root_template': args.stage1_root_template if args.stage1_root_template is not None else config.get('stage1_root_template'),
        'nnunet_results_root': args.nnunet_results_root if args.nnunet_results_root is not None else config.get('nnunet_results_root') or str(resolve_weights_root()),
        'max_cases': args.max_cases if args.max_cases is not None else config.get('max_cases'),
        'force': bool(args.force if args.force is not None else config.get('force', False)),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run the 512-only Stage1 direct-to-3D workflow from Excel manifest rows.')
    parser.add_argument('--config', default=None)
    parser.add_argument('--excel-file', action='append', default=None)
    parser.add_argument('--excel-dir', default=None)
    parser.add_argument('--group-root', default=None)
    parser.add_argument('--stage1-root', default=None)
    parser.add_argument('--stage1-root-template', default=None)
    parser.add_argument('--nnunet-results-root', default=None)
    parser.add_argument('--max-cases', type=int, default=None)
    parser.add_argument('--force', action='store_true', default=None)
    args = parser.parse_args(argv)

    try:
        from oct_onh.batch_runner import run_stage1_batch

        result = run_stage1_batch(**_resolve_cli_paths(args))
    except (volume_pipeline.CoordinateExportError, volume_pipeline.SegmentationSourceError, FileNotFoundError, ValueError) as exc:
        print(f'ERROR: {exc}')
        return 1

    print(json.dumps(result, indent=2))
    return 1 if result['failure_count'] else 0
