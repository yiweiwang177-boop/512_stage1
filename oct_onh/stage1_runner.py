import argparse
import json
import os
import shutil
import warnings
from pathlib import Path

import numpy as np

from oct_onh import export_coordinates as workflow_shared
from oct_onh.excel_manifest import ManifestCase
from oct_onh.workflow_contract import (
    DEFAULT_CONFIG_PATH,
    STAGE1_SCHEMA_VERSION,
    complete_status,
    fail_status,
    is_stage_complete,
    load_json_config,
    now_timestamp,
    qc_image_path,
    read_status,
    relative_path,
    resolve_input_root,
    resolve_stage1_root,
    resolve_weights_root,
    review_image_path,
    review_json_path,
    stage1_layout,
    start_status,
    write_failure,
    write_json,
    write_labelme_review_json,
    write_low_conf_summary,
    write_qc_selection,
    build_failure_payload,
)


def _copy_review_bundle_image(source_path: Path, destination_path: Path) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, destination_path)


def _required_stage1_artifacts(stage1_root: Path) -> list[Path]:
    paths = stage1_layout(stage1_root)
    return [
        paths['stage1_results'],
        paths['segmentation_stack'],
        paths['low_conf_summary'],
        paths['qc_selection'],
    ]


def _required_stage1_artifacts_for_mode(stage1_root: Path, metadata_only: bool) -> list[Path]:
    if metadata_only:
        paths = stage1_layout(stage1_root)
        return [paths['stage1_results'], paths['volume_geometry_ready']]
    return _required_stage1_artifacts(stage1_root)


def _normalize_manifest_case(manifest_case) -> ManifestCase | None:
    if manifest_case is None:
        return None
    if isinstance(manifest_case, ManifestCase):
        return manifest_case
    if isinstance(manifest_case, dict):
        return ManifestCase(**manifest_case)
    raise TypeError(f'Unsupported manifest_case type: {type(manifest_case)!r}')


def _stage1_angle_deg(slice_case) -> float:
    for key in ('angle_deg', 'angle', 'angle_degree'):
        value = slice_case.metadata.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return float((slice_case.scan_index - 1) * 15.0)


def _stage1_angle_source(slice_case) -> str:
    for key in ('angle_deg', 'angle', 'angle_degree'):
        if isinstance(slice_case.metadata.get(key), (int, float)):
            return 'metadata'
    return 'fixed_12'


def _center_coordinates(image_shape: tuple[int, int]) -> tuple[float, float]:
    image_height, image_width = image_shape
    return float(image_width / 2), float(image_height / 2)


def _build_volume_stage1_summary_slices(slice_results: list[dict]) -> list[dict]:
    return [
        {
            'slice_stem': item['slice_stem'],
            'filename': item['filename'],
            'source_slice_index_1based': item['source_slice_index_1based'],
            'array_slice_index_0based': item['array_slice_index_0based'],
            'processed_order': item['processed_order'],
            'structural_status': 'geometry_ready',
        }
        for item in slice_results
    ]


def _review_points_from_structural(structural_result: dict) -> dict:
    bmo_endpoints = structural_result.get('bmo_endpoints')
    if not bmo_endpoints or bmo_endpoints.get('left') is None or bmo_endpoints.get('right') is None:
        raise workflow_shared.CoordinateExportError(
            f'Missing BMO endpoints for 4-point review on slice {structural_result["slice_stem"]}.'
        )
    return {
        'left_endpoint': structural_result['left_endpoint_auto'],
        'right_endpoint': structural_result['right_endpoint_auto'],
        'bmo_left': bmo_endpoints['left'],
        'bmo_right': bmo_endpoints['right'],
    }


def _build_stage1_slice_entry(structural_result: dict, preprocessing: dict, stage1_root: Path, slice_case) -> dict:
    slice_stem = structural_result['slice_stem']
    review_png = review_image_path(stage1_root, slice_stem)
    review_json = review_json_path(stage1_root, slice_stem)
    angle_source = _stage1_angle_source(slice_case)
    return {
        'stem': slice_stem,
        'slice_stem': slice_stem,
        'filename': slice_case.filename,
        'original_filename': slice_case.original_filename,
        'weicai_filename': slice_case.weicai_filename,
        'case_key': slice_case.case_key,
        'scan_index': int(slice_case.scan_index),
        'scan_id': structural_result['scan_id'],
        'scan_type': structural_result['scan_type'],
        'image_shape': structural_result['image_shape'],
        'angle_deg': _stage1_angle_deg(slice_case),
        'metadata_present': slice_case.metadata_present,
        'ordering_source': angle_source,
        'review_bundle': {
            'image_file': relative_path(stage1_root, review_png),
            'json_file': relative_path(stage1_root, review_json),
        },
        'structural_payload': {
            'ilm': structural_result['ilm'],
            'rnfl_top': structural_result['rnfl_top'],
            'rnfl_bottom': structural_result['rnfl_bottom'],
            'bmo_endpoints': structural_result['bmo_endpoints'],
            'bmo_source': structural_result['bmo_source'],
        },
        'endpoint_detection': {
            'auto': {
                'left': structural_result['left_endpoint_auto'],
                'right': structural_result['right_endpoint_auto'],
            },
            'confidence': {
                'flag': structural_result['auto_confidence_flag'],
                'score': structural_result['auto_confidence_score'],
                'reason': structural_result['auto_confidence_reason'],
            },
            'diagnostics': structural_result['endpoint_diagnostics'],
        },
        'preprocessing': preprocessing,
    }


def _build_low_conf_summary(case, slice_entries: list[dict]) -> dict:
    return {
        'schema_version': STAGE1_SCHEMA_VERSION,
        'case_id': case.case_id,
        'case_key': case.case_key,
        'patient_name': case.patient_name,
        'laterality': case.laterality,
        'diagnosis': case.diagnosis,
        'stage': case.stage,
        'slice_count': len(slice_entries),
        'low_confidence_slices': [
            {
                'slice_stem': item['slice_stem'],
                'stem': item['slice_stem'],
                'filename': item['filename'],
                'scan_index': item['scan_index'],
                'scan_id': item['scan_id'],
                'reason': item['endpoint_detection']['confidence']['reason'],
                'score': item['endpoint_detection']['confidence']['score'],
                'diagnostics': item['endpoint_detection']['diagnostics'],
                'review_json': item['review_bundle']['json_file'],
            }
            for item in slice_entries
            if item['endpoint_detection']['confidence']['flag'] == 'low'
        ],
    }


def _select_random_sample(case, slice_entries: list[dict]) -> dict:
    selection_index = workflow_shared.random.Random(f'{case.case_id}:qc').randrange(len(slice_entries))
    return slice_entries[selection_index]


def _select_low_confidence_sample(random_sample: dict, low_conf_summary: dict) -> dict | None:
    candidates = sorted(
        low_conf_summary.get('low_confidence_slices', []),
        key=lambda item: (float(item['score']), item['slice_stem']),
    )
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    for candidate in candidates:
        if candidate['slice_stem'] != random_sample['slice_stem']:
            return candidate
    return candidates[0]


def _build_qc_candidate(slice_entry: dict, original_path: Path, selection_reason: str) -> dict:
    structural = slice_entry['structural_payload']
    bmo_endpoints = structural['bmo_endpoints']
    fallback_bmo = {'left': [0, 0], 'right': [0, 0]}
    width_mm = float(abs((bmo_endpoints or fallback_bmo)['right'][0] - (bmo_endpoints or fallback_bmo)['left'][0]))
    return {
        'scan_id': slice_entry['scan_id'],
        'width_mm': width_mm,
        'ilm': structural['ilm'],
        'rnfl_top': structural['rnfl_top'],
        'rnfl_bottom': structural['rnfl_bottom'],
        'bmo_endpoints': bmo_endpoints,
        'scan_image_path': str(original_path),
        'selection_reason': selection_reason,
    }


def _render_qc_outputs(case, slice_entries: list[dict], stage1_root: Path, low_conf_summary: dict) -> dict:
    stage1_paths = stage1_layout(stage1_root)
    stage1_paths['qc_dir'].mkdir(parents=True, exist_ok=True)
    original_paths_by_stem = {slice_case.slice_stem: slice_case.original_path for slice_case in case.slices}
    slice_entries_by_stem = {item['slice_stem']: item for item in slice_entries}

    random_sample = _select_random_sample(case, slice_entries)
    random_qc_path = qc_image_path(stage1_root, random_sample['slice_stem'], 'random')
    workflow_shared._render_qc_image(
        _build_qc_candidate(
            random_sample,
            original_paths_by_stem[random_sample['slice_stem']],
            'Deterministic pseudo-random QC slice for general workflow sanity check.',
        ),
        random_qc_path,
    )

    low_conf_sample = _select_low_confidence_sample(random_sample, low_conf_summary)
    low_conf_qc_path = None
    if low_conf_sample is not None:
        low_conf_entry = slice_entries_by_stem[low_conf_sample['slice_stem']]
        low_conf_qc_path = qc_image_path(stage1_root, low_conf_sample['slice_stem'], 'low_conf')
        workflow_shared._render_qc_image(
            _build_qc_candidate(
                low_conf_entry,
                original_paths_by_stem[low_conf_sample['slice_stem']],
                'Lowest-confidence QC slice for targeted review.',
            ),
            low_conf_qc_path,
        )

    qc_manifest = {
        'schema_version': STAGE1_SCHEMA_VERSION,
        'case_id': case.case_id,
        'case_key': case.case_key,
        'matched_stems': case.ordered_stems,
        'matched_filenames': case.ordered_filenames,
        'random_sample': {
            'slice_stem': random_sample['slice_stem'],
            'stem': random_sample['slice_stem'],
            'scan_index': random_sample['scan_index'],
            'scan_id': random_sample['scan_id'],
            'qc_image': relative_path(stage1_root, random_qc_path),
            'reason': 'deterministic_pseudo_random',
        },
        'low_confidence_sample': None,
    }
    if low_conf_sample is not None and low_conf_qc_path is not None:
        qc_manifest['low_confidence_sample'] = {
            'slice_stem': low_conf_sample['slice_stem'],
            'stem': low_conf_sample['slice_stem'],
            'scan_index': low_conf_sample['scan_index'],
            'scan_id': low_conf_sample['scan_id'],
            'score': low_conf_sample['score'],
            'reason': low_conf_sample['reason'],
            'qc_image': relative_path(stage1_root, low_conf_qc_path),
        }
    write_qc_selection(stage1_root, qc_manifest)
    return qc_manifest


def run_stage1(
    input_root=None,
    stage1_root=None,
    nnunet_results_root=None,
    force: bool = False,
    manifest_case=None,
    group_root=None,
    group_directory_map=None,
) -> dict:
    if group_directory_map is not None:
        warnings.warn(
            'group_directory_map is deprecated and no longer required by the cloud main path.',
            DeprecationWarning,
            stacklevel=2,
        )
    stage1_root_path = resolve_stage1_root(stage1_root)
    paths = stage1_layout(stage1_root_path)
    manifest_case = _normalize_manifest_case(manifest_case)
    metadata_only_volume = workflow_shared._is_volume_manifest_case(manifest_case)
    input_root_path = resolve_input_root(input_root) if input_root is not None else None
    case_id_hint = manifest_case.case_id if manifest_case is not None else (
        input_root_path.parent.name if input_root_path is not None and input_root_path.name == 'input' else (input_root_path.name if input_root_path is not None else stage1_root_path.name)
    )
    running_status = None

    if not force and is_stage_complete(paths['status'], _required_stage1_artifacts_for_mode(stage1_root_path, metadata_only_volume)):
        status_payload = read_status(paths['status']) or {}
        return {
            'workflow_stage': 'stage1',
            'case_id': status_payload.get('case_id', case_id_hint),
            'case_key': status_payload.get('case_key'),
            'input_kind': 'volume_512_dicom' if metadata_only_volume else 'radial_12_jpg',
            'stage1_root': str(stage1_root_path),
            'stage1_results_path': str(paths['stage1_results']),
            'volume_geometry_ready_path': str(paths['volume_geometry_ready']) if metadata_only_volume else None,
            'segmentation_stack_path': None if metadata_only_volume else str(paths['segmentation_stack']),
            'low_conf_summary_path': None if metadata_only_volume else str(paths['low_conf_summary']),
            'low_conf_stems_path': None if metadata_only_volume else str(paths['low_conf_stems']),
            'review_bundle_dir': None if metadata_only_volume else str(paths['review_bundle_dir']),
            'qc_selection_path': None if metadata_only_volume else str(paths['qc_selection']),
            'status_path': str(paths['status']),
            'skipped': True,
            'skip_reason': 'already_completed',
        }

    try:
        volume_bundle = None
        if metadata_only_volume:
            if manifest_case is None:
                raise workflow_shared.CoordinateExportError('512 direct geometry requires a manifest_case.')
            if group_root is None:
                raise workflow_shared.CoordinateExportError('Manifest-driven Stage1 requires a group_root.')
            volume_bundle = workflow_shared.load_volume_geometry_bundle(
                manifest_case=manifest_case,
                group_root=Path(group_root).expanduser().resolve(),
                group_directory_map=group_directory_map,
            )
            case = volume_bundle.case
        else:
            case = workflow_shared._load_xu_lingxi_case(
                input_root=input_root_path,
                manifest_case=manifest_case,
                group_root=group_root,
                group_directory_map=group_directory_map,
            )
        running_status = start_status(paths['status'], case.case_id, case.case_key, 'stage1')
        if case.input_kind == 'volume_512_dicom':
            if volume_bundle is None:
                raise workflow_shared.CoordinateExportError('Missing 512 volume bundle for direct geometry workflow.')
            workflow_shared.verify_workflow_dependencies()
            weights_root = resolve_weights_root(nnunet_results_root)
            weights_path = workflow_shared._resolve_workflow_weights_path(weights_root)
            segmentation, inference_runtime = workflow_shared._run_inference_on_image_stack(
                volume_bundle.processed_stack,
                weights_path,
                prefer_cuda=True,
                return_runtime_info=True,
            )
            workflow_shared._validate_segmentation_shape(
                segmentation,
                case.image_shape[0],
                case.image_shape[1],
                len(case.slices),
            )
            extraction_start = workflow_shared.time.perf_counter()
            slice_results = []
            for slice_case, preprocessing_item, original_image, mask_2d in zip(
                case.slices,
                volume_bundle.preprocessing,
                volume_bundle.processed_stack,
                segmentation,
            ):
                slice_results.append(
                    workflow_shared._extract_volume_geometry_slice(
                        slice_case=slice_case,
                        preprocessing_item=preprocessing_item,
                        mask_2d=mask_2d,
                        original_image=original_image,
                        spacing_metadata=volume_bundle.spacing_metadata,
                    )
                )
            extraction_seconds = workflow_shared.time.perf_counter() - extraction_start
            assembly_start = workflow_shared.time.perf_counter()
            timings = {
                **volume_bundle.timings,
                'model_inference_seconds': inference_runtime.pop('forward_seconds'),
                'postprocessing_coordinate_extraction_seconds': extraction_seconds,
            }
            geometry_artifact = workflow_shared.build_volume_geometry_artifact(
                case=case,
                slice_results=slice_results,
                spacing_metadata=volume_bundle.spacing_metadata,
                manifest_case=manifest_case,
                inference_runtime=inference_runtime,
                timings=timings,
            )
            timings['geometry_assembly_seconds'] = workflow_shared.time.perf_counter() - assembly_start
            geometry_artifact['timings'] = {
                **timings,
                'geometry_assembly_seconds': timings['geometry_assembly_seconds'],
            }
            write_start = workflow_shared.time.perf_counter()
            write_json(paths['volume_geometry_ready'], geometry_artifact, compact=False)
            geometry_artifact['timings']['artifact_writing_seconds'] = workflow_shared.time.perf_counter() - write_start
            write_json(paths['volume_geometry_ready'], geometry_artifact, compact=False)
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
                'sex_code': manifest_case.sex_code if manifest_case is not None else None,
                'age': manifest_case.age if manifest_case is not None else None,
                'cct': manifest_case.cct if manifest_case is not None else None,
                'signal_strength': manifest_case.signal_strength if manifest_case is not None else None,
                'ad': manifest_case.ad if manifest_case is not None else None,
                'axial_length': manifest_case.axial_length if manifest_case is not None else None,
                'md': manifest_case.md if manifest_case is not None else None,
                'psd': manifest_case.psd if manifest_case is not None else None,
                'vfi': manifest_case.vfi if manifest_case is not None else None,
                'source_excel': manifest_case.source_excel if manifest_case is not None else None,
                'source_excel_basename': manifest_case.source_excel_basename if manifest_case is not None else None,
                'source_row_index': manifest_case.source_row_index if manifest_case is not None else None,
                'source': 'nnunet_inference_volume_geometry',
                'input_kind': case.input_kind,
                'slice_count': len(slice_results),
                'n_slices': len(slice_results),
                'image_width': int(image_width),
                'image_height': int(image_height),
                'x_center': x_center,
                'y_center': y_center,
                'pixel_grid_consistent': case.pixel_grid_consistent,
                'matched_stems': case.ordered_stems,
                'matched_filenames': case.ordered_filenames,
                'metadata_available': case.metadata_available,
                'ordering_mode': case.ordering_mode,
                'identity_hints': case.identity_hints,
                'disc_slice_start': case.disc_slice_start,
                'disc_slice_end': case.disc_slice_end,
                'array_slice_start': case.array_slice_start,
                'array_slice_end': case.array_slice_end,
                'source_volume_slice_count': case.source_volume_slice_count,
                'resolved_volume_path': str(case.resolved_volume_path) if case.resolved_volume_path is not None else None,
                'resolved_volume_filename': case.resolved_volume_path.name if case.resolved_volume_path is not None else None,
                'physical_3d_status': geometry_artifact['physical_3d_status'],
                'artifacts': {
                    'volume_geometry_ready': relative_path(stage1_root_path, paths['volume_geometry_ready']),
                    'segmentation_stack': None,
                    'low_conf_summary': None,
                    'low_conf_stems': None,
                    'review_bundle_dir': None,
                    'qc_selection': None,
                    'status': relative_path(stage1_root_path, paths['status']),
                },
                'timings': geometry_artifact['timings'],
                'inference_runtime': geometry_artifact['inference_runtime'],
                'slices': _build_volume_stage1_summary_slices(slice_results),
                'provenance': {
                    'input_root': str(case.input_root),
                    'resolved_volume_path_debug': str(case.resolved_volume_path) if case.resolved_volume_path is not None else None,
                    'generated_at': now_timestamp(),
                },
            }
            write_json(paths['stage1_results'], stage1_results, compact=False)
            complete_status(paths['status'], running_status)
            if paths['failure'].exists():
                paths['failure'].unlink()
            return {
                'workflow_stage': 'stage1',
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
                'segmentation_stack_path': None,
                'low_conf_summary_path': None,
                'low_conf_stems_path': None,
                'review_bundle_dir': None,
                'qc_selection_path': None,
                'status_path': str(paths['status']),
                'failure_path': str(paths['failure']),
                'random_qc_image_path': None,
                'low_conf_qc_image_path': None,
                'matched_stems': case.ordered_stems,
                'matched_filenames': case.ordered_filenames,
                'metadata_available': case.metadata_available,
                'skipped': False,
            }
        workflow_shared.verify_workflow_dependencies()
        weights_root = resolve_weights_root(nnunet_results_root)
        weights_path = workflow_shared._resolve_workflow_weights_path(weights_root)

        image_stack, preprocessing = workflow_shared._prepare_inference_image_stack([slice_case.original_path for slice_case in case.slices])
        segmentation = workflow_shared._run_inference_on_image_stack(image_stack, weights_path)
        workflow_shared._validate_segmentation_shape(segmentation, case.image_shape[0], case.image_shape[1], len(case.slices))

        slice_entries = []
        for slice_case, preprocessed_image, preprocessing_item in zip(case.slices, image_stack, preprocessing):
            structural_result = workflow_shared._extract_workflow_structural_slice(
                slice_case,
                segmentation[slice_case.scan_index - 1],
                preprocessed_image,
                slice_case.scan_index,
            )
            review_png = review_image_path(stage1_root_path, slice_case.slice_stem)
            review_json = review_json_path(stage1_root_path, slice_case.slice_stem)
            _copy_review_bundle_image(slice_case.weicai_path, review_png)
            write_labelme_review_json(
                review_json,
                review_png.name,
                slice_case.image_shape,
                _review_points_from_structural(structural_result),
            )
            slice_entries.append(
                _build_stage1_slice_entry(
                    structural_result=structural_result,
                    preprocessing=preprocessing_item,
                    stage1_root=stage1_root_path,
                    slice_case=slice_case,
                )
            )

        paths['root'].mkdir(parents=True, exist_ok=True)
        np.save(paths['segmentation_stack'], segmentation)
        low_conf_summary = _build_low_conf_summary(case, slice_entries)
        low_conf_summary_path, low_conf_stems_path = write_low_conf_summary(stage1_root_path, low_conf_summary)
        qc_manifest = _render_qc_outputs(case, slice_entries, stage1_root_path, low_conf_summary)
        image_height, image_width = case.image_shape
        x_center, y_center = _center_coordinates(case.image_shape)

        stage1_results = {
            'schema_version': STAGE1_SCHEMA_VERSION,
            'workflow_stage': 'stage1',
            'case_id': case.case_id,
            'case_key': case.case_key,
            'patient_name': case.patient_name,
            'patient_id': case.patient_id,
            'laterality': case.laterality,
            'diagnosis': case.diagnosis,
            'stage': case.stage,
            'sex_code': manifest_case.sex_code if manifest_case is not None else None,
            'age': manifest_case.age if manifest_case is not None else None,
            'cct': manifest_case.cct if manifest_case is not None else None,
            'signal_strength': manifest_case.signal_strength if manifest_case is not None else None,
            'ad': manifest_case.ad if manifest_case is not None else None,
            'axial_length': manifest_case.axial_length if manifest_case is not None else None,
            'md': manifest_case.md if manifest_case is not None else None,
            'psd': manifest_case.psd if manifest_case is not None else None,
            'vfi': manifest_case.vfi if manifest_case is not None else None,
            'source_excel': manifest_case.source_excel if manifest_case is not None else None,
            'source_excel_basename': manifest_case.source_excel_basename if manifest_case is not None else None,
            'source_row_index': manifest_case.source_row_index if manifest_case is not None else None,
            'source': 'nnunet_inference',
            'slice_count': len(slice_entries),
            'n_slices': len(slice_entries),
            'image_width': int(image_width),
            'image_height': int(image_height),
            'x_center': x_center,
            'y_center': y_center,
            'pixel_grid_consistent': case.pixel_grid_consistent,
            'matched_stems': case.ordered_stems,
            'matched_filenames': case.ordered_filenames,
            'metadata_available': case.metadata_available,
            'ordering_mode': case.ordering_mode,
            'identity_hints': case.identity_hints,
            'artifacts': {
                'segmentation_stack': relative_path(stage1_root_path, paths['segmentation_stack']),
                'low_conf_summary': relative_path(stage1_root_path, low_conf_summary_path),
                'low_conf_stems': relative_path(stage1_root_path, low_conf_stems_path),
                'review_bundle_dir': relative_path(stage1_root_path, paths['review_bundle_dir']),
                'qc_selection': relative_path(stage1_root_path, paths['qc_selection']),
                'status': relative_path(stage1_root_path, paths['status']),
            },
            'slices': slice_entries,
            'provenance': {
                'input_root': str(case.input_root),
                'nnunet_results_root': str(weights_root),
                'weights_path': str(weights_path),
                'generated_at': now_timestamp(),
            },
        }
        write_json(paths['stage1_results'], stage1_results, compact=False)
        complete_status(paths['status'], running_status)
        if paths['failure'].exists():
            paths['failure'].unlink()

        return {
            'workflow_stage': 'stage1',
            'case_id': case.case_id,
            'case_key': case.case_key,
            'input_kind': 'radial_12_jpg',
            'patient_name': case.patient_name,
            'laterality': case.laterality,
            'diagnosis': case.diagnosis,
            'stage': case.stage,
            'stage1_root': str(stage1_root_path),
            'stage1_results_path': str(paths['stage1_results']),
            'volume_geometry_ready_path': None,
            'segmentation_stack_path': str(paths['segmentation_stack']),
            'low_conf_summary_path': str(low_conf_summary_path),
            'low_conf_stems_path': str(low_conf_stems_path),
            'review_bundle_dir': str(paths['review_bundle_dir']),
            'qc_selection_path': str(paths['qc_selection']),
            'status_path': str(paths['status']),
            'failure_path': str(paths['failure']),
            'random_qc_image_path': str(stage1_root_path / qc_manifest['random_sample']['qc_image']),
            'low_conf_qc_image_path': (
                str(stage1_root_path / qc_manifest['low_confidence_sample']['qc_image'])
                if qc_manifest['low_confidence_sample'] is not None
                else None
            ),
            'matched_stems': case.ordered_stems,
            'matched_filenames': case.ordered_filenames,
            'metadata_available': case.metadata_available,
            'skipped': False,
        }
    except Exception as exc:
        case_key_hint = manifest_case.patient_name if manifest_case is not None else (
            input_root_path.parent.name if input_root_path is not None and input_root_path.name == 'input' else (input_root_path.name if input_root_path is not None else stage1_root_path.name)
        )
        fail_status(paths['status'], running_status, case_id_hint, case_key_hint, 'stage1', str(exc))
        write_failure(
            paths['failure'],
            build_failure_payload(
                case_id=case_id_hint,
                case_key=case_key_hint,
                stage='stage1',
                error=exc,
                context={
                    'input_root': str(input_root_path) if input_root_path is not None else None,
                    'group_root': str(group_root) if group_root is not None else None,
                    'stage1_root': str(stage1_root_path),
                    'nnunet_results_root': str(resolve_weights_root(nnunet_results_root)),
                    'manifest_case': manifest_case.asdict() if manifest_case is not None else None,
                },
            ),
        )
        raise


def _resolve_cli_paths(args) -> dict:
    config = load_json_config(args.config)
    return {
        'excel_files': args.excel_file or config.get('excel_files'),
        'excel_dir': args.excel_dir if args.excel_dir is not None else config.get('excel_dir'),
        'group_root': args.group_root if args.group_root is not None else config.get('group_root') or os.environ.get('OCT_DATA_ROOT') or str(resolve_input_root()),
        'group_directory_map': config.get('group_directory_map'),
        'stage1_root': args.stage1_root if args.stage1_root is not None else config.get('stage1_root') or str(resolve_stage1_root()),
        'stage1_root_template': args.stage1_root_template if args.stage1_root_template is not None else config.get('stage1_root_template'),
        'stage2_root_template': args.stage2_root_template if args.stage2_root_template is not None else config.get('stage2_root_template'),
        'nnunet_results_root': args.nnunet_results_root if args.nnunet_results_root is not None else config.get('nnunet_results_root') or os.environ.get('OCT_WEIGHTS_ROOT') or str(resolve_weights_root()),
        'force': bool(args.force if args.force is not None else config.get('force', False)),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run Stage1 workflow from Excel manifest rows.')
    parser.add_argument('--config', default=None)
    parser.add_argument('--excel-file', action='append', default=None)
    parser.add_argument('--excel-dir', default=None)
    parser.add_argument('--group-root', default=None)
    parser.add_argument('--stage1-root', default=None)
    parser.add_argument('--stage1-root-template', default=None)
    parser.add_argument('--stage2-root-template', default=None)
    parser.add_argument('--nnunet-results-root', default=None)
    parser.add_argument('--force', action='store_true', default=None)
    args = parser.parse_args(argv)

    try:
        from oct_onh.batch_runner import run_stage1_batch

        resolved = _resolve_cli_paths(args)
        result = run_stage1_batch(**resolved)
    except (workflow_shared.CoordinateExportError, workflow_shared.SegmentationSourceError, FileNotFoundError, ValueError) as exc:
        print(f'ERROR: {exc}')
        return 1

    print(json.dumps(result, indent=2))
    return 1 if result['failure_count'] else 0
