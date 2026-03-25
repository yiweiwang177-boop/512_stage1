import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from oct_onh import export_coordinates as workflow_shared
from oct_onh.workflow_contract import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_NNUNET_RESULTS_ROOT,
    STAGE1_SCHEMA_VERSION,
    STATUS_COMPLETED,
    build_failure_payload,
    complete_status,
    fail_status,
    is_stage_complete,
    load_json_config,
    now_timestamp,
    qc_image_path,
    read_status,
    relative_path,
    resolve_bool_priority,
    resolve_input_root,
    resolve_priority_value,
    resolve_stage1_root,
    review_image_path,
    review_json_path,
    stage1_layout,
    start_status,
    write_failure,
    write_json,
    write_labelme_review_json,
    write_low_conf_summary,
    write_qc_selection,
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


def _stage1_angle_deg(slice_case) -> float:
    for key in ('angle_deg', 'angle', 'angle_degree'):
        value = slice_case.metadata.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return float((slice_case.scan_index - 1) * 15.0)


def _build_stage1_slice_entry(structural_result: dict, preprocessing: dict, stage1_root: Path, slice_case) -> dict:
    slice_stem = structural_result['slice_stem']
    review_png = review_image_path(stage1_root, slice_stem)
    review_json = review_json_path(stage1_root, slice_stem)
    metadata_source = 'metadata' if slice_case.metadata_present else 'fallback_fixed_12'
    return {
        'stem': slice_stem,
        'slice_stem': slice_stem,
        'filename': slice_case.filename,
        'case_key': slice_case.case_key,
        'scan_index': int(slice_case.scan_index),
        'scan_id': structural_result['scan_id'],
        'scan_type': structural_result['scan_type'],
        'image_shape': structural_result['image_shape'],
        'angle_deg': _stage1_angle_deg(slice_case),
        'metadata_present': slice_case.metadata_present,
        'ordering_source': metadata_source,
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


def run_stage1(input_root=None, stage1_root=None, nnunet_results_root=None, force: bool = False) -> dict:
    input_root_path = resolve_input_root(input_root)
    stage1_root_path = resolve_stage1_root(stage1_root)
    paths = stage1_layout(stage1_root_path)
    case_id_hint = input_root_path.parent.name if input_root_path.name == 'input' else input_root_path.name
    running_status = None

    if not force and is_stage_complete(paths['status'], _required_stage1_artifacts(stage1_root_path)):
        status_payload = read_status(paths['status']) or {}
        return {
            'workflow_stage': 'stage1',
            'case_id': status_payload.get('case_id', case_id_hint),
            'stage1_root': str(stage1_root_path),
            'stage1_results_path': str(paths['stage1_results']),
            'segmentation_stack_path': str(paths['segmentation_stack']),
            'low_conf_summary_path': str(paths['low_conf_summary']),
            'low_conf_stems_path': str(paths['low_conf_stems']),
            'review_bundle_dir': str(paths['review_bundle_dir']),
            'qc_selection_path': str(paths['qc_selection']),
            'status_path': str(paths['status']),
            'skipped': True,
            'skip_reason': 'already_completed',
        }

    try:
        case = workflow_shared._load_xu_lingxi_case(input_root_path)
        running_status = start_status(paths['status'], case.case_id, case.case_key, 'stage1')
        workflow_shared.verify_workflow_dependencies()
        weights_root = Path(nnunet_results_root).expanduser().resolve() if nnunet_results_root else DEFAULT_NNUNET_RESULTS_ROOT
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
                structural_result['left_endpoint_auto'],
                structural_result['right_endpoint_auto'],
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

        stage1_results = {
            'schema_version': STAGE1_SCHEMA_VERSION,
            'workflow_stage': 'stage1',
            'case_id': case.case_id,
            'case_key': case.case_key,
            'source': 'nnunet_inference',
            'slice_count': len(slice_entries),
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
            'stage1_root': str(stage1_root_path),
            'stage1_results_path': str(paths['stage1_results']),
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
        case_key_hint = input_root_path.parent.name if input_root_path.name == 'input' else input_root_path.name
        fail_status(paths['status'], running_status, case_id_hint, case_key_hint, 'stage1', str(exc))
        write_failure(
            paths['failure'],
            build_failure_payload(
                case_id=case_id_hint,
                case_key=case_key_hint,
                stage='stage1',
                error=exc,
                context={
                    'input_root': str(input_root_path),
                    'stage1_root': str(stage1_root_path),
                    'nnunet_results_root': str(nnunet_results_root) if nnunet_results_root is not None else str(DEFAULT_NNUNET_RESULTS_ROOT),
                },
            ),
        )
        raise


def _resolve_cli_paths(args) -> dict:
    config = load_json_config(args.config)
    input_root = resolve_priority_value(args.input_root, config, 'input_root', 'OCT_ONH_STAGE1_INPUT_ROOT', str(resolve_input_root()))
    stage1_root = resolve_priority_value(args.stage1_root, config, 'stage1_root', 'OCT_ONH_STAGE1_ROOT', str(resolve_stage1_root()))
    nnunet_results_root = resolve_priority_value(
        args.nnunet_results_root,
        config,
        'nnunet_results_root',
        'OCT_ONH_NNUNET_RESULTS_ROOT',
        str(DEFAULT_NNUNET_RESULTS_ROOT),
    )
    force = resolve_bool_priority(args.force, config, 'force', 'OCT_ONH_FORCE', False)
    return {
        'input_root': input_root,
        'stage1_root': stage1_root,
        'nnunet_results_root': nnunet_results_root,
        'force': force,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run Stage1 workflow for ONH review bundle generation.')
    parser.add_argument('--config', default=None)
    parser.add_argument('--input-root', default=None)
    parser.add_argument('--stage1-root', default=None)
    parser.add_argument('--nnunet-results-root', default=None)
    parser.add_argument('--force', action='store_true', default=None)
    args = parser.parse_args(argv)

    try:
        resolved = _resolve_cli_paths(args)
        result = run_stage1(**resolved)
    except (workflow_shared.CoordinateExportError, workflow_shared.SegmentationSourceError, FileNotFoundError, ValueError) as exc:
        print(f'ERROR: {exc}')
        return 1

    print(json.dumps(result, indent=2))
    return 0
