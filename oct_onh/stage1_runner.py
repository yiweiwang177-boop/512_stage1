import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np

from oct_onh import export_coordinates as workflow_shared
from oct_onh.workflow_contract import (
    DEFAULT_NNUNET_RESULTS_ROOT,
    resolve_input_root,
    resolve_stage1_root,
    review_image_path,
    review_json_path,
    qc_image_path,
    relative_path,
    stage1_layout,
    write_json,
    write_labelme_review_json,
    write_low_conf_summary,
    write_qc_selection,
    STAGE1_SCHEMA_VERSION,
)


def _copy_review_bundle_image(source_path: Path, destination_path: Path) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, destination_path)


def _build_stage1_slice_entry(structural_result: dict, preprocessing: dict, stage1_root: Path, scan_index: int) -> dict:
    stem = structural_result['stem']
    review_png = review_image_path(stage1_root, stem)
    review_json = review_json_path(stage1_root, stem)
    return {
        'stem': stem,
        'scan_index': int(scan_index),
        'scan_id': structural_result['scan_id'],
        'scan_type': structural_result['scan_type'],
        'image_shape': structural_result['image_shape'],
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


def _build_low_conf_summary(case_id: str, slice_entries: list[dict]) -> dict:
    return {
        'schema_version': STAGE1_SCHEMA_VERSION,
        'case_id': case_id,
        'slice_count': len(slice_entries),
        'low_confidence_slices': [
            {
                'stem': item['stem'],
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


def _select_random_sample(case_id: str, slice_entries: list[dict]) -> dict:
    selection_index = random.Random(f'{case_id}:qc').randrange(len(slice_entries))
    return slice_entries[selection_index]


def _select_low_confidence_sample(random_sample: dict, low_conf_summary: dict) -> dict | None:
    candidates = sorted(
        low_conf_summary.get('low_confidence_slices', []),
        key=lambda item: (float(item['score']), item['stem']),
    )
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    for candidate in candidates:
        if candidate['stem'] != random_sample['stem']:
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
    original_paths_by_stem = {slice_case.stem: slice_case.original_path for slice_case in case.slices}
    slice_entries_by_stem = {item['stem']: item for item in slice_entries}

    random_sample = _select_random_sample(case.case_id, slice_entries)
    random_qc_path = qc_image_path(stage1_root, random_sample['stem'], 'random')
    workflow_shared._render_qc_image(
        _build_qc_candidate(
            random_sample,
            original_paths_by_stem[random_sample['stem']],
            'Deterministic pseudo-random QC slice for general workflow sanity check.',
        ),
        random_qc_path,
    )

    low_conf_sample = _select_low_confidence_sample(random_sample, low_conf_summary)
    low_conf_qc_path = None
    if low_conf_sample is not None:
        low_conf_entry = slice_entries_by_stem[low_conf_sample['stem']]
        low_conf_qc_path = qc_image_path(stage1_root, low_conf_sample['stem'], 'low_conf')
        workflow_shared._render_qc_image(
            _build_qc_candidate(
                low_conf_entry,
                original_paths_by_stem[low_conf_sample['stem']],
                'Lowest-confidence QC slice for targeted review.',
            ),
            low_conf_qc_path,
        )

    qc_manifest = {
        'schema_version': STAGE1_SCHEMA_VERSION,
        'case_id': case.case_id,
        'matched_stems': case.stems,
        'random_sample': {
            'stem': random_sample['stem'],
            'scan_index': random_sample['scan_index'],
            'scan_id': random_sample['scan_id'],
            'qc_image': relative_path(stage1_root, random_qc_path),
            'reason': 'deterministic_pseudo_random',
        },
        'low_confidence_sample': None,
    }
    if low_conf_sample is not None and low_conf_qc_path is not None:
        qc_manifest['low_confidence_sample'] = {
            'stem': low_conf_sample['stem'],
            'scan_index': low_conf_sample['scan_index'],
            'scan_id': low_conf_sample['scan_id'],
            'score': low_conf_sample['score'],
            'reason': low_conf_sample['reason'],
            'qc_image': relative_path(stage1_root, low_conf_qc_path),
        }
    write_qc_selection(stage1_root, qc_manifest)
    return qc_manifest


def run_stage1(input_root=None, stage1_root=None, nnunet_results_root=None) -> dict:
    workflow_shared.verify_workflow_dependencies()
    case = workflow_shared._load_xu_lingxi_case(resolve_input_root(input_root))
    stage1_root_path = resolve_stage1_root(stage1_root)
    paths = stage1_layout(stage1_root_path)
    weights_root = Path(nnunet_results_root).expanduser().resolve() if nnunet_results_root else DEFAULT_NNUNET_RESULTS_ROOT
    weights_path = workflow_shared._resolve_workflow_weights_path(weights_root)

    image_stack, preprocessing = workflow_shared._prepare_inference_image_stack([slice_case.original_path for slice_case in case.slices])
    segmentation = workflow_shared._run_inference_on_image_stack(image_stack, weights_path)
    workflow_shared._validate_segmentation_shape(segmentation, case.image_shape[0], case.image_shape[1], len(case.slices))

    slice_entries = []
    for index, slice_case in enumerate(case.slices):
        structural_result = workflow_shared._extract_workflow_structural_slice(slice_case, segmentation[index], image_stack[index], index)
        review_png = review_image_path(stage1_root_path, slice_case.stem)
        review_json = review_json_path(stage1_root_path, slice_case.stem)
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
                preprocessing=preprocessing[index],
                stage1_root=stage1_root_path,
                scan_index=index,
            )
        )

    paths['root'].mkdir(parents=True, exist_ok=True)
    np.save(paths['segmentation_stack'], segmentation)
    low_conf_summary = _build_low_conf_summary(case.case_id, slice_entries)
    low_conf_summary_path, low_conf_stems_path = write_low_conf_summary(stage1_root_path, low_conf_summary)
    qc_manifest = _render_qc_outputs(case, slice_entries, stage1_root_path, low_conf_summary)

    stage1_results = {
        'schema_version': STAGE1_SCHEMA_VERSION,
        'workflow_stage': 'stage1',
        'case_id': case.case_id,
        'source': 'nnunet_inference',
        'slice_count': len(slice_entries),
        'matched_stems': case.stems,
        'artifacts': {
            'segmentation_stack': relative_path(stage1_root_path, paths['segmentation_stack']),
            'low_conf_summary': relative_path(stage1_root_path, low_conf_summary_path),
            'low_conf_stems': relative_path(stage1_root_path, low_conf_stems_path),
            'review_bundle_dir': relative_path(stage1_root_path, paths['review_bundle_dir']),
            'qc_selection': relative_path(stage1_root_path, paths['qc_selection']),
        },
        'slices': slice_entries,
        'provenance': {
            'input_root': str(case.input_root),
            'nnunet_results_root': str(weights_root),
            'weights_path': str(weights_path),
        },
    }
    write_json(paths['stage1_results'], stage1_results, compact=False)

    return {
        'workflow_stage': 'stage1',
        'case_id': case.case_id,
        'stage1_root': str(stage1_root_path),
        'stage1_results_path': str(paths['stage1_results']),
        'segmentation_stack_path': str(paths['segmentation_stack']),
        'low_conf_summary_path': str(low_conf_summary_path),
        'low_conf_stems_path': str(low_conf_stems_path),
        'review_bundle_dir': str(paths['review_bundle_dir']),
        'qc_selection_path': str(paths['qc_selection']),
        'random_qc_image_path': str(stage1_root_path / qc_manifest['random_sample']['qc_image']),
        'low_conf_qc_image_path': (
            str(stage1_root_path / qc_manifest['low_confidence_sample']['qc_image'])
            if qc_manifest['low_confidence_sample'] is not None
            else None
        ),
        'matched_stems': case.stems,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run Stage1 workflow for ONH review bundle generation.')
    parser.add_argument('--input-root', default=str(resolve_input_root()))
    parser.add_argument('--stage1-root', default=str(resolve_stage1_root()))
    parser.add_argument('--nnunet-results-root', default=str(DEFAULT_NNUNET_RESULTS_ROOT))
    args = parser.parse_args(argv)

    try:
        result = run_stage1(
            input_root=args.input_root,
            stage1_root=args.stage1_root,
            nnunet_results_root=args.nnunet_results_root,
        )
    except (workflow_shared.CoordinateExportError, workflow_shared.SegmentationSourceError, FileNotFoundError, ValueError) as exc:
        print(f'ERROR: {exc}')
        return 1

    print(json.dumps(result, indent=2))
    return 0
