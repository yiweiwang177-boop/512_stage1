import argparse
import json
from pathlib import Path

from oct_onh import export_coordinates as workflow_shared
from oct_onh.workflow_contract import (
    STAGE2_SCHEMA_VERSION,
    load_stage1_results,
    read_review_points,
    relative_path,
    resolve_relative_path,
    resolve_review_bundle_dir,
    resolve_stage1_root,
    resolve_stage2_root,
    stage2_layout,
    write_json,
)


def _collect_stems(path: Path, pattern: str) -> dict:
    return {item.stem: item for item in sorted(path.glob(pattern))}


def _expected_review_paths(stage1_root: Path, slice_entry: dict, review_bundle_dir: Path) -> tuple[Path, Path]:
    image_name = Path(slice_entry['review_bundle']['image_file']).name
    json_name = Path(slice_entry['review_bundle']['json_file']).name
    default_image = resolve_relative_path(stage1_root, slice_entry['review_bundle']['image_file'])
    default_json = resolve_relative_path(stage1_root, slice_entry['review_bundle']['json_file'])
    if review_bundle_dir == default_json.parent:
        return default_image, default_json
    return review_bundle_dir / image_name, review_bundle_dir / json_name


def run_stage2(stage1_root=None, stage2_root=None, review_complete=False, review_bundle_dir=None) -> dict:
    if not review_complete:
        raise workflow_shared.CoordinateExportError('Stage 2 requires the explicit --review-complete flag.')

    stage1_root_path = resolve_stage1_root(stage1_root)
    stage1_results, stage1_results_path = load_stage1_results(stage1_root_path)
    review_dir = resolve_review_bundle_dir(stage1_root_path, review_bundle_dir)
    expected_stems = set(stage1_results.get('matched_stems', []))

    review_png_paths = _collect_stems(review_dir, '*.png')
    review_png_stems = set(review_png_paths)
    if review_png_stems != expected_stems:
        workflow_shared._raise_stem_set_mismatch('expected_reviews', expected_stems, 'review_bundle_pngs', review_png_stems)
    reviewed_paths = _collect_stems(review_dir, '*.json')
    reviewed_stems = set(reviewed_paths)
    if reviewed_stems != expected_stems:
        workflow_shared._raise_stem_set_mismatch('expected_reviews', expected_stems, 'reviewed_jsons', reviewed_stems)

    final_slices = []
    export_scans = []
    for slice_entry in stage1_results.get('slices', []):
        stem = slice_entry['stem']
        expected_review_png_path, expected_review_json_path = _expected_review_paths(stage1_root_path, slice_entry, review_dir)
        if not expected_review_png_path.exists():
            raise workflow_shared.CoordinateExportError(f'Missing review image file: {expected_review_png_path}')
        if not expected_review_json_path.exists():
            raise workflow_shared.CoordinateExportError(f'Missing reviewed JSON file: {expected_review_json_path}')

        reviewed_points = read_review_points(expected_review_json_path)
        auto_left = [int(value) for value in slice_entry['endpoint_detection']['auto']['left']]
        auto_right = [int(value) for value in slice_entry['endpoint_detection']['auto']['right']]
        final_left = reviewed_points['left_endpoint']
        final_right = reviewed_points['right_endpoint']
        endpoint_source = 'manual' if final_left != auto_left or final_right != auto_right else 'auto'
        rnfl_research_segment = workflow_shared._slice_rnfl_segment(
            slice_entry['structural_payload']['rnfl_bottom'],
            final_left,
            final_right,
        )

        final_slices.append({
            'stem': stem,
            'scan_index': slice_entry['scan_index'],
            'scan_id': slice_entry['scan_id'],
            'scan_type': slice_entry['scan_type'],
            'image_shape': slice_entry['image_shape'],
            'review_bundle': {
                **slice_entry['review_bundle'],
                'json_file': relative_path(stage1_root_path, expected_review_json_path),
                'image_file': relative_path(stage1_root_path, expected_review_png_path),
            },
            'structural_payload': slice_entry['structural_payload'],
            'endpoint_detection': slice_entry['endpoint_detection'],
            'endpoint_final': {
                'left': final_left,
                'right': final_right,
                'source': endpoint_source,
            },
            'rnfl_research_segment': rnfl_research_segment,
        })

        export_scans.append({
            'stem': stem,
            'scan_index': slice_entry['scan_index'],
            'scan_id': slice_entry['scan_id'],
            'scan_type': slice_entry['scan_type'],
            'image_shape': slice_entry['image_shape'],
            'ilm': slice_entry['structural_payload']['ilm'],
            'rnfl_top': slice_entry['structural_payload']['rnfl_top'],
            'rnfl_bottom': slice_entry['structural_payload']['rnfl_bottom'],
            'bmo_endpoints': slice_entry['structural_payload']['bmo_endpoints'],
            'rnfl_research_endpoints_auto': {
                'left': auto_left,
                'right': auto_right,
            },
            'rnfl_research_endpoints_final': {
                'left': final_left,
                'right': final_right,
            },
            'rnfl_research_endpoint_source': endpoint_source,
            'rnfl_research_endpoint_confidence': slice_entry['endpoint_detection']['confidence'],
            'rnfl_research_segment': rnfl_research_segment,
        })

    stage2_root_path = resolve_stage2_root(stage2_root)
    paths = stage2_layout(stage2_root_path, stage1_results['case_id'])
    stage2_results = {
        'schema_version': STAGE2_SCHEMA_VERSION,
        'workflow_stage': 'stage2',
        'case_id': stage1_results['case_id'],
        'source': stage1_results['source'],
        'slice_count': len(final_slices),
        'matched_stems': stage1_results['matched_stems'],
        'stage1_results_path': relative_path(stage2_root_path, stage1_results_path),
        'review_bundle_dir': relative_path(stage2_root_path, review_dir),
        'slices': final_slices,
    }
    write_json(paths['stage2_results'], stage2_results, compact=False)

    final_export = {
        'sample_id': stage1_results['case_id'],
        'source': stage1_results['source'],
        'scan_count': len(export_scans),
        'scans': export_scans,
    }
    write_json(paths['final_export'], final_export, compact=True)
    return {
        'workflow_stage': 'stage2',
        'case_id': stage1_results['case_id'],
        'stage1_root': str(stage1_root_path),
        'stage2_root': str(stage2_root_path),
        'stage1_results_path': str(stage1_results_path),
        'stage2_results_path': str(paths['stage2_results']),
        'final_export_path': str(paths['final_export']),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run Stage2 workflow from Stage1 artifacts and reviewed Labelme JSON.')
    parser.add_argument('--stage1-root', default=str(resolve_stage1_root()))
    parser.add_argument('--stage2-root', default=str(resolve_stage2_root()))
    parser.add_argument('--review-bundle-dir', default=None)
    parser.add_argument('--review-complete', action='store_true')
    args = parser.parse_args(argv)

    try:
        result = run_stage2(
            stage1_root=args.stage1_root,
            stage2_root=args.stage2_root,
            review_complete=args.review_complete,
            review_bundle_dir=args.review_bundle_dir,
        )
    except (workflow_shared.CoordinateExportError, FileNotFoundError, ValueError) as exc:
        print(f'ERROR: {exc}')
        return 1

    print(json.dumps(result, indent=2))
    return 0
