import argparse
import json
from pathlib import Path

from oct_onh import export_coordinates as workflow_shared
from oct_onh.workflow_contract import (
    STAGE2_CANONICAL_SCHEMA_VERSION,
    STAGE2_SCHEMA_VERSION,
    STAGE3_READY_SCHEMA_VERSION,
    build_failure_payload,
    complete_status,
    fail_status,
    is_stage_complete,
    load_json_config,
    load_stage1_results,
    now_timestamp,
    read_review_points,
    read_status,
    relative_path,
    resolve_bool_priority,
    resolve_priority_value,
    resolve_relative_path,
    resolve_review_bundle_dir,
    resolve_stage1_root,
    resolve_stage2_root,
    stage2_layout,
    start_status,
    write_failure,
    write_json,
)


def _collect_stems(path: Path, pattern: str) -> dict:
    return {item.stem: item for item in sorted(path.glob(pattern))}


def _required_stage2_artifacts(stage2_root: Path, case_id: str) -> list[Path]:
    paths = stage2_layout(stage2_root, case_id)
    return [
        paths['stage2_results'],
        paths['stage3_ready'],
        paths['final_export'],
    ]


def _expected_review_paths(stage1_root: Path, slice_entry: dict, review_bundle_dir: Path) -> tuple[Path, Path]:
    image_name = Path(slice_entry['review_bundle']['image_file']).name
    json_name = Path(slice_entry['review_bundle']['json_file']).name
    default_image = resolve_relative_path(stage1_root, slice_entry['review_bundle']['image_file'])
    default_json = resolve_relative_path(stage1_root, slice_entry['review_bundle']['json_file'])
    if review_bundle_dir == default_json.parent:
        return default_image, default_json
    return review_bundle_dir / image_name, review_bundle_dir / json_name


def _fallback_angle_deg(slice_entry: dict) -> float:
    return float((int(slice_entry['scan_index']) - 1) * 15.0)


def _manual_review_pending_reason(error_message: str | None) -> str | None:
    if not error_message:
        return None
    lowered = error_message.lower()
    if 'reviewed json' in lowered or 'review_bundle' in lowered or 'expected_reviews' in lowered:
        return 'review_bundle_incomplete'
    return None


def _normalize_stage1_bmo(slice_entry: dict) -> tuple[list, list]:
    bmo = slice_entry['structural_payload'].get('bmo_endpoints')
    if not bmo or bmo.get('left') is None or bmo.get('right') is None:
        raise workflow_shared.CoordinateExportError(
            f'Missing Stage1 BMO endpoints for slice {slice_entry["slice_stem"]}.'
        )
    return [int(value) for value in bmo['left']], [int(value) for value in bmo['right']]


def _final_bmo_points(reviewed_points: dict, slice_entry: dict) -> tuple[list, list, list[str], str]:
    auto_left, auto_right = _normalize_stage1_bmo(slice_entry)
    compatibility_fallbacks = []
    if 'bmo_left' not in reviewed_points or 'bmo_right' not in reviewed_points:
        compatibility_fallbacks.append('missing_bmo_review_points')
        return auto_left, auto_right, compatibility_fallbacks, 'compatibility_fallback'
    final_left = reviewed_points['bmo_left']
    final_right = reviewed_points['bmo_right']
    if final_left != auto_left or final_right != auto_right:
        return final_left, final_right, compatibility_fallbacks, 'manual_review'
    return auto_left, auto_right, compatibility_fallbacks, slice_entry['structural_payload'].get('bmo_source', 'stage1_segmentation')


def _detect_changed_fields(auto_points: dict, final_points: dict) -> list[str]:
    changed = []
    for label in ('left_endpoint', 'right_endpoint', 'bmo_left', 'bmo_right'):
        if final_points[label] != auto_points[label]:
            changed.append(label)
    return changed


def _source_flags(slice_entry: dict, *, endpoint_source: str, bmo_source: str, compatibility_fallbacks: list[str]) -> dict:
    return {
        'cutoff_source': endpoint_source,
        'bmo_source': bmo_source,
        'angle_source': slice_entry.get('ordering_source'),
        'metadata_present': bool(slice_entry.get('metadata_present')),
        'pixel_grid_consistent': True,
        'compatibility_fallbacks': compatibility_fallbacks,
    }


def _canonical_slice_payload(case_id: str, slice_entry: dict, *, angle_deg: float, final_left: list, final_right: list, final_bmo_left: list, final_bmo_right: list, rnfl_effective_lower: list, review_status: str, source_flags: dict, changed_fields: list) -> dict:
    return {
        'slice_id': f'{case_id}__scan_{int(slice_entry["scan_index"]):02d}',
        'slice_stem': slice_entry['slice_stem'],
        'filename': slice_entry['filename'],
        'scan_index': slice_entry['scan_index'],
        'scan_id': slice_entry['scan_id'],
        'angle_deg': angle_deg,
        'image_shape': slice_entry['image_shape'],
        'full_ilm_px': slice_entry['structural_payload']['ilm'],
        'bmo_left_px': final_bmo_left,
        'bmo_right_px': final_bmo_right,
        'cutoff_left_px': final_left,
        'cutoff_right_px': final_right,
        'rnfl_effective_lower_px': rnfl_effective_lower,
        'review_status': review_status,
        'source_flags': source_flags,
        'metadata_present': slice_entry['metadata_present'],
        'ordering_source': slice_entry['ordering_source'],
        'changed_fields': changed_fields,
        'ilm': slice_entry['structural_payload']['ilm'],
        'bmo_endpoints': {
            'left': final_bmo_left,
            'right': final_bmo_right,
        },
        'left_endpoint_final': final_left,
        'right_endpoint_final': final_right,
        'rnfl_research_segment': rnfl_effective_lower,
    }


def run_stage2(stage1_root=None, stage2_root=None, review_complete=False, review_bundle_dir=None, force: bool = False) -> dict:
    if not review_complete:
        raise workflow_shared.CoordinateExportError('Stage 2 requires the explicit --review-complete flag.')

    stage1_root_path = resolve_stage1_root(stage1_root)
    stage1_results, stage1_results_path = load_stage1_results(stage1_root_path)
    stage2_root_path = resolve_stage2_root(stage2_root)
    paths = stage2_layout(stage2_root_path, stage1_results['case_id'])
    running_status = None

    if not force and is_stage_complete(paths['status'], _required_stage2_artifacts(stage2_root_path, stage1_results['case_id'])):
        status_payload = read_status(paths['status']) or {}
        return {
            'workflow_stage': 'stage2',
            'case_id': status_payload.get('case_id', stage1_results['case_id']),
            'case_key': status_payload.get('case_key', stage1_results.get('case_key')),
            'stage1_root': str(stage1_root_path),
            'stage2_root': str(stage2_root_path),
            'stage1_results_path': str(stage1_results_path),
            'stage2_results_path': str(paths['stage2_results']),
            'stage3_ready_path': str(paths['stage3_ready']),
            'final_export_path': str(paths['final_export']),
            'status_path': str(paths['status']),
            'skipped': True,
            'skip_reason': 'already_completed',
        }

    try:
        running_status = start_status(paths['status'], stage1_results['case_id'], stage1_results['case_key'], 'stage2')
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
        stage3_ready_slices = []
        for slice_entry in stage1_results.get('slices', []):
            expected_review_png_path, expected_review_json_path = _expected_review_paths(stage1_root_path, slice_entry, review_dir)
            if not expected_review_png_path.exists():
                raise workflow_shared.CoordinateExportError(f'Missing review image file: {expected_review_png_path}')
            if not expected_review_json_path.exists():
                raise workflow_shared.CoordinateExportError(f'Missing reviewed JSON file: {expected_review_json_path}')

            reviewed_points = read_review_points(expected_review_json_path)
            auto_left = [int(value) for value in slice_entry['endpoint_detection']['auto']['left']]
            auto_right = [int(value) for value in slice_entry['endpoint_detection']['auto']['right']]
            auto_bmo_left, auto_bmo_right = _normalize_stage1_bmo(slice_entry)

            final_left = reviewed_points['left_endpoint']
            final_right = reviewed_points['right_endpoint']
            endpoint_source = 'manual_review' if final_left != auto_left or final_right != auto_right else 'stage1_auto'
            final_bmo_left, final_bmo_right, compatibility_fallbacks, bmo_source = _final_bmo_points(reviewed_points, slice_entry)
            angle_deg = float(slice_entry.get('angle_deg', _fallback_angle_deg(slice_entry)))
            final_points = {
                'left_endpoint': final_left,
                'right_endpoint': final_right,
                'bmo_left': final_bmo_left,
                'bmo_right': final_bmo_right,
            }
            auto_points = {
                'left_endpoint': auto_left,
                'right_endpoint': auto_right,
                'bmo_left': auto_bmo_left,
                'bmo_right': auto_bmo_right,
            }
            changed_fields = _detect_changed_fields(auto_points, final_points)
            review_status = 'manually_adjusted' if changed_fields else 'auto_accepted'
            rnfl_effective_lower = workflow_shared._slice_rnfl_segment(
                slice_entry['structural_payload']['rnfl_bottom'],
                final_left,
                final_right,
            )
            source_flags = _source_flags(
                slice_entry,
                endpoint_source=endpoint_source,
                bmo_source=bmo_source,
                compatibility_fallbacks=compatibility_fallbacks,
            )

            final_slices.append({
                'stem': slice_entry['slice_stem'],
                'slice_stem': slice_entry['slice_stem'],
                'filename': slice_entry['filename'],
                'original_filename': slice_entry.get('original_filename', slice_entry['filename']),
                'weicai_filename': slice_entry.get('weicai_filename'),
                'case_key': slice_entry['case_key'],
                'scan_index': slice_entry['scan_index'],
                'scan_id': slice_entry['scan_id'],
                'scan_type': slice_entry['scan_type'],
                'image_shape': slice_entry['image_shape'],
                'angle_deg': angle_deg,
                'metadata_present': slice_entry['metadata_present'],
                'ordering_source': slice_entry['ordering_source'],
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
                'bmo_final': {
                    'left': final_bmo_left,
                    'right': final_bmo_right,
                    'source': bmo_source,
                },
                'review_status': review_status,
                'changed_fields': changed_fields,
                'rnfl_research_segment': rnfl_effective_lower,
                'source_flags': source_flags,
            })

            export_scans.append({
                'stem': slice_entry['slice_stem'],
                'scan_index': slice_entry['scan_index'],
                'scan_id': slice_entry['scan_id'],
                'scan_type': slice_entry['scan_type'],
                'image_shape': slice_entry['image_shape'],
                'ilm': slice_entry['structural_payload']['ilm'],
                'rnfl_top': slice_entry['structural_payload']['rnfl_top'],
                'rnfl_bottom': slice_entry['structural_payload']['rnfl_bottom'],
                'bmo_endpoints': {
                    'left': final_bmo_left,
                    'right': final_bmo_right,
                },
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
                'rnfl_research_segment': rnfl_effective_lower,
            })

            stage3_ready_slices.append(
                _canonical_slice_payload(
                    stage1_results['case_id'],
                    slice_entry,
                    angle_deg=angle_deg,
                    final_left=final_left,
                    final_right=final_right,
                    final_bmo_left=final_bmo_left,
                    final_bmo_right=final_bmo_right,
                    rnfl_effective_lower=rnfl_effective_lower,
                    review_status=review_status,
                    source_flags=source_flags,
                    changed_fields=changed_fields,
                )
            )

        stage2_results = {
            'schema_version': STAGE2_SCHEMA_VERSION,
            'stage2_schema_version': STAGE2_CANONICAL_SCHEMA_VERSION,
            'workflow_stage': 'stage2',
            'case_id': stage1_results['case_id'],
            'case_key': stage1_results['case_key'],
            'patient_name': stage1_results.get('patient_name'),
            'patient_id': stage1_results.get('patient_id'),
            'laterality': stage1_results.get('laterality'),
            'diagnosis': stage1_results.get('diagnosis'),
            'stage': stage1_results.get('stage'),
            'source': stage1_results['source'],
            'slice_count': len(final_slices),
            'n_slices': len(final_slices),
            'image_width': stage1_results.get('image_width'),
            'image_height': stage1_results.get('image_height'),
            'x_center': stage1_results.get('x_center'),
            'y_center': stage1_results.get('y_center'),
            'pixel_grid_consistent': bool(stage1_results.get('pixel_grid_consistent', True)),
            'matched_stems': stage1_results['matched_stems'],
            'matched_filenames': stage1_results.get('matched_filenames', []),
            'metadata_available': stage1_results.get('metadata_available', False),
            'ordering_mode': stage1_results.get('ordering_mode'),
            'stage1_results_path': relative_path(stage2_root_path, stage1_results_path),
            'review_bundle_dir': relative_path(stage2_root_path, review_dir),
            'generated_at': now_timestamp(),
            'slices': final_slices,
        }
        write_json(paths['stage2_results'], stage2_results, compact=False)

        stage3_ready = {
            'schema_version': STAGE3_READY_SCHEMA_VERSION,
            'stage2_schema_version': STAGE2_CANONICAL_SCHEMA_VERSION,
            'workflow_stage': 'stage2',
            'artifact_kind': 'stage3_ready',
            'case_id': stage1_results['case_id'],
            'case_key': stage1_results['case_key'],
            'case_name': stage1_results.get('patient_name') or stage1_results['case_id'],
            'patient_name': stage1_results.get('patient_name'),
            'patient_id': stage1_results.get('patient_id'),
            'laterality': stage1_results.get('laterality'),
            'diagnosis': stage1_results.get('diagnosis'),
            'stage': stage1_results.get('stage'),
            'sex_code': stage1_results.get('sex_code'),
            'age': stage1_results.get('age'),
            'cct': stage1_results.get('cct'),
            'signal_strength': stage1_results.get('signal_strength'),
            'ad': stage1_results.get('ad'),
            'axial_length': stage1_results.get('axial_length'),
            'md': stage1_results.get('md'),
            'psd': stage1_results.get('psd'),
            'vfi': stage1_results.get('vfi'),
            'source_excel': stage1_results.get('source_excel'),
            'source_row_index': stage1_results.get('source_row_index'),
            'source': stage1_results['source'],
            'slice_count': len(stage3_ready_slices),
            'n_slices': len(stage3_ready_slices),
            'image_width': stage1_results.get('image_width'),
            'image_height': stage1_results.get('image_height'),
            'x_center': stage1_results.get('x_center'),
            'y_center': stage1_results.get('y_center'),
            'pixel_grid_consistent': bool(stage1_results.get('pixel_grid_consistent', True)),
            'matched_stems': stage1_results['matched_stems'],
            'matched_filenames': stage1_results.get('matched_filenames', []),
            'metadata_available': stage1_results.get('metadata_available', False),
            'ordering_mode': stage1_results.get('ordering_mode'),
            'review_bundle_source': relative_path(stage2_root_path, review_dir),
            'identity_hints': stage1_results.get('identity_hints', {}),
            'stage1_results_path': relative_path(stage2_root_path, stage1_results_path),
            'stage2_results_path': relative_path(stage2_root_path, paths['stage2_results']),
            'low_confidence_present': any(
                item['source_flags'].get('cutoff_source') == 'manual_review' or item.get('review_status') == 'manually_adjusted'
                for item in stage3_ready_slices
            ) or any(
                item.get('flag') == 'low'
                for item in (slice_entry['endpoint_detection']['confidence'] for slice_entry in stage1_results.get('slices', []))
            ),
            'slices': stage3_ready_slices,
        }
        write_json(paths['stage3_ready'], stage3_ready, compact=False)

        final_export = {
            'sample_id': stage1_results['case_id'],
            'case_key': stage1_results['case_key'],
            'source': stage1_results['source'],
            'scan_count': len(export_scans),
            'scans': export_scans,
        }
        write_json(paths['final_export'], final_export, compact=True)
        complete_status(paths['status'], running_status)
        if paths['failure'].exists():
            paths['failure'].unlink()

        return {
            'workflow_stage': 'stage2',
            'case_id': stage1_results['case_id'],
            'case_key': stage1_results['case_key'],
            'stage1_root': str(stage1_root_path),
            'stage2_root': str(stage2_root_path),
            'stage1_results_path': str(stage1_results_path),
            'stage2_results_path': str(paths['stage2_results']),
            'stage3_ready_path': str(paths['stage3_ready']),
            'final_export_path': str(paths['final_export']),
            'status_path': str(paths['status']),
            'failure_path': str(paths['failure']),
            'skipped': False,
        }
    except Exception as exc:
        fail_status(paths['status'], running_status, stage1_results['case_id'], stage1_results['case_key'], 'stage2', str(exc))
        write_failure(
            paths['failure'],
            build_failure_payload(
                case_id=stage1_results['case_id'],
                case_key=stage1_results['case_key'],
                stage='stage2',
                error=exc,
                context={
                    'stage1_root': str(stage1_root_path),
                    'stage2_root': str(stage2_root_path),
                    'review_bundle_dir': str(review_bundle_dir) if review_bundle_dir is not None else None,
                    'manual_review_pending_reason': _manual_review_pending_reason(str(exc)),
                },
            ),
        )
        raise


def _resolve_cli_paths(args) -> dict:
    config = load_json_config(args.config)
    stage1_root = resolve_priority_value(args.stage1_root, config, 'stage1_root', 'OCT_ONH_STAGE1_ROOT', str(resolve_stage1_root()))
    stage2_root = resolve_priority_value(args.stage2_root, config, 'stage2_root', 'OCT_ONH_STAGE2_ROOT', str(resolve_stage2_root()))
    review_bundle_dir = resolve_priority_value(args.review_bundle_dir, config, 'review_bundle_dir', 'OCT_ONH_REVIEW_BUNDLE_DIR', None)
    review_complete = resolve_bool_priority(args.review_complete, config, 'review_complete', 'OCT_ONH_REVIEW_COMPLETE', False)
    force = resolve_bool_priority(args.force, config, 'force', 'OCT_ONH_FORCE', False)
    return {
        'stage1_root': stage1_root,
        'stage2_root': stage2_root,
        'review_bundle_dir': review_bundle_dir,
        'review_complete': review_complete,
        'force': force,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run Stage2 workflow from Stage1 artifacts and reviewed Labelme JSON.')
    parser.add_argument('--config', default=None)
    parser.add_argument('--stage1-root', default=None)
    parser.add_argument('--stage2-root', default=None)
    parser.add_argument('--review-bundle-dir', default=None)
    parser.add_argument('--review-complete', action='store_true', default=None)
    parser.add_argument('--force', action='store_true', default=None)
    args = parser.parse_args(argv)

    try:
        resolved = _resolve_cli_paths(args)
        result = run_stage2(**resolved)
    except (workflow_shared.CoordinateExportError, FileNotFoundError, ValueError) as exc:
        print(f'ERROR: {exc}')
        return 1

    print(json.dumps(result, indent=2))
    return 0
