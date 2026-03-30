import argparse
import json
import warnings
from pathlib import Path

from oct_onh.excel_manifest import load_excel_manifest
from oct_onh.stage1_runner import run_stage1
from oct_onh.stage2_runner import run_stage2
from oct_onh.workflow_contract import (
    DEFAULT_CONFIG_PATH,
    build_batch_manifest,
    load_json_config,
    read_json,
    resolve_bool_priority,
    resolve_input_root,
    resolve_output_root,
    resolve_priority_value,
    resolve_weights_root,
    write_batch_manifest,
)


def _format_stage_root(template: str | None, default_root: Path, case_id: str) -> str:
    if template:
        return str(Path(template.format(case_id=case_id)).expanduser().resolve())
    return str((default_root / case_id).resolve())


def _batch_output_root(output_root=None) -> Path:
    return resolve_output_root(output_root)


def _stage1_manifest_entry(result: dict, manifest_case, stage1_root: str, stage2_root: str, low_confidence: bool) -> dict:
    geometry_complete = result.get('volume_geometry_ready_path') is not None
    return {
        'case_id': result['case_id'],
        'case_key': result.get('case_key'),
        'patient_name': manifest_case.patient_name,
        'patient_id': manifest_case.patient_id,
        'laterality': manifest_case.laterality,
        'diagnosis': manifest_case.diagnosis,
        'stage_label': manifest_case.stage,
        'source_excel': manifest_case.source_excel,
        'source_row_index': manifest_case.source_row_index,
        'input_root': None,
        'stage': 'stage1',
        'status': 'completed',
        'stage1_root': stage1_root,
        'stage2_root': stage2_root,
        'stage_root': stage1_root,
        'low_confidence': low_confidence,
        'manual_review_pending': not geometry_complete,
        'manual_review_pending_reason': None if geometry_complete else 'stage1_completed_waiting_for_manual_review',
        'error_message': None,
        'skipped': result.get('skipped', False),
    }


def _load_case_list(case_list_path: str) -> list[dict]:
    payload = read_json(Path(case_list_path).expanduser().resolve())
    if isinstance(payload, dict):
        payload = payload.get('cases')
    if not isinstance(payload, list):
        raise ValueError('Case list JSON must be an array or an object with a "cases" array.')
    jobs = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError('Each case list item must be an object.')
        stage1_root = item.get('stage1_root') or item.get('stage_root')
        stage2_root = item.get('stage2_root')
        if not stage1_root:
            raise ValueError('Case list item missing required key: stage1_root')
        if not stage2_root:
            case_id = item.get('case_id') or Path(stage1_root).name
            stage2_root = str((resolve_output_root() / 'stage2' / case_id).resolve())
        jobs.append({
            **item,
            'case_id': item.get('case_id') or Path(stage1_root).name,
            'stage1_root': stage1_root,
            'stage2_root': stage2_root,
            'review_bundle_dir': item.get('review_bundle_dir'),
        })
    return jobs


def _case_dir_case_job(case_dir: Path, stage1_root_template=None, stage2_root_template=None, review_bundle_dir_template=None) -> dict:
    case_dir = case_dir.resolve()
    case_id = case_dir.name
    return {
        'case_id': case_id,
        'case_dir': str(case_dir),
        'input_root': str(case_dir / 'input'),
        'stage1_root': str(Path(stage1_root_template.format(case_id=case_id)).resolve()) if stage1_root_template else str((case_dir / 'artifacts' / 'stage1').resolve()),
        'stage2_root': str(Path(stage2_root_template.format(case_id=case_id)).resolve()) if stage2_root_template else str((case_dir / 'artifacts' / 'stage2').resolve()),
        'review_bundle_dir': str(Path(review_bundle_dir_template.format(case_id=case_id)).resolve()) if review_bundle_dir_template else None,
    }


def discover_case_jobs(cases_root=None, case_list_path=None, stage1_root_template=None, stage2_root_template=None, review_bundle_dir_template=None) -> list[dict]:
    jobs = []
    if cases_root is not None:
        cases_root_path = Path(cases_root).expanduser().resolve()
        for item in sorted(cases_root_path.iterdir()):
            if not item.is_dir():
                continue
            jobs.append(
                _case_dir_case_job(
                    case_dir=item,
                    stage1_root_template=stage1_root_template,
                    stage2_root_template=stage2_root_template,
                    review_bundle_dir_template=review_bundle_dir_template,
                )
            )
    if case_list_path is not None:
        jobs.extend(_load_case_list(case_list_path))
    if not jobs:
        raise ValueError('No case jobs discovered. Provide --cases-root and/or --case-list.')
    return jobs


def _read_low_confidence_flag(stage1_root: Path) -> bool:
    summary_path = stage1_root / 'low_conf_summary.json'
    if not summary_path.exists():
        return False
    payload = read_json(summary_path)
    return bool(payload.get('low_confidence_slices'))


def run_stage1_batch(
    excel_files=None,
    excel_dir=None,
    group_root=None,
    group_directory_map=None,
    stage1_root=None,
    stage1_root_template=None,
    stage2_root_template=None,
    nnunet_results_root=None,
    max_cases=None,
    force=False,
) -> dict:
    if group_directory_map is not None:
        warnings.warn(
            'group_directory_map is deprecated and no longer required by the cloud main path.',
            DeprecationWarning,
            stacklevel=2,
        )
    manifest_cases = load_excel_manifest(excel_files=excel_files, excel_dir=excel_dir)
    if max_cases is not None:
        manifest_cases = manifest_cases[:max_cases]
    default_stage1_root = resolve_output_root() / 'stage1'
    default_stage2_root = resolve_output_root() / 'stage2'
    if stage1_root is not None and len(manifest_cases) != 1:
        raise ValueError('--stage1-root can only be used when the Excel manifest resolves to exactly one case.')

    manifest_entries = []
    failures = 0
    for manifest_case in manifest_cases:
        resolved_stage1_root = str(Path(stage1_root).expanduser().resolve()) if stage1_root else _format_stage_root(stage1_root_template, default_stage1_root, manifest_case.case_id)
        resolved_stage2_root = _format_stage_root(stage2_root_template, default_stage2_root, manifest_case.case_id)
        try:
            result = run_stage1(
                manifest_case=manifest_case,
                group_root=group_root,
                group_directory_map=group_directory_map,
                stage1_root=resolved_stage1_root,
                nnunet_results_root=nnunet_results_root,
                force=force,
            )
            low_confidence = _read_low_confidence_flag(Path(resolved_stage1_root))
            manifest_entries.append(_stage1_manifest_entry(result, manifest_case, resolved_stage1_root, resolved_stage2_root, low_confidence))
        except Exception as exc:
            failures += 1
            manifest_entries.append({
                'case_id': manifest_case.case_id,
                'case_key': None,
                'patient_name': manifest_case.patient_name,
                'patient_id': manifest_case.patient_id,
                'laterality': manifest_case.laterality,
                'diagnosis': manifest_case.diagnosis,
                'stage_label': manifest_case.stage,
                'source_excel': manifest_case.source_excel,
                'source_row_index': manifest_case.source_row_index,
                'input_root': None,
                'stage': 'stage1',
                'status': 'failed',
                'stage1_root': resolved_stage1_root,
                'stage2_root': resolved_stage2_root,
                'stage_root': resolved_stage1_root,
                'low_confidence': False,
                'manual_review_pending': False,
                'manual_review_pending_reason': None,
                'error_message': str(exc),
                'skipped': False,
            })
    manifest = build_batch_manifest('stage1', manifest_entries)
    manifest_path = write_batch_manifest(_batch_output_root(), 'stage1', manifest)
    return {
        'stage': 'stage1',
        'case_count': len(manifest_entries),
        'failure_count': failures,
        'batch_manifest_path': str(manifest_path),
        'cases': manifest_entries,
    }


def run_stage2_batch(cases_root=None, case_list_path=None, stage1_root_template=None, stage2_root_template=None, review_bundle_dir_template=None, force=False) -> dict:
    jobs = discover_case_jobs(cases_root, case_list_path, stage1_root_template, stage2_root_template, review_bundle_dir_template)
    manifest_cases = []
    failures = 0
    for job in jobs:
        try:
            result = run_stage2(
                stage1_root=job['stage1_root'],
                stage2_root=job['stage2_root'],
                review_bundle_dir=job.get('review_bundle_dir'),
                review_complete=True,
                force=force,
            )
            stage3_ready = read_json(Path(result['stage3_ready_path']))
            manifest_cases.append({
                'case_id': result['case_id'],
                'case_key': result.get('case_key'),
                'patient_name': stage3_ready.get('patient_name'),
                'patient_id': stage3_ready.get('patient_id'),
                'laterality': stage3_ready.get('laterality'),
                'diagnosis': stage3_ready.get('diagnosis'),
                'stage_label': stage3_ready.get('stage'),
                'input_root': job.get('input_root'),
                'stage': 'stage2',
                'status': 'completed',
                'stage1_root': str(job['stage1_root']),
                'stage2_root': str(job['stage2_root']),
                'stage_root': str(job['stage2_root']),
                'low_confidence': bool(stage3_ready.get('low_confidence_present')),
                'manual_review_pending': False,
                'manual_review_pending_reason': None,
                'error_message': None,
                'skipped': result.get('skipped', False),
                'stage3_ready_path': result['stage3_ready_path'],
            })
        except Exception as exc:
            failures += 1
            error_message = str(exc)
            manual_review_pending_reason = None
            if 'reviewed json' in error_message.lower() or 'review_bundle' in error_message.lower() or 'expected_reviews' in error_message.lower():
                manual_review_pending_reason = 'review_bundle_incomplete'
            manifest_cases.append({
                'case_id': job.get('case_id') or Path(job['stage1_root']).name,
                'case_key': None,
                'patient_name': job.get('patient_name'),
                'patient_id': job.get('patient_id'),
                'laterality': job.get('laterality'),
                'diagnosis': job.get('diagnosis'),
                'stage_label': job.get('stage_label'),
                'input_root': job.get('input_root'),
                'stage': 'stage2',
                'status': 'failed',
                'stage1_root': str(job['stage1_root']),
                'stage2_root': str(job['stage2_root']),
                'stage_root': str(job['stage2_root']),
                'low_confidence': False,
                'manual_review_pending': manual_review_pending_reason is not None,
                'manual_review_pending_reason': manual_review_pending_reason,
                'error_message': error_message,
                'skipped': False,
            })
    manifest = build_batch_manifest('stage2', manifest_cases)
    manifest_path = write_batch_manifest(_batch_output_root(), 'stage2', manifest)
    return {
        'stage': 'stage2',
        'case_count': len(manifest_cases),
        'failure_count': failures,
        'batch_manifest_path': str(manifest_path),
        'cases': manifest_cases,
    }


def _resolve_stage1_batch_args(args) -> dict:
    config = load_json_config(args.config)
    return {
        'excel_files': args.excel_file or config.get('excel_files'),
        'excel_dir': args.excel_dir if args.excel_dir is not None else config.get('excel_dir'),
        'group_root': resolve_priority_value(args.group_root, config, 'group_root', 'OCT_DATA_ROOT', str(resolve_input_root())),
        'group_directory_map': config.get('group_directory_map'),
        'stage1_root': resolve_priority_value(args.stage1_root, config, 'stage1_root', 'OCT_ONH_STAGE1_ROOT', None),
        'stage1_root_template': resolve_priority_value(args.stage1_root_template, config, 'stage1_root_template', 'OCT_ONH_STAGE1_ROOT_TEMPLATE', None),
        'stage2_root_template': resolve_priority_value(args.stage2_root_template, config, 'stage2_root_template', 'OCT_ONH_STAGE2_ROOT_TEMPLATE', None),
        'nnunet_results_root': resolve_priority_value(args.nnunet_results_root, config, 'nnunet_results_root', 'OCT_WEIGHTS_ROOT', str(resolve_weights_root())),
        'max_cases': args.max_cases if args.max_cases is not None else config.get('max_cases'),
        'force': resolve_bool_priority(args.force, config, 'force', 'OCT_ONH_FORCE', False),
    }


def _resolve_stage2_batch_args(args) -> dict:
    config = load_json_config(args.config)
    return {
        'cases_root': resolve_priority_value(args.cases_root, config, 'cases_root', 'OCT_ONH_CASES_ROOT', None),
        'case_list_path': resolve_priority_value(args.case_list, config, 'case_list_path', 'OCT_ONH_CASE_LIST_PATH', None),
        'stage1_root_template': resolve_priority_value(args.stage1_root_template, config, 'stage1_root_template', 'OCT_ONH_STAGE1_ROOT_TEMPLATE', None),
        'stage2_root_template': resolve_priority_value(args.stage2_root_template, config, 'stage2_root_template', 'OCT_ONH_STAGE2_ROOT_TEMPLATE', None),
        'review_bundle_dir_template': resolve_priority_value(args.review_bundle_dir_template, config, 'review_bundle_dir_template', 'OCT_ONH_REVIEW_BUNDLE_DIR_TEMPLATE', None),
        'force': resolve_bool_priority(args.force, config, 'force', 'OCT_ONH_FORCE', False),
    }


def stage1_batch_main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run Stage1 in Excel-driven batch mode.')
    parser.add_argument('--config', default=None)
    parser.add_argument('--excel-file', action='append', default=None)
    parser.add_argument('--excel-dir', default=None)
    parser.add_argument('--group-root', default=None)
    parser.add_argument('--stage1-root', default=None)
    parser.add_argument('--stage1-root-template', default=None)
    parser.add_argument('--stage2-root-template', default=None)
    parser.add_argument('--nnunet-results-root', default=None)
    parser.add_argument('--max-cases', type=int, default=None)
    parser.add_argument('--force', action='store_true', default=None)
    args = parser.parse_args(argv)
    try:
        resolved = _resolve_stage1_batch_args(args)
        result = run_stage1_batch(**resolved)
    except Exception as exc:
        print(f'ERROR: {exc}')
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result['failure_count'] else 0


def stage2_batch_main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run Stage2 in batch mode.')
    parser.add_argument('--config', default=None)
    parser.add_argument('--cases-root', default=None)
    parser.add_argument('--case-list', default=None)
    parser.add_argument('--stage1-root-template', default=None)
    parser.add_argument('--stage2-root-template', default=None)
    parser.add_argument('--review-bundle-dir-template', default=None)
    parser.add_argument('--force', action='store_true', default=None)
    args = parser.parse_args(argv)
    try:
        resolved = _resolve_stage2_batch_args(args)
        result = run_stage2_batch(**resolved)
    except Exception as exc:
        print(f'ERROR: {exc}')
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result['failure_count'] else 0
