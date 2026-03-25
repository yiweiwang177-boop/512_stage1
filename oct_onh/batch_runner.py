import argparse
import json
from pathlib import Path

from oct_onh.stage1_runner import run_stage1
from oct_onh.stage2_runner import run_stage2
from oct_onh.workflow_contract import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_NNUNET_RESULTS_ROOT,
    build_batch_manifest,
    load_json_config,
    read_json,
    resolve_bool_priority,
    resolve_priority_value,
    write_batch_manifest,
)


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


def _load_case_list(case_list_path: str) -> list[dict]:
    payload = read_json(Path(case_list_path).expanduser().resolve())
    if not isinstance(payload, list):
        raise ValueError('Case list JSON must be an array.')
    jobs = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError('Each case list item must be an object.')
        if 'case_dir' in item and item['case_dir']:
            case_dir = Path(item['case_dir']).expanduser().resolve()
            job = _case_dir_case_job(
                case_dir=case_dir,
                stage1_root_template=item.get('stage1_root_template'),
                stage2_root_template=item.get('stage2_root_template'),
                review_bundle_dir_template=item.get('review_bundle_dir_template'),
            )
            jobs.append({**job, **{k: v for k, v in item.items() if k not in job}})
            continue
        required = ('case_id', 'input_root', 'stage1_root', 'stage2_root')
        missing = [key for key in required if not item.get(key)]
        if missing:
            raise ValueError(f'Case list item missing required keys: {missing}')
        jobs.append(item)
    return jobs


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


def _batch_output_root(cases_root, case_list_path) -> Path:
    if cases_root is not None:
        return Path(cases_root).expanduser().resolve()
    return Path(case_list_path).expanduser().resolve().parent


def run_stage1_batch(cases_root=None, case_list_path=None, stage1_root_template=None, stage2_root_template=None, review_bundle_dir_template=None, nnunet_results_root=None, force=False) -> dict:
    jobs = discover_case_jobs(cases_root, case_list_path, stage1_root_template, stage2_root_template, review_bundle_dir_template)
    manifest_cases = []
    failures = 0
    for job in jobs:
        try:
            result = run_stage1(
                input_root=job['input_root'],
                stage1_root=job['stage1_root'],
                nnunet_results_root=nnunet_results_root,
                force=force,
            )
            low_confidence = _read_low_confidence_flag(Path(job['stage1_root']))
            manifest_cases.append({
                'case_id': result['case_id'],
                'case_key': result.get('case_key'),
                'input_root': str(job['input_root']),
                'stage': 'stage1',
                'status': 'completed',
                'stage_root': str(job['stage1_root']),
                'low_confidence': low_confidence,
                'manual_review_pending': True,
                'manual_review_pending_reason': 'stage1_completed_waiting_for_manual_review',
                'error_message': None,
                'skipped': result.get('skipped', False),
            })
        except Exception as exc:
            failures += 1
            manifest_cases.append({
                'case_id': job.get('case_id') or Path(job['input_root']).name,
                'case_key': None,
                'input_root': str(job['input_root']),
                'stage': 'stage1',
                'status': 'failed',
                'stage_root': str(job['stage1_root']),
                'low_confidence': False,
                'manual_review_pending': False,
                'manual_review_pending_reason': None,
                'error_message': str(exc),
                'skipped': False,
            })
    manifest = build_batch_manifest('stage1', manifest_cases)
    manifest_path = write_batch_manifest(_batch_output_root(cases_root, case_list_path), 'stage1', manifest)
    return {
        'stage': 'stage1',
        'case_count': len(manifest_cases),
        'failure_count': failures,
        'batch_manifest_path': str(manifest_path),
        'cases': manifest_cases,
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
                'input_root': str(job['input_root']),
                'stage': 'stage2',
                'status': 'completed',
                'stage_root': str(job['stage2_root']),
                'low_confidence': bool(stage3_ready.get('low_confidence_present')),
                'manual_review_pending': False,
                'manual_review_pending_reason': None,
                'error_message': None,
                'skipped': result.get('skipped', False),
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
                'input_root': str(job['input_root']),
                'stage': 'stage2',
                'status': 'failed',
                'stage_root': str(job['stage2_root']),
                'low_confidence': False,
                'manual_review_pending': manual_review_pending_reason is not None,
                'manual_review_pending_reason': manual_review_pending_reason,
                'error_message': error_message,
                'skipped': False,
            })
    manifest = build_batch_manifest('stage2', manifest_cases)
    manifest_path = write_batch_manifest(_batch_output_root(cases_root, case_list_path), 'stage2', manifest)
    return {
        'stage': 'stage2',
        'case_count': len(manifest_cases),
        'failure_count': failures,
        'batch_manifest_path': str(manifest_path),
        'cases': manifest_cases,
    }


def _resolve_batch_args(args, stage_name: str) -> dict:
    config = load_json_config(args.config)
    resolved = {
        'cases_root': resolve_priority_value(args.cases_root, config, 'cases_root', 'OCT_ONH_CASES_ROOT', None),
        'case_list_path': resolve_priority_value(args.case_list, config, 'case_list_path', 'OCT_ONH_CASE_LIST_PATH', None),
        'stage1_root_template': resolve_priority_value(args.stage1_root_template, config, 'stage1_root_template', 'OCT_ONH_STAGE1_ROOT_TEMPLATE', None),
        'stage2_root_template': resolve_priority_value(args.stage2_root_template, config, 'stage2_root_template', 'OCT_ONH_STAGE2_ROOT_TEMPLATE', None),
        'review_bundle_dir_template': resolve_priority_value(args.review_bundle_dir_template, config, 'review_bundle_dir_template', 'OCT_ONH_REVIEW_BUNDLE_DIR_TEMPLATE', None),
        'force': resolve_bool_priority(args.force, config, 'force', 'OCT_ONH_FORCE', False),
    }
    if stage_name == 'stage1':
        resolved['nnunet_results_root'] = resolve_priority_value(
            args.nnunet_results_root,
            config,
            'nnunet_results_root',
            'OCT_ONH_NNUNET_RESULTS_ROOT',
            str(DEFAULT_NNUNET_RESULTS_ROOT),
        )
    return resolved


def stage1_batch_main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run Stage1 in batch mode.')
    parser.add_argument('--config', default=None)
    parser.add_argument('--cases-root', default=None)
    parser.add_argument('--case-list', default=None)
    parser.add_argument('--stage1-root-template', default=None)
    parser.add_argument('--stage2-root-template', default=None)
    parser.add_argument('--review-bundle-dir-template', default=None)
    parser.add_argument('--nnunet-results-root', default=None)
    parser.add_argument('--force', action='store_true', default=None)
    args = parser.parse_args(argv)
    try:
        resolved = _resolve_batch_args(args, 'stage1')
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
        resolved = _resolve_batch_args(args, 'stage2')
        result = run_stage2_batch(**resolved)
    except Exception as exc:
        print(f'ERROR: {exc}')
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result['failure_count'] else 0
