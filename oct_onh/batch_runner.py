import argparse
import json
from pathlib import Path

from oct_onh.excel_manifest import load_excel_manifest
from oct_onh.stage1_runner import run_stage1
from oct_onh.workflow_contract import (
    build_batch_manifest,
    load_json_config,
    resolve_bool_priority,
    resolve_data_root,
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


def _stage1_manifest_entry(result: dict, manifest_case, stage1_root: str) -> dict:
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
        'stage': 'stage1',
        'status': 'completed',
        'input_kind': 'volume_512_dicom',
        'stage1_root': stage1_root,
        'stage_root': stage1_root,
        'stage1_results_path': result['stage1_results_path'],
        'volume_geometry_ready_path': result['volume_geometry_ready_path'],
        'volume_geometry_aligned_path': result['volume_geometry_aligned_path'],
        'onh3d_case_path': result['onh3d_case_path'],
        'onh3d_case_export_status': result.get('onh3d_case_export_status'),
        'preferred_stage3_input_path': result.get('preferred_stage3_input_path', result['onh3d_case_path']),
        'status_path': result.get('status_path'),
        'failure_path': result.get('failure_path'),
        'error_message': None,
        'skipped': result.get('skipped', False),
    }


def run_stage1_batch(
    *,
    excel_files=None,
    excel_dir=None,
    group_root=None,
    group_directory_map=None,
    stage1_root=None,
    stage1_root_template=None,
    nnunet_results_root=None,
    max_cases=None,
    force=False,
) -> dict:
    manifest_cases = load_excel_manifest(excel_files=excel_files, excel_dir=excel_dir)
    if max_cases is not None:
        manifest_cases = manifest_cases[:max_cases]

    default_stage1_root = resolve_output_root() / 'stage1'
    if stage1_root is not None and len(manifest_cases) != 1:
        raise ValueError('--stage1-root can only be used when the Excel manifest resolves to exactly one case.')

    manifest_entries = []
    failures = 0
    for manifest_case in manifest_cases:
        resolved_stage1_root = (
            str(Path(stage1_root).expanduser().resolve())
            if stage1_root
            else _format_stage_root(stage1_root_template, default_stage1_root, manifest_case.case_id)
        )
        try:
            result = run_stage1(
                manifest_case=manifest_case,
                group_root=group_root,
                group_directory_map=group_directory_map,
                stage1_root=resolved_stage1_root,
                nnunet_results_root=nnunet_results_root,
                force=force,
            )
            manifest_entries.append(_stage1_manifest_entry(result, manifest_case, resolved_stage1_root))
        except Exception as exc:
            failures += 1
            manifest_entries.append({
                'case_id': manifest_case.case_id,
                'case_key': manifest_case.case_id,
                'patient_name': manifest_case.patient_name,
                'patient_id': manifest_case.patient_id,
                'laterality': manifest_case.laterality,
                'diagnosis': manifest_case.diagnosis,
                'stage_label': manifest_case.stage,
                'source_excel': manifest_case.source_excel,
                'source_row_index': manifest_case.source_row_index,
                'stage': 'stage1',
                'status': 'failed',
                'input_kind': 'volume_512_dicom',
                'stage1_root': resolved_stage1_root,
                'stage_root': resolved_stage1_root,
                'stage1_results_path': None,
                'volume_geometry_ready_path': None,
                'volume_geometry_aligned_path': None,
                'onh3d_case_path': None,
                'onh3d_case_export_status': None,
                'preferred_stage3_input_path': None,
                'status_path': None,
                'failure_path': None,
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


def _resolve_stage1_batch_args(args) -> dict:
    config = load_json_config(args.config)
    return {
        'excel_files': args.excel_file or config.get('excel_files'),
        'excel_dir': args.excel_dir if args.excel_dir is not None else config.get('excel_dir'),
        'group_root': resolve_priority_value(args.group_root, config, 'group_root', 'OCT_DATA_ROOT', str(resolve_data_root())),
        'group_directory_map': config.get('group_directory_map'),
        'stage1_root': resolve_priority_value(args.stage1_root, config, 'stage1_root', 'OCT_ONH_STAGE1_ROOT', None),
        'stage1_root_template': resolve_priority_value(args.stage1_root_template, config, 'stage1_root_template', 'OCT_ONH_STAGE1_ROOT_TEMPLATE', None),
        'nnunet_results_root': resolve_priority_value(args.nnunet_results_root, config, 'nnunet_results_root', 'OCT_WEIGHTS_ROOT', str(resolve_weights_root())),
        'max_cases': args.max_cases if args.max_cases is not None else config.get('max_cases'),
        'force': resolve_bool_priority(args.force, config, 'force', 'OCT_ONH_FORCE', False),
    }


def stage1_batch_main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run the 512-only Stage1 direct-to-3D workflow in batch mode.')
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
        result = run_stage1_batch(**_resolve_stage1_batch_args(args))
    except Exception as exc:
        print(f'ERROR: {exc}')
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result['failure_count'] else 0
