import json
import os
from datetime import datetime, timezone
from pathlib import Path


STAGE1_SCHEMA_VERSION = 5
STATUS_SCHEMA_VERSION = 1
BATCH_MANIFEST_SCHEMA_VERSION = 3

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = REPO_ROOT / 'data'
DEFAULT_OUTPUT_ROOT = REPO_ROOT / 'runs'
DEFAULT_WEIGHTS_ROOT = REPO_ROOT / 'weights'
DEFAULT_STAGE1_ROOT = DEFAULT_OUTPUT_ROOT / 'stage1'
DEFAULT_CONFIG_PATH = REPO_ROOT / 'configs' / 'workflow.config.json'

STATUS_NOT_STARTED = 'not_started'
STATUS_RUNNING = 'running'
STATUS_COMPLETED = 'completed'
STATUS_FAILED = 'failed'


def now_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def atomic_write_json(path: Path, payload, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f'{path.name}.tmp')
    with temp_path.open('w', encoding='utf-8') as handle:
        if compact:
            json.dump(payload, handle, separators=(',', ':'))
        else:
            json.dump(payload, handle, indent=2)
    temp_path.replace(path)


def write_json(path: Path, payload, compact: bool = False) -> None:
    atomic_write_json(path, payload, compact=compact)


def read_json(path: Path):
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def relative_path(base_dir: Path, target_path: Path) -> str:
    return Path(os.path.relpath(target_path, start=base_dir)).as_posix()


def load_json_config(config_path=None) -> dict:
    if config_path is None:
        return {}
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f'Config file does not exist: {path}')
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f'Config file must contain a JSON object: {path}')
    return payload


def resolve_priority_value(cli_value, config: dict, config_key: str, env_name: str, default_value):
    if cli_value is not None:
        return cli_value
    if config_key in config and config[config_key] is not None:
        return config[config_key]
    env_value = os.environ.get(env_name)
    if env_value is not None:
        return env_value
    return default_value


def resolve_bool_priority(cli_value, config: dict, config_key: str, env_name: str, default_value: bool) -> bool:
    if cli_value is not None:
        return bool(cli_value)
    if config_key in config and config[config_key] is not None:
        return bool(config[config_key])
    env_value = os.environ.get(env_name)
    if env_value is not None:
        return env_value.lower() in ('1', 'true', 'yes', 'on')
    return default_value


def resolve_data_root(data_root=None) -> Path:
    root = Path(data_root) if data_root else Path(os.environ.get('OCT_DATA_ROOT', str(DEFAULT_DATA_ROOT)))
    return root.expanduser().resolve()


def resolve_output_root(output_root=None) -> Path:
    root = Path(output_root) if output_root else Path(os.environ.get('OCT_OUTPUT_ROOT', str(DEFAULT_OUTPUT_ROOT)))
    return root.expanduser().resolve()


def resolve_weights_root(weights_root=None) -> Path:
    root = Path(weights_root) if weights_root else Path(os.environ.get('OCT_WEIGHTS_ROOT', str(DEFAULT_WEIGHTS_ROOT)))
    return root.expanduser().resolve()


def resolve_stage1_root(stage1_root=None) -> Path:
    root = Path(stage1_root) if stage1_root else DEFAULT_STAGE1_ROOT
    return root.expanduser().resolve()


def stage1_layout(stage1_root: Path) -> dict:
    root = stage1_root.resolve()
    return {
        'root': root,
        'stage1_results': root / 'stage1_results.json',
        'volume_geometry_ready': root / 'volume_geometry_ready.json',
        'volume_geometry_aligned': root / 'volume_geometry_aligned.json',
        'onh3d_case': root / 'onh3d_case.json',
        'volume_geometry_qc_top': root / 'volume_geometry_qc_top.png',
        'volume_geometry_qc_oblique': root / 'volume_geometry_qc_oblique.png',
        'volume_geometry_qc_side': root / 'volume_geometry_qc_side.png',
        'status': root / 'status.json',
        'failure': root / 'failure.json',
    }


def batch_layout(output_root: Path, stage_name: str) -> dict:
    root = output_root.resolve()
    return {
        'root': root,
        'manifest': root / f'{stage_name}_batch_manifest.json',
    }


def _status_payload(case_id: str, case_key: str | None, stage: str, status: str, started_at=None, completed_at=None, error_message=None):
    return {
        'schema_version': STATUS_SCHEMA_VERSION,
        'case_id': case_id,
        'case_key': case_key,
        'stage': stage,
        'status': status,
        'started_at': started_at,
        'updated_at': now_timestamp(),
        'completed_at': completed_at,
        'error_message': error_message,
    }


def read_status(path: Path) -> dict | None:
    if not path.exists():
        return None
    return read_json(path)


def write_status(path: Path, payload: dict) -> Path:
    write_json(path, payload, compact=False)
    return path


def start_status(path: Path, case_id: str, case_key: str | None, stage: str) -> dict:
    payload = _status_payload(
        case_id=case_id,
        case_key=case_key,
        stage=stage,
        status=STATUS_RUNNING,
        started_at=now_timestamp(),
        completed_at=None,
        error_message=None,
    )
    write_status(path, payload)
    return payload


def complete_status(path: Path, running_payload: dict) -> dict:
    payload = {
        **running_payload,
        'status': STATUS_COMPLETED,
        'updated_at': now_timestamp(),
        'completed_at': now_timestamp(),
        'error_message': None,
    }
    write_status(path, payload)
    return payload


def fail_status(path: Path, running_payload: dict | None, case_id: str, case_key: str | None, stage: str, error_message: str) -> dict:
    started_at = running_payload.get('started_at') if running_payload else None
    payload = _status_payload(
        case_id=case_id,
        case_key=case_key,
        stage=stage,
        status=STATUS_FAILED,
        started_at=started_at,
        completed_at=None,
        error_message=error_message,
    )
    write_status(path, payload)
    return payload


def write_failure(path: Path, payload: dict) -> Path:
    write_json(path, payload, compact=False)
    return path


def build_failure_payload(case_id: str, case_key: str | None, stage: str, error: Exception, context: dict | None = None) -> dict:
    return {
        'schema_version': STATUS_SCHEMA_VERSION,
        'case_id': case_id,
        'case_key': case_key,
        'stage': stage,
        'error_type': error.__class__.__name__,
        'error_message': str(error),
        'failed_at': now_timestamp(),
        'context': context or {},
    }


def is_stage_complete(status_path: Path, required_artifacts: list[Path]) -> bool:
    status = read_status(status_path)
    if not status or status.get('status') != STATUS_COMPLETED:
        return False
    return all(path.exists() for path in required_artifacts)


def build_batch_manifest(stage_name: str, case_entries: list[dict]) -> dict:
    return {
        'schema_version': BATCH_MANIFEST_SCHEMA_VERSION,
        'stage': stage_name,
        'generated_at': now_timestamp(),
        'case_count': len(case_entries),
        'cases': case_entries,
    }


def write_batch_manifest(output_root: Path, stage_name: str, payload: dict) -> Path:
    layout = batch_layout(output_root, stage_name)
    write_json(layout['manifest'], payload, compact=False)
    return layout['manifest']
