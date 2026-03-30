import json
import os
from datetime import datetime, timezone
from pathlib import Path


STAGE1_SCHEMA_VERSION = 2
STAGE2_SCHEMA_VERSION = 2
STAGE2_CANONICAL_SCHEMA_VERSION = 'v1'
STATUS_SCHEMA_VERSION = 1
BATCH_MANIFEST_SCHEMA_VERSION = 1
STAGE3_READY_SCHEMA_VERSION = 1

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = REPO_ROOT / 'data'
DEFAULT_OUTPUT_ROOT = REPO_ROOT / 'runs'
DEFAULT_WEIGHTS_ROOT = REPO_ROOT / 'weights'
DEFAULT_CASE_ROOT = REPO_ROOT / 'cases' / 'example_case'
DEFAULT_INPUT_ROOT = DEFAULT_DATA_ROOT
DEFAULT_STAGE1_ROOT = DEFAULT_OUTPUT_ROOT / 'stage1'
DEFAULT_STAGE2_ROOT = DEFAULT_OUTPUT_ROOT / 'stage2'
DEFAULT_BATCH_STAGE1_ROOT = DEFAULT_OUTPUT_ROOT / 'stage1'
DEFAULT_BATCH_STAGE2_ROOT = DEFAULT_OUTPUT_ROOT / 'stage2'
DEFAULT_NNUNET_RESULTS_ROOT = DEFAULT_WEIGHTS_ROOT
DEFAULT_CONFIG_PATH = REPO_ROOT / 'configs' / 'workflow.config.json'
REVIEW_POINT_LABELS = ('left_endpoint', 'right_endpoint', 'bmo_left', 'bmo_right')

STAGE1_REQUIRED_KEYS = {
    'schema_version',
    'workflow_stage',
    'case_id',
    'case_key',
    'patient_name',
    'patient_id',
    'laterality',
    'diagnosis',
    'stage',
    'source',
    'slice_count',
    'matched_stems',
    'artifacts',
    'slices',
}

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


def resolve_relative_path(base_dir: Path, relative: str) -> Path:
    return (base_dir / Path(relative)).resolve()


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


def resolve_input_root(input_root=None) -> Path:
    root = Path(input_root) if input_root else Path(os.environ.get('OCT_DATA_ROOT', str(DEFAULT_INPUT_ROOT)))
    return root.expanduser().resolve()


def resolve_output_root(output_root=None) -> Path:
    root = Path(output_root) if output_root else Path(os.environ.get('OCT_OUTPUT_ROOT', str(DEFAULT_OUTPUT_ROOT)))
    return root.expanduser().resolve()


def resolve_weights_root(weights_root=None) -> Path:
    root = Path(weights_root) if weights_root else Path(os.environ.get('OCT_WEIGHTS_ROOT', str(DEFAULT_NNUNET_RESULTS_ROOT)))
    return root.expanduser().resolve()


def resolve_stage1_root(stage1_root=None) -> Path:
    root = Path(stage1_root) if stage1_root else resolve_output_root() / 'stage1'
    return root.expanduser().resolve()


def resolve_stage2_root(stage2_root=None) -> Path:
    root = Path(stage2_root) if stage2_root else resolve_output_root() / 'stage2'
    return root.expanduser().resolve()


def resolve_review_bundle_dir(stage1_root: Path, review_bundle_dir=None) -> Path:
    if review_bundle_dir is not None:
        return Path(review_bundle_dir).expanduser().resolve()
    return stage1_layout(stage1_root)['review_bundle_dir']


def stage1_layout(stage1_root: Path) -> dict:
    root = stage1_root.resolve()
    return {
        'root': root,
        'stage1_results': root / 'stage1_results.json',
        'volume_geometry_ready': root / 'volume_geometry_ready.json',
        'segmentation_stack': root / 'segmentation_stack.npy',
        'low_conf_summary': root / 'low_conf_summary.json',
        'low_conf_stems': root / 'low_conf_stems.txt',
        'review_bundle_dir': root / 'review_bundle',
        'qc_dir': root / 'qc',
        'qc_selection': root / 'qc' / 'qc_selection.json',
        'status': root / 'status.json',
        'failure': root / 'failure.json',
    }


def stage2_layout(stage2_root: Path, case_id: str) -> dict:
    root = stage2_root.resolve()
    return {
        'root': root,
        'stage2_results': root / 'stage2_results.json',
        'stage3_ready': root / 'stage3_ready.json',
        'final_export_dir': root / 'final_export' / 'coordinates',
        'final_export': root / 'final_export' / 'coordinates' / f'{case_id}.coordinates.json',
        'status': root / 'status.json',
        'failure': root / 'failure.json',
    }


def batch_layout(output_root: Path, stage_name: str) -> dict:
    root = output_root.resolve()
    return {
        'root': root,
        'manifest': root / f'{stage_name}_batch_manifest.json',
    }


def review_image_path(stage1_root: Path, slice_stem: str) -> Path:
    return stage1_layout(stage1_root)['review_bundle_dir'] / f'{slice_stem}.png'


def review_json_path(stage1_root: Path, slice_stem: str) -> Path:
    return stage1_layout(stage1_root)['review_bundle_dir'] / f'{slice_stem}.json'


def qc_image_path(stage1_root: Path, slice_stem: str, qc_kind: str) -> Path:
    return stage1_layout(stage1_root)['qc_dir'] / f'{qc_kind}_{slice_stem}.workflow_qc.png'


def _build_labelme_shapes(review_points: dict) -> list:
    shapes = []
    for label in REVIEW_POINT_LABELS:
        point = review_points[label]
        shapes.append({
            'label': label,
            'points': [[float(point[0]), float(point[1])]],
            'group_id': None,
            'description': '',
            'shape_type': 'point',
            'flags': {},
        })
    return shapes


def write_labelme_review_json(path: Path, image_path: str, image_shape: tuple, review_points: dict) -> None:
    payload = {
        'version': '5.5.0',
        'flags': {},
        'shapes': _build_labelme_shapes(review_points),
        'imagePath': image_path,
        'imageData': None,
        'imageHeight': int(image_shape[0]),
        'imageWidth': int(image_shape[1]),
    }
    write_json(path, payload, compact=False)


def read_review_points(review_json_path: Path) -> dict:
    payload = read_json(review_json_path)
    points_by_label = {}
    for shape in payload.get('shapes', []):
        label = shape.get('label')
        points = shape.get('points') or []
        if label not in REVIEW_POINT_LABELS or len(points) != 1:
            continue
        x_value, y_value = points[0]
        points_by_label[label] = [int(round(x_value)), int(round(y_value))]
    missing = sorted(set(('left_endpoint', 'right_endpoint')) - set(points_by_label))
    if missing:
        raise ValueError(f'Review JSON missing endpoint labels {missing}: {review_json_path}')
    return points_by_label


def write_low_conf_summary(stage1_root: Path, payload: dict) -> tuple[Path, Path]:
    layout = stage1_layout(stage1_root)
    write_json(layout['low_conf_summary'], payload, compact=False)
    low_conf_stems = [item['slice_stem'] for item in payload.get('low_confidence_slices', [])]
    layout['low_conf_stems'].write_text('\n'.join(low_conf_stems), encoding='utf-8')
    return layout['low_conf_summary'], layout['low_conf_stems']


def write_qc_selection(stage1_root: Path, payload: dict) -> Path:
    path = stage1_layout(stage1_root)['qc_selection']
    write_json(path, payload, compact=False)
    return path


def _status_payload(case_id: str, case_key: str, stage: str, status: str, started_at=None, completed_at=None, error_message=None):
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


def start_status(path: Path, case_id: str, case_key: str, stage: str) -> dict:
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


def fail_status(path: Path, running_payload: dict | None, case_id: str, case_key: str, stage: str, error_message: str) -> dict:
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


def build_failure_payload(case_id: str, case_key: str, stage: str, error: Exception, context: dict | None = None) -> dict:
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
    if not status:
        return False
    if status.get('status') != STATUS_COMPLETED:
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


def load_stage1_results(stage1_root: Path) -> tuple[dict, Path]:
    manifest_path = stage1_layout(stage1_root)['stage1_results']
    if not manifest_path.exists():
        raise FileNotFoundError(f'Missing stage-1 results manifest: {manifest_path}')
    payload = read_json(manifest_path)
    missing_keys = sorted(STAGE1_REQUIRED_KEYS - set(payload))
    if missing_keys:
        raise ValueError(f'Invalid stage1_results.json; missing keys: {missing_keys}')
    return payload, manifest_path
