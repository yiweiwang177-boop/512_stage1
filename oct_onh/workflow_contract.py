import json
import os
from pathlib import Path


STAGE1_SCHEMA_VERSION = 1
STAGE2_SCHEMA_VERSION = 1

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASE_ROOT = REPO_ROOT / 'cases' / 'example_case'
DEFAULT_INPUT_ROOT = DEFAULT_CASE_ROOT / 'input'
DEFAULT_STAGE1_ROOT = DEFAULT_CASE_ROOT / 'artifacts' / 'stage1'
DEFAULT_STAGE2_ROOT = DEFAULT_CASE_ROOT / 'artifacts' / 'stage2'
DEFAULT_NNUNET_RESULTS_ROOT = REPO_ROOT / 'weights'

STAGE1_REQUIRED_KEYS = {
    'schema_version',
    'workflow_stage',
    'case_id',
    'source',
    'slice_count',
    'matched_stems',
    'artifacts',
    'slices',
}


def write_json(path: Path, payload, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        if compact:
            json.dump(payload, handle, separators=(',', ':'))
        else:
            json.dump(payload, handle, indent=2)


def relative_path(base_dir: Path, target_path: Path) -> str:
    return Path(os.path.relpath(target_path, start=base_dir)).as_posix()


def resolve_relative_path(base_dir: Path, relative: str) -> Path:
    return (base_dir / Path(relative)).resolve()


def resolve_input_root(input_root=None) -> Path:
    root = Path(input_root) if input_root else DEFAULT_INPUT_ROOT
    return root.expanduser().resolve()


def resolve_stage1_root(stage1_root=None) -> Path:
    root = Path(stage1_root) if stage1_root else DEFAULT_STAGE1_ROOT
    return root.expanduser().resolve()


def resolve_stage2_root(stage2_root=None) -> Path:
    root = Path(stage2_root) if stage2_root else DEFAULT_STAGE2_ROOT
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
        'segmentation_stack': root / 'segmentation_stack.npy',
        'low_conf_summary': root / 'low_conf_summary.json',
        'low_conf_stems': root / 'low_conf_stems.txt',
        'review_bundle_dir': root / 'review_bundle',
        'qc_dir': root / 'qc',
        'qc_selection': root / 'qc' / 'qc_selection.json',
    }


def stage2_layout(stage2_root: Path, case_id: str) -> dict:
    root = stage2_root.resolve()
    return {
        'root': root,
        'stage2_results': root / 'stage2_results.json',
        'final_export_dir': root / 'final_export' / 'coordinates',
        'final_export': root / 'final_export' / 'coordinates' / f'{case_id}.coordinates.json',
    }


def review_image_path(stage1_root: Path, stem: str) -> Path:
    return stage1_layout(stage1_root)['review_bundle_dir'] / f'{stem}.png'


def review_json_path(stage1_root: Path, stem: str) -> Path:
    return stage1_layout(stage1_root)['review_bundle_dir'] / f'{stem}.json'


def qc_image_path(stage1_root: Path, stem: str, qc_kind: str) -> Path:
    return stage1_layout(stage1_root)['qc_dir'] / f'{qc_kind}_{stem}.workflow_qc.png'


def _build_labelme_shapes(left_point: list, right_point: list) -> list:
    return [
        {
            'label': 'left_endpoint',
            'points': [[float(left_point[0]), float(left_point[1])]],
            'group_id': None,
            'description': '',
            'shape_type': 'point',
            'flags': {},
        },
        {
            'label': 'right_endpoint',
            'points': [[float(right_point[0]), float(right_point[1])]],
            'group_id': None,
            'description': '',
            'shape_type': 'point',
            'flags': {},
        },
    ]


def write_labelme_review_json(path: Path, image_path: str, image_shape: tuple, left_point: list, right_point: list) -> None:
    payload = {
        'version': '5.5.0',
        'flags': {},
        'shapes': _build_labelme_shapes(left_point, right_point),
        'imagePath': image_path,
        'imageData': None,
        'imageHeight': int(image_shape[0]),
        'imageWidth': int(image_shape[1]),
    }
    write_json(path, payload, compact=False)


def read_review_points(review_json_path: Path) -> dict:
    with review_json_path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    points_by_label = {}
    for shape in payload.get('shapes', []):
        label = shape.get('label')
        points = shape.get('points') or []
        if label not in ('left_endpoint', 'right_endpoint') or len(points) != 1:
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
    low_conf_stems = [item['stem'] for item in payload.get('low_confidence_slices', [])]
    layout['low_conf_stems'].write_text('\n'.join(low_conf_stems), encoding='utf-8')
    return layout['low_conf_summary'], layout['low_conf_stems']


def write_qc_selection(stage1_root: Path, payload: dict) -> Path:
    path = stage1_layout(stage1_root)['qc_selection']
    write_json(path, payload, compact=False)
    return path


def load_stage1_results(stage1_root: Path) -> tuple[dict, Path]:
    manifest_path = stage1_layout(stage1_root)['stage1_results']
    if not manifest_path.exists():
        raise FileNotFoundError(f'Missing stage-1 results manifest: {manifest_path}')
    with manifest_path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    missing_keys = sorted(STAGE1_REQUIRED_KEYS - set(payload))
    if missing_keys:
        raise ValueError(f'Invalid stage1_results.json; missing keys: {missing_keys}')
    return payload, manifest_path
