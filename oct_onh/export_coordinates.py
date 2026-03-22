import argparse
import gzip
import importlib
import importlib.util
import json
import os
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from oct_onh.loading_utils import load_gzip_binary
from oct_onh.octbscan import OCTBScan
from oct_onh.opticdisc import (
    OpticDiscCircularBScan,
    OpticDiscOCTEnfaceGroup,
    OpticDiscRadialBScan,
    compute_rnfl_mask_2d,
)


HEIDELBERG_LATERALITY = 'R'
HEIDELBERG_BSCAN_WIDTH_MM = 0.0057
HEIDELBERG_BSCAN_HEIGHT_MM = 0.0038
HEIDELBERG_ENFACE_RESOLUTION_MM = 0.0057
DEFAULT_SAMPLE_ID = 'heidelberg_example'
LFS_POINTER_PREFIX = b'version https://git-lfs.github.com/spec/v1'
XU_LINGXI_CASE_ID = 'xu_lingxi'
XU_LINGXI_EXPECTED_SLICE_COUNT = 12
XU_LINGXI_INPUT_ROOT = Path(r'D:\oct_shared\data\validation_sets\xu_lingxi')
XU_LINGXI_NNUNET_RESULTS_ROOT = Path(r'D:\nnUNet_data\nnUNet_results')
XU_LINGXI_NNUNET_MODEL_SUBPATH = Path('model') / 'nnUNet_plans'


class CoordinateExportError(RuntimeError):
    pass


class SegmentationSourceError(CoordinateExportError):
    pass


@dataclass
class HeidelbergSample:
    sample_id: str
    sample_dir: Path
    locations: list
    scan_paths: list
    image_shape: tuple


@dataclass
class ScanExtractionResult:
    scan_payload: dict
    qc_candidate: dict | None = None


@dataclass
class XuLingxiSlice:
    stem: str
    original_path: Path
    weicai_path: Path
    metadata_path: Path
    metadata: dict
    image_shape: tuple


@dataclass
class XuLingxiCase:
    case_id: str
    input_root: Path
    originals_dir: Path
    weicai_dir: Path
    metadata_dir: Path
    slices: list
    image_shape: tuple

    @property
    def stems(self) -> list:
        return [slice_case.stem for slice_case in self.slices]


def export_target_coordinates(
    sample_dir=None,
    segmentation_path=None,
    weights_path=None,
    qc=False,
    output_json_path=None,
    qc_image_path=None,
    compare_baseline=True,
    validate=True,
):
    total_start = time.perf_counter()

    sample = _load_heidelberg_sample(sample_dir)

    segmentation_start = time.perf_counter()
    segmentation, source = _resolve_segmentation_source(
        sample=sample,
        segmentation_path=segmentation_path,
        weights_path=weights_path,
    )
    segmentation_time = time.perf_counter() - segmentation_start

    extraction_start = time.perf_counter()
    scans_payload = []
    qc_candidate = None
    for index, (location, mask_2d) in enumerate(zip(sample.locations, segmentation)):
        extraction = _extract_scan_coordinates(
            scan_id=f'OCT-0_{index}',
            location=location,
            mask_2d=mask_2d,
            image_shape=sample.image_shape,
            validate=validate,
        )
        scans_payload.append(extraction.scan_payload)
        if extraction.qc_candidate is not None:
            extraction.qc_candidate['scan_image_path'] = str(sample.scan_paths[index])
        qc_candidate = _choose_qc_candidate(qc_candidate, extraction.qc_candidate)
    extraction_time = time.perf_counter() - extraction_start

    coordinates_payload = {
        'sample_id': sample.sample_id,
        'source': source,
        'scan_count': len(scans_payload),
        'scans': scans_payload,
    }

    output_json_path = Path(output_json_path) if output_json_path else _default_json_output_path(sample.sample_id)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open('w', encoding='utf-8') as handle:
        json.dump(coordinates_payload, handle, separators=(',', ':'))

    qc_start = time.perf_counter()
    qc_path = None
    if qc and qc_candidate is not None:
        qc_path = Path(qc_image_path) if qc_image_path else _default_qc_output_path(sample.sample_id)
        qc_path.parent.mkdir(parents=True, exist_ok=True)
        _render_qc_image(
            qc_candidate=qc_candidate,
            qc_path=qc_path,
        )
    qc_time = time.perf_counter() - qc_start

    total_time = time.perf_counter() - total_start
    timings = {
        'segmentation_load_or_inference_seconds': segmentation_time,
        'coordinate_extraction_seconds': extraction_time,
        'qc_render_seconds': qc_time,
        'total_runtime_seconds': total_time,
    }

    comparison = None
    if compare_baseline:
        baseline_seconds = _measure_baseline_runtime(sample=sample, segmentation=segmentation)
        speedup_ratio = None
        if baseline_seconds > 0:
            speedup_ratio = baseline_seconds / total_time
        comparison = {
            'baseline_runtime_seconds': baseline_seconds,
            'new_runtime_seconds': total_time,
            'speedup_ratio': speedup_ratio,
        }

    removed_work_note = (
        'Removed circular/radial thickness aggregation, MRW aggregation, PPA and LC/cup '
        'features, clock-hour/quadrant/TSNIT summaries, batch/report generation, '
        'multi-image QC, and eager loading of all OCT scan pixels.'
    )

    return {
        'coordinates': coordinates_payload,
        'timings': timings,
        'comparison': comparison,
        'qc_path': str(qc_path) if qc_path is not None else None,
        'qc_selection': _serialize_qc_selection(qc_candidate),
        'output_json_path': str(output_json_path),
        'removed_work_note': removed_work_note,
    }


def _load_heidelberg_sample(sample_dir=None) -> HeidelbergSample:
    resolved_dir = _resolve_sample_dir(sample_dir)
    locations_path = resolved_dir / 'locations.json'
    if not locations_path.exists():
        raise CoordinateExportError(f'Missing Heidelberg metadata file: {locations_path}')
    with locations_path.open('r', encoding='utf-8') as handle:
        locations = json.load(handle)

    scan_paths = [resolved_dir / f'OCT-0_{index}.png' for index in range(len(locations))]
    missing_scan_paths = [str(path) for path in scan_paths if not path.exists()]
    if missing_scan_paths:
        raise CoordinateExportError(f'Missing Heidelberg scan image(s): {missing_scan_paths}')

    image_shape = _read_png_shape(scan_paths[0])
    sample_id = resolved_dir.name if sample_dir is not None else DEFAULT_SAMPLE_ID
    return HeidelbergSample(
        sample_id=sample_id,
        sample_dir=resolved_dir,
        locations=locations,
        scan_paths=scan_paths,
        image_shape=image_shape,
    )


def _resolve_sample_dir(sample_dir=None) -> Path:
    if sample_dir is not None:
        path = Path(sample_dir).expanduser().resolve()
        if not path.exists():
            raise CoordinateExportError(f'Sample directory does not exist: {path}')
        return path

    repo_root = Path(__file__).resolve().parent.parent
    candidates = []
    attempted = []

    for env_name in ('OCT_ONH_DATA_ROOT', 'DATA_ROOT'):
        data_root = os.environ.get(env_name)
        if not data_root:
            continue
        data_root_path = Path(data_root)
        candidates.extend([
            data_root_path / 'validation_sets' / 'bundled_samples' / 'originals',
            data_root_path / 'validation_sets' / 'bundled_samples' / 'originals' / DEFAULT_SAMPLE_ID,
            data_root_path / 'samples' / DEFAULT_SAMPLE_ID,
        ])

    candidates.append(repo_root / 'data' / 'samples' / DEFAULT_SAMPLE_ID)

    for candidate in candidates:
        attempted.append(str(candidate))
        if _looks_like_sample_dir(candidate):
            return candidate.resolve()

    candidate_list = '; '.join(attempted)
    raise CoordinateExportError(
        f'Could not resolve the bundled Heidelberg sample. Checked: {candidate_list}'
    )


def _looks_like_sample_dir(path: Path) -> bool:
    return (
        path.exists()
        and (path / 'locations.json').exists()
        and any(path.glob('OCT-0_*.png'))
    )


def _read_png_shape(path: Path) -> tuple:
    with Image.open(path) as image:
        width, height = image.size
    return (height, width)


def _load_scan_pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


def _load_inference_pixels(path: Path) -> tuple[np.ndarray, dict]:
    with Image.open(path) as image:
        original_mode = image.mode
        original_array = np.array(image)
        original_shape = tuple(int(value) for value in original_array.shape)
        if original_array.ndim == 2:
            grayscale = original_array
            converted = False
            channel_count = 1
        else:
            grayscale = np.array(image.convert('L'))
            converted = True
            channel_count = int(original_array.shape[2]) if original_array.ndim >= 3 else 1
    return grayscale, {
        'path': str(path),
        'original_mode': original_mode,
        'original_shape': list(original_shape),
        'original_channel_count': channel_count,
        'converted_to_grayscale': converted,
        'single_channel_output_shape': [int(value) for value in grayscale.shape],
    }


def _prepare_inference_image_stack(scan_paths: list[Path]) -> tuple[np.ndarray, list]:
    images = []
    preprocessing = []
    for path in scan_paths:
        image, info = _load_inference_pixels(path)
        images.append(image)
        preprocessing.append(info)
    return np.stack(images, axis=0), preprocessing


def _resolve_segmentation_source(sample: HeidelbergSample, segmentation_path=None, weights_path=None):
    local_mask_errors = []
    for local_segmentation_path in _get_local_segmentation_candidates(sample, segmentation_path):
        if not local_segmentation_path.exists():
            local_mask_errors.append(f'No local segmentation found at {local_segmentation_path}.')
            continue
        try:
            segmentation = _load_local_segmentation(
                local_segmentation_path,
                rows=sample.image_shape[0],
                cols=sample.image_shape[1],
                expected_scan_count=len(sample.scan_paths),
            )
            return segmentation, 'local_segmentation'
        except SegmentationSourceError as exc:
            local_mask_errors.append(str(exc))

    try:
        segmentation = _run_inference(
            sample=sample,
            weights_path=weights_path,
        )
    except SegmentationSourceError as exc:
        local_message = ' '.join(local_mask_errors) if local_mask_errors else 'No valid local segmentation source found.'
        raise SegmentationSourceError(f'{local_message} Inference unavailable: {exc}') from exc

    _validate_segmentation_shape(segmentation, sample.image_shape[0], sample.image_shape[1], len(sample.scan_paths))
    return segmentation, 'nnunet_inference'


def _load_local_segmentation(path: Path, rows: int, cols: int, expected_scan_count: int) -> np.ndarray:
    if path.is_dir():
        segmentation = _load_segmentation_from_npy_dir(
            path,
            rows=rows,
            cols=cols,
            expected_scan_count=expected_scan_count,
        )
        return segmentation
    if _is_lfs_pointer(path):
        raise SegmentationSourceError(
            f'Local segmentation exists at {path} but is a Git LFS pointer, not a real segmentation.binary.gz payload.'
        )
    try:
        segmentation = load_gzip_binary(str(path), rows, cols)
    except (gzip.BadGzipFile, OSError, ValueError) as exc:
        raise SegmentationSourceError(f'Failed to read local segmentation at {path}: {exc}') from exc
    _validate_segmentation_shape(segmentation, rows, cols, expected_scan_count)
    return segmentation


def _get_local_segmentation_candidates(sample: HeidelbergSample, segmentation_path=None) -> list:
    if segmentation_path is not None:
        return [Path(segmentation_path).expanduser().resolve()]

    candidates = [sample.sample_dir / 'segmentation.binary.gz']
    seg_root = os.environ.get('OCT_ONH_SEG_ROOT')
    if seg_root:
        seg_root_path = Path(seg_root)
        candidates.extend([
            seg_root_path / 'validation_refs' / 'bundled_samples' / 'selected_labels',
            seg_root_path / DEFAULT_SAMPLE_ID / 'selected_labels',
        ])
    return candidates


def _load_segmentation_from_npy_dir(path: Path, rows: int, cols: int, expected_scan_count: int) -> np.ndarray:
    npy_paths = sorted(path.glob('OCT-0_*.npy'), key=_scan_index_from_path)
    if not npy_paths:
        raise SegmentationSourceError(f'No OCT-0_*.npy segmentation files found in {path}.')
    try:
        segmentation = np.stack([np.load(npy_path) for npy_path in npy_paths], axis=0)
    except OSError as exc:
        raise SegmentationSourceError(f'Failed to load shared segmentation array(s) from {path}: {exc}') from exc
    _validate_segmentation_shape(segmentation, rows, cols, expected_scan_count)
    return segmentation


def _scan_index_from_path(path: Path) -> int:
    return int(path.stem.split('_')[-1])


def _validate_segmentation_shape(segmentation: np.ndarray, rows: int, cols: int, expected_scan_count: int) -> None:
    if segmentation.ndim != 3:
        raise SegmentationSourceError(f'Expected a 3D segmentation array, got shape {segmentation.shape}.')
    expected_shape = (expected_scan_count, rows, cols)
    if tuple(segmentation.shape) != expected_shape:
        raise SegmentationSourceError(
            f'Segmentation shape mismatch: expected {expected_shape}, got {tuple(segmentation.shape)}.'
        )


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with path.open('rb') as handle:
            prefix = handle.read(len(LFS_POINTER_PREFIX))
    except OSError:
        return False
    return prefix == LFS_POINTER_PREFIX


def _run_inference(sample: HeidelbergSample, weights_path=None) -> np.ndarray:
    if importlib.util.find_spec('torch') is None:
        raise SegmentationSourceError('Missing torch; cannot run nnUNet inference.')
    if importlib.util.find_spec('nnunetv2') is None:
        raise SegmentationSourceError('Missing nnunetv2; cannot run nnUNet inference.')

    resolved_weights_path = _resolve_weights_path(weights_path)
    image_stack, _ = _prepare_inference_image_stack(sample.scan_paths)
    return _run_inference_on_image_stack(image_stack, resolved_weights_path)


def _run_inference_on_image_stack(image_stack: np.ndarray, weights_path: Path) -> np.ndarray:
    from oct_onh.model import ONHSegmentationModel

    model = ONHSegmentationModel(path=str(weights_path), device='cpu')
    segmentation = model.predict(image_stack)
    return segmentation


def _resolve_weights_path(weights_path=None) -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    candidate = Path(weights_path) if weights_path else repo_root / 'model' / 'nnUNet_plans'
    candidate = candidate.expanduser().resolve()
    if not candidate.exists():
        raise SegmentationSourceError(f'Missing local nnUNet weights folder: {candidate}')

    checkpoint = candidate / 'fold_0' / 'checkpoint_final.pth'
    if checkpoint.exists():
        return candidate

    if any(path.name == 'checkpoint_final.pth' for path in candidate.rglob('checkpoint_final.pth')):
        return candidate

    raise SegmentationSourceError(
        f'No checkpoint_final.pth found under local nnUNet weights folder: {candidate}'
    )


def _extract_scan_coordinates(scan_id: str, location: dict, mask_2d: np.ndarray, image_shape: tuple, validate=False) -> ScanExtractionResult:
    rnfl_mask = compute_rnfl_mask_2d(mask_2d)
    rnfl_top, rnfl_bottom = _extract_boundary_curves(rnfl_mask)
    ilm = [point.copy() for point in rnfl_top]

    bmo_endpoints = None
    qc_candidate = None
    if _is_radial_scan(location):
        radial_scan = _build_scan_object(location, mask_2d, image_shape)
        bmo_result = radial_scan.detect_bm_opening()
        if radial_scan.bmo_startpoint and radial_scan.bmo_endpoint:
            bmo_endpoints = {
                'left': [int(radial_scan.bmo_startpoint[0]), int(radial_scan.bmo_startpoint[1])],
                'right': [int(radial_scan.bmo_endpoint[0]), int(radial_scan.bmo_endpoint[1])],
            }
            qc_candidate = {
                'scan_id': scan_id,
                'width_mm': float(bmo_result.get('BMO width 2D (mm)', 0.0)),
                'location': location,
                'ilm': ilm,
                'rnfl_top': rnfl_top,
                'rnfl_bottom': rnfl_bottom,
                'bmo_endpoints': bmo_endpoints,
                'selection_reason': 'Largest radial BMO width among scans with valid left/right BMO endpoints.',
            }

        if validate:
            _validate_radial_bmo_passthrough(
                location=location,
                mask_2d=mask_2d,
                image_shape=image_shape,
                exported_endpoints=bmo_endpoints,
            )
    elif validate and bmo_endpoints is not None:
        raise CoordinateExportError('Circular scans must not export BMO endpoints.')

    if validate:
        _validate_boundaries(rnfl_mask=rnfl_mask, ilm=ilm, rnfl_top=rnfl_top, rnfl_bottom=rnfl_bottom)

    return ScanExtractionResult(
        scan_payload={
            'scan_id': scan_id,
            'scan_type': 'radial' if _is_radial_scan(location) else 'circular',
            'image_shape': [int(image_shape[0]), int(image_shape[1])],
            'ilm': ilm,
            'rnfl_top': rnfl_top,
            'rnfl_bottom': rnfl_bottom,
            'bmo_endpoints': bmo_endpoints,
        },
        qc_candidate=qc_candidate,
    )


def _extract_boundary_curves(rnfl_mask: np.ndarray) -> tuple:
    if not np.any(rnfl_mask):
        return [], []

    valid_columns = np.any(rnfl_mask, axis=0)
    x_indices = np.flatnonzero(valid_columns)
    top_indices = np.argmax(rnfl_mask, axis=0)[valid_columns]
    bottom_indices = (rnfl_mask.shape[0] - 1 - np.argmax(rnfl_mask[::-1], axis=0))[valid_columns]
    rnfl_top = [[int(x), int(y)] for x, y in zip(x_indices, top_indices)]
    rnfl_bottom = [[int(x), int(y)] for x, y in zip(x_indices, bottom_indices)]
    return rnfl_top, rnfl_bottom


def _validate_boundaries(rnfl_mask: np.ndarray, ilm: list, rnfl_top: list, rnfl_bottom: list) -> None:
    expected_top, expected_bottom = _extract_boundary_curves(rnfl_mask)
    if ilm != rnfl_top:
        raise CoordinateExportError('ILM export must exactly alias rnfl_top.')
    if rnfl_top != expected_top or rnfl_bottom != expected_bottom:
        raise CoordinateExportError('Exported RNFL boundaries do not match the RNFL mask used for extraction.')


def _validate_radial_bmo_passthrough(location: dict, mask_2d: np.ndarray, image_shape: tuple, exported_endpoints) -> None:
    reference_scan = _build_scan_object(location, mask_2d, image_shape)
    reference_scan.detect_bm_opening()
    if reference_scan.bmo_startpoint and reference_scan.bmo_endpoint:
        expected = {
            'left': [int(reference_scan.bmo_startpoint[0]), int(reference_scan.bmo_startpoint[1])],
            'right': [int(reference_scan.bmo_endpoint[0]), int(reference_scan.bmo_endpoint[1])],
        }
    else:
        expected = None
    if expected != exported_endpoints:
        raise CoordinateExportError('Exported BMO endpoints do not match detect_bm_opening() output.')


def _is_radial_scan(location: dict) -> bool:
    return 'start' in location and 'end' in location


def _build_scan_object(location: dict, mask_2d: np.ndarray, image_shape: tuple, image=None):
    if image is None:
        image = np.zeros(image_shape, dtype=np.uint8)
    bscan = OCTBScan(
        imagedata=image,
        res_width_mm=HEIDELBERG_BSCAN_WIDTH_MM,
        res_height_mm=HEIDELBERG_BSCAN_HEIGHT_MM,
        rows_y=image_shape[0],
        columns_x=image_shape[1],
        laterality=HEIDELBERG_LATERALITY,
    )
    if _is_radial_scan(location):
        return OpticDiscRadialBScan(
            bscan=bscan,
            mask=mask_2d,
            startpoint=(location['start']['x'], location['start']['y']),
            endpoint=(location['end']['x'], location['end']['y']),
            res_y_enface=HEIDELBERG_ENFACE_RESOLUTION_MM,
            res_x_enface=HEIDELBERG_ENFACE_RESOLUTION_MM,
        )
    return OpticDiscCircularBScan(
        bscan=bscan,
        mask=mask_2d,
        center=(location['centre']['x'], location['centre']['y']),
        radius=location['radius'],
        start_angle=location['start_angle'],
        real_diameter=HEIDELBERG_ENFACE_RESOLUTION_MM * location['radius'] * 2,
    )


def _choose_qc_candidate(current_candidate, new_candidate):
    if new_candidate is None:
        return current_candidate
    if current_candidate is None:
        return new_candidate
    if new_candidate['width_mm'] > current_candidate['width_mm']:
        return new_candidate
    return current_candidate


def _render_qc_image(qc_candidate: dict, qc_path: Path) -> None:
    image = _load_scan_pixels(Path(qc_candidate['scan_image_path']))
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(image, cmap='gray', aspect='auto')
    _plot_curve(ax, qc_candidate['ilm'], color='cyan', linewidth=1.0)
    _plot_curve(ax, qc_candidate['rnfl_top'], color='yellow', linewidth=1.0)
    _plot_curve(ax, qc_candidate['rnfl_bottom'], color='lime', linewidth=1.0)

    left = qc_candidate['bmo_endpoints']['left']
    right = qc_candidate['bmo_endpoints']['right']
    ax.scatter([left[0], right[0]], [left[1], right[1]], c=['red', 'magenta'], s=20)
    ax.axis('off')
    ax.set_title(qc_candidate['scan_id'])
    fig.savefig(qc_path, bbox_inches='tight', pad_inches=0.1, dpi=150)
    plt.close(fig)


def _plot_curve(ax, curve: list, color: str, linewidth: float) -> None:
    if not curve:
        return
    points = np.array(curve)
    ax.plot(points[:, 0], points[:, 1], color=color, linewidth=linewidth)


def _measure_baseline_runtime(sample: HeidelbergSample, segmentation: np.ndarray) -> float:
    group = _build_baseline_group(sample, segmentation)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        group.get_all_features()
    return time.perf_counter() - start


def _build_baseline_group(sample: HeidelbergSample, segmentation: np.ndarray) -> OpticDiscOCTEnfaceGroup:
    bscans = [
        _build_scan_object(location, mask_2d, sample.image_shape)
        for location, mask_2d in zip(sample.locations, segmentation)
    ]
    enface_image = np.zeros((1, 1), dtype=np.uint8)
    return OpticDiscOCTEnfaceGroup(
        enface_image=enface_image,
        bscans=bscans,
        laterality=HEIDELBERG_LATERALITY,
        enface_resolution=HEIDELBERG_ENFACE_RESOLUTION_MM,
    )


def _default_json_output_path(sample_id: str) -> Path:
    return _default_output_root() / 'coordinates' / f'{sample_id}.coordinates.json'


def _default_qc_output_path(sample_id: str) -> Path:
    return _default_output_root() / 'qc' / f'{sample_id}.coordinates_qc.png'


def _default_output_root() -> Path:
    output_root = os.environ.get('OUTPUT_ROOT')
    if output_root:
        return Path(output_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / 'outputs'


def _serialize_qc_selection(qc_candidate: dict | None):
    if qc_candidate is None:
        return None
    return {
        'scan_id': qc_candidate['scan_id'],
        'width_mm': qc_candidate['width_mm'],
        'selection_reason': qc_candidate['selection_reason'],
        'scan_image_path': qc_candidate['scan_image_path'],
    }


def _default_xu_lingxi_output_root() -> Path:
    return _default_output_root() / 'xu_lingxi_radial_case'


def _resolve_workflow_output_root(output_root=None) -> Path:
    if output_root is None:
        return _default_xu_lingxi_output_root()
    return Path(output_root).expanduser().resolve()


def _resolve_workflow_input_root(input_root=None) -> Path:
    root = Path(input_root) if input_root else XU_LINGXI_INPUT_ROOT
    root = root.expanduser().resolve()
    if not root.exists():
        raise CoordinateExportError(f'Workflow input root does not exist: {root}')
    return root


def _resolve_workflow_weights_path(nnunet_results_root=None) -> Path:
    results_root = Path(nnunet_results_root) if nnunet_results_root else XU_LINGXI_NNUNET_RESULTS_ROOT
    results_root = results_root.expanduser().resolve()
    candidate = results_root / XU_LINGXI_NNUNET_MODEL_SUBPATH
    return _resolve_weights_path(candidate)


def _require_importable_module(module_name: str) -> None:
    try:
        importlib.import_module(module_name)
    except Exception as exc:  # pragma: no cover - exercised through caller behavior
        raise SegmentationSourceError(f'Missing {module_name}; cannot run nnUNet inference.') from exc


def verify_workflow_dependencies() -> dict:
    _require_importable_module('torch')
    _require_importable_module('nnunetv2')
    return {'torch': True, 'nnunetv2': True}


def _collect_stems(path: Path, pattern: str) -> dict:
    return {item.stem: item for item in sorted(path.glob(pattern))}


def _format_stem_set(values: set) -> list:
    return sorted(str(value) for value in values)


def _raise_stem_set_mismatch(reference_name: str, reference_stems: set, candidate_name: str, candidate_stems: set) -> None:
    only_reference = _format_stem_set(reference_stems - candidate_stems)
    only_candidate = _format_stem_set(candidate_stems - reference_stems)
    raise CoordinateExportError(
        f'Stem mismatch between {reference_name} and {candidate_name}: '
        f'only_in_{reference_name}={only_reference}; only_in_{candidate_name}={only_candidate}'
    )


def _load_xu_lingxi_case(input_root=None) -> XuLingxiCase:
    resolved_root = _resolve_workflow_input_root(input_root)
    originals_dir = resolved_root / 'originals'
    weicai_dir = resolved_root / 'weicai'
    metadata_dir = resolved_root / 'metadata'
    for required_dir in (originals_dir, weicai_dir, metadata_dir):
        if not required_dir.exists():
            raise CoordinateExportError(f'Missing required workflow directory: {required_dir}')

    original_paths = _collect_stems(originals_dir, '*.png')
    weicai_paths = _collect_stems(weicai_dir, '*.png')
    metadata_paths = _collect_stems(metadata_dir, '*.json')
    original_stems = set(original_paths)
    weicai_stems = set(weicai_paths)
    metadata_stems = set(metadata_paths)
    if original_stems != weicai_stems:
        _raise_stem_set_mismatch('originals', original_stems, 'weicai', weicai_stems)
    if original_stems != metadata_stems:
        _raise_stem_set_mismatch('originals', original_stems, 'metadata', metadata_stems)
    if len(original_stems) != XU_LINGXI_EXPECTED_SLICE_COUNT:
        raise CoordinateExportError(
            f'Expected exactly {XU_LINGXI_EXPECTED_SLICE_COUNT} matched slices, found {len(original_stems)}.'
        )

    ordered_stems = sorted(original_stems)
    slices = []
    image_shape = None
    for stem in ordered_stems:
        metadata_path = metadata_paths[stem]
        with metadata_path.open('r', encoding='utf-8') as handle:
            metadata = json.load(handle)
        slice_image_shape = _read_png_shape(original_paths[stem])
        if image_shape is None:
            image_shape = slice_image_shape
        elif slice_image_shape != image_shape:
            raise CoordinateExportError(
                f'Inconsistent original image shapes detected: {image_shape} vs {slice_image_shape} for {original_paths[stem]}'
            )
        slices.append(
            XuLingxiSlice(
                stem=stem,
                original_path=original_paths[stem],
                weicai_path=weicai_paths[stem],
                metadata_path=metadata_path,
                metadata=metadata,
                image_shape=slice_image_shape,
            )
        )
    return XuLingxiCase(
        case_id=XU_LINGXI_CASE_ID,
        input_root=resolved_root,
        originals_dir=originals_dir,
        weicai_dir=weicai_dir,
        metadata_dir=metadata_dir,
        slices=slices,
        image_shape=image_shape,
    )


def _dummy_radial_location(image_shape: tuple) -> dict:
    center_y = int(image_shape[0] // 2)
    return {
        'start': {'x': 0, 'y': center_y},
        'end': {'x': int(image_shape[1] - 1), 'y': center_y},
    }


def _metadata_bmo_candidates(metadata: dict) -> dict | None:
    for section in metadata.get('rule_derived_auxiliary_elements', []):
        if section.get('name') != 'BMO_endpoints_or_candidates':
            continue
        points = section.get('points') or []
        if len(points) != 2:
            continue
        ordered_points = sorted(points, key=lambda point: point['x'])
        return {
            'left': [int(round(ordered_points[0]['x'])), int(round(ordered_points[0]['y']))],
            'right': [int(round(ordered_points[1]['x'])), int(round(ordered_points[1]['y']))],
        }
    return None


def _moving_median(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) == 0:
        return values
    radius = max(0, window // 2)
    padded = np.pad(values, (radius, radius), mode='edge')
    medians = []
    for index in range(len(values)):
        medians.append(float(np.median(padded[index:index + window])))
    return np.asarray(medians, dtype=float)


def _moving_mean(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) == 0:
        return values
    radius = max(0, window // 2)
    padded = np.pad(values, (radius, radius), mode='edge')
    means = []
    for index in range(len(values)):
        means.append(float(np.mean(padded[index:index + window])))
    return np.asarray(means, dtype=float)


def _odd_clamped_size(value: int, minimum: int, maximum: int, upper_bound: int) -> int:
    size = int(np.clip(value, minimum, maximum))
    if size % 2 == 0:
        size += 1
    if upper_bound <= 0:
        return 0
    if size > upper_bound:
        size = upper_bound if upper_bound % 2 == 1 else max(1, upper_bound - 1)
    return max(1, size)


def _stable_run_diagnostics(y_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(y_values) == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    slopes = np.zeros(len(y_values), dtype=float)
    jumps = np.zeros(len(y_values), dtype=float)
    if len(y_values) > 1:
        deltas = np.abs(np.diff(y_values))
        slopes[1:] = deltas
        slopes[:-1] = np.maximum(slopes[:-1], deltas)
        jumps[1:] = deltas
    return slopes, jumps


def _stable_run_ok(y_values: np.ndarray, slopes: np.ndarray, jumps: np.ndarray, reference_y: float, tol_y: int, max_slope: float, max_jump: float) -> bool:
    return (
        np.all(y_values >= reference_y - tol_y)
        and np.all(slopes <= max_slope)
        and np.all(jumps <= max_jump)
    )


def _find_stable_entry_candidate(y_values: np.ndarray, slopes: np.ndarray, jumps: np.ndarray, reference_y: float, tol_y: int, max_slope: float, max_jump: float, stable_run: int, side: str, platform_bounds: tuple) -> int | None:
    if len(y_values) < stable_run:
        return None
    platform_start, platform_end = platform_bounds
    if side == 'left':
        for start in range(0, max(0, platform_end + 1)):
            end = start + stable_run
            if end > len(y_values):
                break
            if _stable_run_ok(y_values[start:end], slopes[start:end], jumps[start:end], reference_y, tol_y, max_slope, max_jump):
                return start
    else:
        min_start = max(0, platform_start)
        for start in range(len(y_values) - stable_run, min_start - 1, -1):
            end = start + stable_run
            if _stable_run_ok(y_values[start:end], slopes[start:end], jumps[start:end], reference_y, tol_y, max_slope, max_jump):
                return end - 1
    return None


def _refine_endpoint_candidate(candidate_index: int | None, y_values: np.ndarray, slopes: np.ndarray, usable_x: np.ndarray, reference_y: float, safety_margin_x: int, side: str, refine_window: int) -> int | None:
    if candidate_index is None or len(y_values) == 0:
        return candidate_index
    if side == 'left':
        indices = range(candidate_index, min(len(y_values), candidate_index + refine_window + 1))
        boundary_x = usable_x[0]
    else:
        indices = range(max(0, candidate_index - refine_window), candidate_index + 1)
        boundary_x = usable_x[-1]

    best_index = candidate_index
    best_score = None
    for index in indices:
        low_penalty = max(0.0, reference_y - y_values[index])
        flat_penalty = slopes[index]
        boundary_distance = abs(int(usable_x[index]) - int(boundary_x))
        boundary_penalty = 2.0 if boundary_distance < max(3, safety_margin_x // 2) else 0.0
        score = low_penalty + flat_penalty + boundary_penalty
        if best_score is None or score < best_score - 1e-6:
            best_score = score
            best_index = index
    return best_index


def _slice_mean(y_values: np.ndarray, start: int, end: int) -> float | None:
    if start > end or start < 0 or end >= len(y_values):
        return None
    segment = y_values[start:end + 1]
    if len(segment) == 0:
        return None
    return float(np.mean(segment))


def _detect_research_endpoints(rnfl_bottom: list, bmo_endpoints: dict | None) -> dict:
    fallback_reason = []
    if not rnfl_bottom:
        raise CoordinateExportError('Cannot detect research endpoints without RNFL lower-boundary points.')

    x_values = np.asarray([point[0] for point in rnfl_bottom], dtype=int)
    y_values = np.asarray([point[1] for point in rnfl_bottom], dtype=float)

    if bmo_endpoints is None:
        fallback_reason.append('missing_bmo_endpoints')
        left_bmo_x = int(x_values[0])
        right_bmo_x = int(x_values[-1])
    else:
        left_bmo_x = int(bmo_endpoints['left'][0])
        right_bmo_x = int(bmo_endpoints['right'][0])
    if left_bmo_x > right_bmo_x:
        left_bmo_x, right_bmo_x = right_bmo_x, left_bmo_x

    bmo_width = max(1, right_bmo_x - left_bmo_x)
    safety_margin = int(np.clip(round(0.06 * bmo_width), 8, 24))
    usable_mask = (x_values >= left_bmo_x + safety_margin) & (x_values <= right_bmo_x - safety_margin)
    if np.count_nonzero(usable_mask) < 10:
        fallback_reason.append('usable_span_too_small_after_margin')
        usable_mask = (x_values >= left_bmo_x) & (x_values <= right_bmo_x)
    usable_x = x_values[usable_mask]
    usable_y = y_values[usable_mask]
    if len(usable_x) < 5:
        return {
            'left_endpoint_auto': rnfl_bottom[0],
            'right_endpoint_auto': rnfl_bottom[-1],
            'confidence_flag': 'low',
            'confidence_score': 0.0,
            'confidence_reason': 'insufficient_usable_rnfl_bottom_points',
            'diagnostics': {
                'bmo_left_x': left_bmo_x,
                'bmo_right_x': right_bmo_x,
                'safety_margin_px': safety_margin,
                'reasons': fallback_reason + ['insufficient_usable_rnfl_bottom_points'],
            },
        }

    smooth_y = _moving_mean(_moving_median(usable_y, 7), 9)
    usable_width = max(1, int(usable_x[-1] - usable_x[0]))
    central_start_x = usable_x[0] + 0.25 * usable_width
    central_end_x = usable_x[-1] - 0.25 * usable_width
    central_indices = np.flatnonzero((usable_x >= central_start_x) & (usable_x <= central_end_x))
    reasons = list(fallback_reason)
    if len(central_indices) < 5:
        reasons.append('central_platform_region_too_small')
        central_indices = np.arange(len(usable_x))

    central_y = smooth_y[central_indices]
    platform_window = _odd_clamped_size(round(0.14 * usable_width), 21, 61, len(central_y))
    if platform_window <= 0:
        platform_window = max(1, min(len(central_y), 5))
    best_platform = None
    for start in range(0, max(1, len(central_y) - platform_window + 1)):
        window_y = central_y[start:start + platform_window]
        median_y = float(np.median(window_y))
        q75, q25 = np.percentile(window_y, [75, 25])
        iqr_y = float(q75 - q25)
        slope = float(np.median(np.abs(np.diff(window_y)))) if len(window_y) > 1 else 0.0
        score = median_y - 0.5 * iqr_y - 0.5 * slope
        if best_platform is None or score > best_platform['score']:
            best_platform = {
                'score': score,
                'reference_y': median_y,
                'iqr_y': iqr_y,
                'slope': slope,
                'start': int(central_indices[start]),
                'end': int(central_indices[start + platform_window - 1]),
            }
    if best_platform is None:
        reasons.append('no_central_low_flat_platform')
        best_platform = {
            'reference_y': float(np.median(smooth_y)),
            'iqr_y': float(np.percentile(smooth_y, 75) - np.percentile(smooth_y, 25)),
            'slope': float(np.median(np.abs(np.diff(smooth_y)))) if len(smooth_y) > 1 else 0.0,
            'start': int(len(smooth_y) // 3),
            'end': int((2 * len(smooth_y)) // 3),
        }

    reference_y = best_platform['reference_y']
    tol_y = max(3, int(np.ceil(best_platform['iqr_y'] + best_platform['slope'] + 1.0)))
    max_slope = max(1.0, best_platform['slope'] + 0.5)
    max_jump = max(2.0, float(np.ceil(best_platform['iqr_y'] + 1.0)))
    stable_run = min(max(5, int(round(0.03 * usable_width))), len(usable_x))
    slopes, jumps = _stable_run_diagnostics(smooth_y)
    platform_bounds = (best_platform['start'], best_platform['end'])
    left_candidate = _find_stable_entry_candidate(smooth_y, slopes, jumps, reference_y, tol_y, max_slope, max_jump, stable_run, 'left', platform_bounds)
    right_candidate = _find_stable_entry_candidate(smooth_y, slopes, jumps, reference_y, tol_y, max_slope, max_jump, stable_run, 'right', platform_bounds)
    if left_candidate is None:
        reasons.append('left_endpoint_not_stably_detected')
        left_candidate = 0
    if right_candidate is None:
        reasons.append('right_endpoint_not_stably_detected')
        right_candidate = len(usable_x) - 1

    refine_window = int(np.clip(round(0.05 * usable_width), 8, 20))
    left_candidate = _refine_endpoint_candidate(left_candidate, smooth_y, slopes, usable_x, reference_y, safety_margin, 'left', refine_window)
    right_candidate = _refine_endpoint_candidate(right_candidate, smooth_y, slopes, usable_x, reference_y, safety_margin, 'right', refine_window)
    if left_candidate is None:
        left_candidate = 0
    if right_candidate is None:
        right_candidate = len(usable_x) - 1
    if left_candidate > right_candidate:
        left_candidate, right_candidate = 0, len(usable_x) - 1
        reasons.append('endpoint_order_invalid_after_refinement')

    inside_mean = _slice_mean(smooth_y, left_candidate, right_candidate)
    left_outer_mean = _slice_mean(smooth_y, 0, max(0, left_candidate - 1))
    right_outer_mean = _slice_mean(smooth_y, min(len(smooth_y) - 1, right_candidate + 1), len(smooth_y) - 1)
    if not (left_candidate <= best_platform['start'] and right_candidate >= best_platform['end']):
        reasons.append('platform_not_fully_covered')
    if inside_mean is None or left_outer_mean is None or right_outer_mean is None:
        reasons.append('pair_review_missing_context')
    elif inside_mean < left_outer_mean or inside_mean < right_outer_mean:
        reasons.append('central_region_not_lower_flatter_than_outer_walls')
    boundary_threshold = max(3, safety_margin // 2)
    if abs(int(usable_x[left_candidate]) - int(usable_x[0])) < boundary_threshold:
        reasons.append('left_endpoint_too_close_to_bmo_safety_margin')
    if abs(int(usable_x[-1]) - int(usable_x[right_candidate])) < boundary_threshold:
        reasons.append('right_endpoint_too_close_to_bmo_safety_margin')
    platform_center = 0.5 * (usable_x[best_platform['start']] + usable_x[best_platform['end']])
    left_distance = max(1.0, platform_center - usable_x[left_candidate])
    right_distance = max(1.0, usable_x[right_candidate] - platform_center)
    if max(left_distance / right_distance, right_distance / left_distance) > 2.5:
        reasons.append('endpoint_pair_grossly_imbalanced')
    span_y = smooth_y[left_candidate:right_candidate + 1]
    span_slopes = slopes[left_candidate:right_candidate + 1]
    side_wall_mask = (span_y < reference_y - tol_y - 2) & (span_slopes > max_slope)
    if np.any(side_wall_mask):
        longest = 0
        current = 0
        for value in side_wall_mask:
            if value:
                current += 1
                longest = max(longest, current)
            else:
                current = 0
        if longest >= stable_run:
            reasons.append('side_wall_residue_remains_between_endpoints')
    if len(usable_x) < int(0.5 * usable_width):
        reasons.append('rnfl_bottom_too_sparse_for_stable_detection')

    return {
        'left_endpoint_auto': [int(usable_x[left_candidate]), int(round(usable_y[left_candidate]))],
        'right_endpoint_auto': [int(usable_x[right_candidate]), int(round(usable_y[right_candidate]))],
        'confidence_flag': 'high' if not reasons else 'low',
        'confidence_score': float(np.clip(1.0 - 0.15 * len(reasons), 0.0, 1.0)),
        'confidence_reason': 'auto_detection_ok' if not reasons else '; '.join(reasons),
        'diagnostics': {
            'bmo_left_x': int(left_bmo_x),
            'bmo_right_x': int(right_bmo_x),
            'safety_margin_px': int(safety_margin),
            'platform_reference_y': float(reference_y),
            'platform_start_x': int(usable_x[best_platform['start']]),
            'platform_end_x': int(usable_x[best_platform['end']]),
            'platform_iqr_y': float(best_platform['iqr_y']),
            'platform_slope': float(best_platform['slope']),
            'stable_run': int(stable_run),
            'reasons': reasons,
        },
    }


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


def _write_json(path: Path, payload, compact=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        if compact:
            json.dump(payload, handle, separators=(',', ':'))
        else:
            json.dump(payload, handle, indent=2)


def _write_labelme_review_json(path: Path, image_path: Path, image_shape: tuple, left_point: list, right_point: list) -> None:
    payload = {
        'version': '5.5.0',
        'flags': {},
        'shapes': _build_labelme_shapes(left_point, right_point),
        'imagePath': str(image_path),
        'imageHeight': int(image_shape[0]),
        'imageWidth': int(image_shape[1]),
    }
    _write_json(path, payload, compact=False)


def _read_review_points(review_json_path: Path) -> dict:
    with review_json_path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    points_by_label = {}
    for shape in payload.get('shapes', []):
        label = shape.get('label')
        points = shape.get('points') or []
        if label not in ('left_endpoint', 'right_endpoint') or len(points) != 1:
            continue
        x, y = points[0]
        points_by_label[label] = [int(round(x)), int(round(y))]
    missing = sorted(set(('left_endpoint', 'right_endpoint')) - set(points_by_label))
    if missing:
        raise CoordinateExportError(f'Review JSON missing endpoint labels {missing}: {review_json_path}')
    return points_by_label


def _slice_rnfl_segment(rnfl_bottom: list, left_point: list, right_point: list) -> list:
    left_x = min(int(left_point[0]), int(right_point[0]))
    right_x = max(int(left_point[0]), int(right_point[0]))
    return [point for point in rnfl_bottom if left_x <= int(point[0]) <= right_x]


def _extract_workflow_structural_slice(slice_case: XuLingxiSlice, mask_2d: np.ndarray, scan_index: int) -> dict:
    location = _dummy_radial_location(slice_case.image_shape)
    extraction = _extract_scan_coordinates(
        scan_id=f'OCT-0_{scan_index}',
        location=location,
        mask_2d=mask_2d,
        image_shape=slice_case.image_shape,
        validate=False,
    )
    scan_payload = extraction.scan_payload
    bmo_endpoints = scan_payload['bmo_endpoints']
    bmo_source = 'segmentation'
    if bmo_endpoints is None:
        metadata_bmo = _metadata_bmo_candidates(slice_case.metadata)
        if metadata_bmo is not None:
            bmo_endpoints = metadata_bmo
            bmo_source = 'metadata_fallback'
    endpoint_detection = _detect_research_endpoints(scan_payload['rnfl_bottom'], bmo_endpoints)
    return {
        'stem': slice_case.stem,
        'scan_id': scan_payload['scan_id'],
        'scan_type': scan_payload['scan_type'],
        'image_shape': scan_payload['image_shape'],
        'input_paths': {
            'original': str(slice_case.original_path),
            'weicai': str(slice_case.weicai_path),
            'metadata': str(slice_case.metadata_path),
        },
        'metadata': slice_case.metadata,
        'ilm': scan_payload['ilm'],
        'rnfl_top': scan_payload['rnfl_top'],
        'rnfl_bottom': scan_payload['rnfl_bottom'],
        'bmo_endpoints': bmo_endpoints,
        'bmo_source': bmo_source,
        'left_endpoint_auto': endpoint_detection['left_endpoint_auto'],
        'right_endpoint_auto': endpoint_detection['right_endpoint_auto'],
        'auto_confidence_flag': endpoint_detection['confidence_flag'],
        'auto_confidence_score': endpoint_detection['confidence_score'],
        'auto_confidence_reason': endpoint_detection['confidence_reason'],
        'endpoint_diagnostics': endpoint_detection['diagnostics'],
    }


def export_xu_lingxi_stage1(input_root=None, nnunet_results_root=None, output_root=None) -> dict:
    verify_workflow_dependencies()
    case = _load_xu_lingxi_case(input_root)
    output_root_path = _resolve_workflow_output_root(output_root)
    stage1_structural_dir = output_root_path / 'stage1' / 'structural'
    review_dir = output_root_path / 'review_package' / 'labelme'
    qc_dir = output_root_path / 'qc'
    weights_path = _resolve_workflow_weights_path(nnunet_results_root)
    qc_dir.mkdir(parents=True, exist_ok=True)

    image_stack, preprocessing = _prepare_inference_image_stack([slice_case.original_path for slice_case in case.slices])
    segmentation = _run_inference_on_image_stack(image_stack, weights_path)
    _validate_segmentation_shape(segmentation, case.image_shape[0], case.image_shape[1], len(case.slices))

    slice_results = []
    for index, slice_case in enumerate(case.slices):
        structural_result = _extract_workflow_structural_slice(slice_case, segmentation[index], index)
        structural_result['preprocessing'] = preprocessing[index]
        review_json_path = review_dir / f'{slice_case.stem}.json'
        structural_result['review_json_path'] = str(review_json_path)
        slice_results.append(structural_result)
        _write_labelme_review_json(
            review_json_path,
            slice_case.weicai_path,
            slice_case.image_shape,
            structural_result['left_endpoint_auto'],
            structural_result['right_endpoint_auto'],
        )

    stage1_manifest = {
        'case_id': case.case_id,
        'input_root': str(case.input_root),
        'nnunet_results_root': str(Path(nnunet_results_root).expanduser().resolve()) if nnunet_results_root else str(XU_LINGXI_NNUNET_RESULTS_ROOT),
        'weights_path': str(weights_path),
        'source': 'nnunet_inference',
        'matched_stems': case.stems,
        'slice_count': len(case.slices),
        'segmentation_shape': [int(value) for value in segmentation.shape],
        'slices': slice_results,
    }
    stage1_manifest_path = stage1_structural_dir / 'stage1_results.json'
    segmentation_stack_path = stage1_structural_dir / 'segmentation_stack.npy'
    _write_json(stage1_manifest_path, stage1_manifest, compact=False)
    stage1_structural_dir.mkdir(parents=True, exist_ok=True)
    np.save(segmentation_stack_path, segmentation)

    selection_index = random.Random(f'{case.case_id}:qc').randrange(len(case.slices))
    qc_result = slice_results[selection_index]
    qc_path = qc_dir / f'{qc_result["stem"]}.workflow_qc.png'
    _render_qc_image(
        {
            'scan_id': qc_result['scan_id'],
            'width_mm': float(abs((qc_result['bmo_endpoints'] or {'left': [0, 0], 'right': [0, 0]})['right'][0] - (qc_result['bmo_endpoints'] or {'left': [0, 0], 'right': [0, 0]})['left'][0])),
            'ilm': qc_result['ilm'],
            'rnfl_top': qc_result['rnfl_top'],
            'rnfl_bottom': qc_result['rnfl_bottom'],
            'bmo_endpoints': qc_result['bmo_endpoints'],
            'scan_image_path': qc_result['input_paths']['original'],
            'selection_reason': 'Deterministic pseudo-random QC slice for workflow review.',
        },
        qc_path,
    )
    qc_selection_path = qc_dir / 'qc_selection.json'
    _write_json(qc_selection_path, {'selected_stem': qc_result['stem'], 'qc_image_path': str(qc_path)}, compact=False)

    return {
        'workflow_stage': 'stage1',
        'case_id': case.case_id,
        'output_root': str(output_root_path),
        'stage1_results_path': str(stage1_manifest_path),
        'segmentation_stack_path': str(segmentation_stack_path),
        'review_package_dir': str(review_dir),
        'qc_image_path': str(qc_path),
        'qc_selection_path': str(qc_selection_path),
        'matched_stems': case.stems,
        'weights_path': str(weights_path),
    }


def _load_stage1_results(output_root: Path) -> tuple[dict, Path]:
    manifest_path = output_root / 'stage1' / 'structural' / 'stage1_results.json'
    if not manifest_path.exists():
        raise CoordinateExportError(f'Missing stage-1 results manifest: {manifest_path}')
    with manifest_path.open('r', encoding='utf-8') as handle:
        return json.load(handle), manifest_path


def _review_stems_from_dir(review_dir: Path) -> dict:
    return _collect_stems(review_dir, '*.json')


def export_xu_lingxi_stage2(input_root=None, output_root=None) -> dict:
    case = _load_xu_lingxi_case(input_root)
    output_root_path = _resolve_workflow_output_root(output_root)
    stage1_results, stage1_manifest_path = _load_stage1_results(output_root_path)
    expected_stems = set(stage1_results.get('matched_stems', []))
    case_stems = set(case.stems)
    if case_stems != expected_stems:
        _raise_stem_set_mismatch('stage1', expected_stems, 'inputs', case_stems)

    review_dir = output_root_path / 'review_package' / 'labelme'
    reviewed_paths = _review_stems_from_dir(review_dir)
    reviewed_stems = set(reviewed_paths)
    if reviewed_stems != expected_stems:
        _raise_stem_set_mismatch('expected_reviews', expected_stems, 'reviewed_jsons', reviewed_stems)

    final_slices = []
    export_scans = []
    for slice_result in stage1_results.get('slices', []):
        stem = slice_result['stem']
        review_json_path = reviewed_paths.get(stem)
        if review_json_path is None:
            raise CoordinateExportError(f'Missing reviewed JSON file: {review_dir / f"{stem}.json"}')
        reviewed_points = _read_review_points(review_json_path)
        auto_left = [int(slice_result['left_endpoint_auto'][0]), int(slice_result['left_endpoint_auto'][1])]
        auto_right = [int(slice_result['right_endpoint_auto'][0]), int(slice_result['right_endpoint_auto'][1])]
        final_left = reviewed_points['left_endpoint']
        final_right = reviewed_points['right_endpoint']
        endpoint_source = 'manual' if final_left != auto_left or final_right != auto_right else 'auto'
        rnfl_research_segment = _slice_rnfl_segment(slice_result['rnfl_bottom'], final_left, final_right)
        final_slice = {
            **slice_result,
            'left_endpoint_final': final_left,
            'right_endpoint_final': final_right,
            'endpoint_source': endpoint_source,
            'rnfl_research_segment': rnfl_research_segment,
            'review_json_path': str(review_json_path),
        }
        final_slices.append(final_slice)
        export_scans.append({
            'scan_id': slice_result['scan_id'],
            'scan_type': slice_result['scan_type'],
            'image_shape': slice_result['image_shape'],
            'ilm': slice_result['ilm'],
            'rnfl_top': slice_result['rnfl_top'],
            'rnfl_bottom': slice_result['rnfl_bottom'],
            'bmo_endpoints': slice_result['bmo_endpoints'],
            'rnfl_research_endpoints_auto': {
                'left': auto_left,
                'right': auto_right,
            },
            'rnfl_research_endpoints_final': {
                'left': final_left,
                'right': final_right,
            },
            'rnfl_research_endpoint_source': endpoint_source,
            'rnfl_research_endpoint_confidence': {
                'flag': slice_result['auto_confidence_flag'],
                'score': slice_result['auto_confidence_score'],
                'reason': slice_result['auto_confidence_reason'],
            },
            'rnfl_research_segment': rnfl_research_segment,
        })

    stage2_results = {
        'case_id': case.case_id,
        'input_root': str(case.input_root),
        'stage1_results_path': str(stage1_manifest_path),
        'matched_stems': stage1_results['matched_stems'],
        'slice_count': len(final_slices),
        'slices': final_slices,
    }
    stage2_results_path = output_root_path / 'final_reviewed' / 'stage2_results.json'
    _write_json(stage2_results_path, stage2_results, compact=False)

    final_export = {
        'sample_id': case.case_id,
        'source': stage1_results.get('source', 'nnunet_inference'),
        'scan_count': len(export_scans),
        'scans': export_scans,
    }
    final_export_path = output_root_path / 'final_export' / 'coordinates' / f'{case.case_id}.coordinates.json'
    _write_json(final_export_path, final_export, compact=True)
    return {
        'workflow_stage': 'stage2',
        'case_id': case.case_id,
        'output_root': str(output_root_path),
        'stage2_results_path': str(stage2_results_path),
        'final_export_path': str(final_export_path),
        'stage1_results_path': str(stage1_manifest_path),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Export Heidelberg RNFL/ILM/BMO coordinates.')
    parser.add_argument('--workflow-stage', choices=('stage1', 'stage2'), default=None)
    parser.add_argument('--input-root', default=str(XU_LINGXI_INPUT_ROOT))
    parser.add_argument('--nnunet-results-root', default=str(XU_LINGXI_NNUNET_RESULTS_ROOT))
    parser.add_argument('--output-root', default=str(_default_xu_lingxi_output_root()))
    parser.add_argument('--verify-runtime-deps', action='store_true')
    parser.add_argument('--sample-dir', default=None)
    parser.add_argument('--segmentation-path', default=None)
    parser.add_argument('--weights-path', default=None)
    parser.add_argument('--qc', action='store_true')
    parser.add_argument('--output-json-path', default=None)
    parser.add_argument('--qc-image-path', default=None)
    parser.add_argument('--no-compare-baseline', action='store_true')
    parser.add_argument('--no-validate', action='store_true')
    args = parser.parse_args(argv)

    try:
        if args.verify_runtime_deps:
            result = verify_workflow_dependencies()
        elif args.workflow_stage == 'stage1':
            result = export_xu_lingxi_stage1(
                input_root=args.input_root,
                nnunet_results_root=args.nnunet_results_root,
                output_root=args.output_root,
            )
        elif args.workflow_stage == 'stage2':
            result = export_xu_lingxi_stage2(
                input_root=args.input_root,
                output_root=args.output_root,
            )
        else:
            result = export_target_coordinates(
                sample_dir=args.sample_dir,
                segmentation_path=args.segmentation_path,
                weights_path=args.weights_path,
                qc=args.qc,
                output_json_path=args.output_json_path,
                qc_image_path=args.qc_image_path,
                compare_baseline=not args.no_compare_baseline,
                validate=not args.no_validate,
            )
    except CoordinateExportError as exc:
        print(f'ERROR: {exc}')
        return 1
    except SegmentationSourceError as exc:
        print(f'ERROR: {exc}')
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
