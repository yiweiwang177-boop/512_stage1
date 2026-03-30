import argparse
import gzip
import importlib
import importlib.util
import json
import os
import random
import re
import shutil
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from oct_onh.excel_manifest import ManifestCase
from oct_onh.loading_utils import load_dicom, load_gzip_binary
from oct_onh.octbscan import OCTBScan
from oct_onh.opticdisc import (
    OpticDiscCircularBScan,
    OpticDiscOCTEnfaceGroup,
    OpticDiscRadialBScan,
    compute_rnfl_mask_2d,
)
from oct_onh.volume_case_resolver import VolumeCaseResolutionError, resolve_volume_case


HEIDELBERG_LATERALITY = 'R'
HEIDELBERG_BSCAN_WIDTH_MM = 0.0057
HEIDELBERG_BSCAN_HEIGHT_MM = 0.0038
HEIDELBERG_ENFACE_RESOLUTION_MM = 0.0057
DEFAULT_SAMPLE_ID = 'heidelberg_example'
LFS_POINTER_PREFIX = b'version https://git-lfs.github.com/spec/v1'
XU_LINGXI_EXPECTED_SLICE_COUNT = 12
REPO_ROOT = Path(__file__).resolve().parent.parent
XU_LINGXI_INPUT_ROOT = Path(os.environ.get('OCT_DATA_ROOT', str(REPO_ROOT / 'data')))
XU_LINGXI_NNUNET_RESULTS_ROOT = Path(os.environ.get('OCT_WEIGHTS_ROOT', str(REPO_ROOT / 'weights')))
XU_LINGXI_NNUNET_MODEL_SUBPATH = Path('model') / 'nnUNet_plans'
TEMPORARY_VOLUME_REVIEW_SELECTION_POLICY = 'temporary_step2a_metadata_only'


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
    filename: str
    original_filename: str | None
    weicai_filename: str | None
    slice_stem: str
    scan_index: int | None
    case_key: str
    original_path: Path | None
    weicai_path: Path | None
    metadata_path: Path | None
    metadata: dict
    metadata_present: bool
    image_shape: tuple
    source_slice_index_1based: int | None = None
    array_slice_index_0based: int | None = None
    processed_order: int | None = None


@dataclass
class XuLingxiCase:
    case_id: str
    case_key: str
    patient_name: str
    patient_id: str
    laterality: str
    diagnosis: str | None
    stage: str | None
    source_excel: str | None
    source_excel_basename: str | None
    source_row_index: int | None
    input_root: Path
    originals_dir: Path | None
    weicai_dir: Path | None
    metadata_dir: Path | None
    slices: list
    image_shape: tuple
    metadata_available: bool
    ordering_mode: str
    ordered_stems: list
    ordered_filenames: list
    identity_hints: dict
    pixel_grid_consistent: bool
    input_kind: str = 'radial_12_jpg'
    resolved_volume_path: Path | None = None
    disc_slice_start: int | None = None
    disc_slice_end: int | None = None
    array_slice_start: int | None = None
    array_slice_end: int | None = None
    source_volume_slice_count: int | None = None

    @property
    def stems(self) -> list:
        return [slice_case.stem for slice_case in self.slices]

    @property
    def filenames(self) -> list:
        return [slice_case.filename for slice_case in self.slices]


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


def _volume_slice_preprocessing(slice_path: Path, image_shape: tuple[int, int], source_slice_index_1based: int) -> dict:
    return {
        'path': str(slice_path),
        'original_mode': 'dicom_single_channel',
        'original_shape': [int(image_shape[0]), int(image_shape[1])],
        'original_channel_count': 1,
        'converted_to_grayscale': False,
        'single_channel_output_shape': [int(image_shape[0]), int(image_shape[1])],
        'source_slice_index_1based': int(source_slice_index_1based),
    }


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


def _collect_filenames(path: Path, pattern: str) -> dict:
    return {item.name: item for item in sorted(path.glob(pattern))}


def _collect_files_by_stem(path: Path, suffixes: tuple[str, ...]) -> dict:
    files_by_stem = {}
    for item in sorted(path.iterdir()):
        if not item.is_file():
            continue
        if item.suffix.lower() not in suffixes:
            continue
        if item.stem in files_by_stem:
            raise CoordinateExportError(f'Duplicate workflow basename "{item.stem}" found in {path}')
        files_by_stem[item.stem] = item
    return files_by_stem


def _format_stem_set(values: set) -> list:
    return sorted(str(value) for value in values)


def _raise_stem_set_mismatch(reference_name: str, reference_stems: set, candidate_name: str, candidate_stems: set) -> None:
    only_reference = _format_stem_set(reference_stems - candidate_stems)
    only_candidate = _format_stem_set(candidate_stems - reference_stems)
    raise CoordinateExportError(
        f'Stem mismatch between {reference_name} and {candidate_name}: '
        f'only_in_{reference_name}={only_reference}; only_in_{candidate_name}={only_candidate}'
    )


def _slice_scan_index_from_filename(path: Path) -> int:
    match = re.search(r'_OCT图_(\d+)$', path.stem)
    if match is None:
        raise CoordinateExportError(
            f'Filename does not match required trailing pattern "_OCT图_<number>": {path.name}'
        )
    return int(match.group(1))


def _slice_case_key_from_filename(path: Path) -> str:
    match = re.search(r'^(.*)_OCT图_(\d+)$', path.stem)
    if match is None:
        raise CoordinateExportError(
            f'Filename does not match required trailing pattern "_OCT图_<number>": {path.name}'
        )
    case_key = match.group(1)
    if not case_key:
        raise CoordinateExportError(f'Unable to derive case_key from filename: {path.name}')
    return case_key


def _ordered_workflow_stems(paths_by_stem: dict) -> list[str]:
    ordering = []
    for stem, path in paths_by_stem.items():
        scan_index = _slice_scan_index_from_filename(path)
        ordering.append((scan_index, stem))
    ordering.sort(key=lambda item: item[0])
    ordered_scan_indices = [scan_index for scan_index, _ in ordering]
    expected_indices = list(range(1, XU_LINGXI_EXPECTED_SLICE_COUNT + 1))
    if ordered_scan_indices != expected_indices:
        raise CoordinateExportError(
            f'Expected scan_index values {expected_indices}, found {ordered_scan_indices}.'
        )
    return [stem for _, stem in ordering]


def _parse_filename_laterality(path: Path) -> str:
    matches = set()
    stem = path.stem
    if '右眼' in stem:
        matches.add('R')
    if '左眼' in stem:
        matches.add('L')
    if re.search(r'(^|[_\-\s])OD(?=$|[_\-\s])', stem, re.IGNORECASE):
        matches.add('R')
    if re.search(r'(^|[_\-\s])OS(?=$|[_\-\s])', stem, re.IGNORECASE):
        matches.add('L')
    if len(matches) != 1:
        raise CoordinateExportError(
            f'Unable to parse a unique eye-side token from filename: {path.name}. '
            f'Expected exactly one of 右眼/左眼/OD/OS.'
        )
    return next(iter(matches))


def _filter_files_by_laterality(paths_by_stem: dict, laterality: str, collection_name: str) -> dict:
    filtered = {}
    for stem, path in paths_by_stem.items():
        parsed = _parse_filename_laterality(path)
        if parsed != laterality:
            continue
        filtered[stem] = path
    if not filtered:
        raise CoordinateExportError(f'No {collection_name} files matched target laterality {laterality}.')
    return filtered


def _resolve_group_directory(group_root: Path, manifest_case: ManifestCase, group_directory_map: dict | None) -> Path:
    if group_directory_map and manifest_case.group_key in group_directory_map:
        candidate = Path(group_directory_map[manifest_case.group_key]).expanduser()
        group_dir = candidate if candidate.is_absolute() else (group_root / candidate)
    else:
        group_dir = group_root / manifest_case.group_key
    group_dir = group_dir.resolve()
    if not group_dir.exists():
        raise CoordinateExportError(
            f'Group directory does not exist for {manifest_case.group_key}: {group_dir}'
        )
    return group_dir


def _resolve_manifest_patient_dir(manifest_case: ManifestCase, group_root: Path, group_directory_map: dict | None) -> Path:
    group_dir = _resolve_group_directory(group_root, manifest_case, group_directory_map)
    patient_dir = (group_dir / manifest_case.patient_name).resolve()
    if not patient_dir.exists() or not patient_dir.is_dir():
        raise CoordinateExportError(
            f'No exact patient directory match for "{manifest_case.patient_name}" in {group_dir}'
        )
    return patient_dir


def _identity_hints_from_case(metadata_values: list[dict], case: ManifestCase | None, laterality: str | None) -> dict:
    hints = _extract_identity_hints(metadata_values)
    if case is not None:
        hints['name'] = case.patient_name
        if case.sex_code is not None:
            hints['sex'] = case.sex_code
        hints['eye_side'] = case.laterality
    elif laterality is not None:
        hints.setdefault('eye_side', laterality)
    return hints


def _extract_identity_hints(metadata_values: list[dict]) -> dict:
    hints = {}
    candidate_keys = {
        'name': ('name', 'patient_name'),
        'sex': ('sex', 'gender', 'patient_sex'),
        'eye_side': ('eye_side', 'eye', 'laterality'),
    }
    for output_key, possible_keys in candidate_keys.items():
        for metadata in metadata_values:
            for candidate_key in possible_keys:
                value = metadata.get(candidate_key)
                if value not in (None, ''):
                    hints[output_key] = value
                    break
            if output_key in hints:
                break
    return hints


def _is_volume_manifest_case(manifest_case: ManifestCase | None) -> bool:
    return (
        manifest_case is not None
        and manifest_case.disc_slice_start is not None
        and manifest_case.disc_slice_end is not None
    )


def _volume_slice_stem(case_id: str, source_slice_index_1based: int) -> str:
    return f'{case_id}__volslice_{int(source_slice_index_1based):04d}'


def _volume_slice_filename(volume_path: Path, source_slice_index_1based: int) -> str:
    return f'{volume_path.stem}__slice_{int(source_slice_index_1based):04d}.dcm'


def _validate_volume_disc_range(total_slices: int, disc_slice_start: int, disc_slice_end: int) -> tuple[int, int]:
    if disc_slice_start < 1 or disc_slice_end < 1:
        raise CoordinateExportError(
            f'512 volume disc slice range must be 1-based and positive, got {disc_slice_start}..{disc_slice_end}.'
        )
    if disc_slice_start > total_slices or disc_slice_end > total_slices:
        raise CoordinateExportError(
            f'512 volume disc slice range {disc_slice_start}..{disc_slice_end} exceeds loaded DICOM slice count {total_slices}.'
        )
    return disc_slice_start - 1, disc_slice_end - 1


def _build_xu_lingxi_volume_case(
    *,
    manifest_case: ManifestCase,
    group_root: Path,
    group_directory_map: dict | None,
) -> tuple[XuLingxiCase, np.ndarray, list]:
    try:
        resolved = resolve_volume_case(
            manifest_case,
            group_root=group_root,
            group_directory_map=group_directory_map,
        )
    except VolumeCaseResolutionError as exc:
        raise CoordinateExportError(str(exc)) from exc

    volume, _slice_thickness, _pixelspacing = load_dicom(str(resolved.dicom_path))
    if volume.ndim != 3:
        raise CoordinateExportError(
            f'Expected a 3D DICOM volume for 512 workflow, got shape {tuple(volume.shape)} from {resolved.dicom_path}.'
        )
    total_slices = int(volume.shape[0])
    array_slice_start, array_slice_end = _validate_volume_disc_range(
        total_slices,
        resolved.disc_slice_start,
        resolved.disc_slice_end,
    )
    processed_stack = np.asarray(volume[array_slice_start:array_slice_end + 1], dtype=volume.dtype)
    image_shape = (int(processed_stack.shape[1]), int(processed_stack.shape[2]))

    slices = []
    preprocessing = []
    ordered_stems = []
    ordered_filenames = []
    metadata_values = []
    if manifest_case.laterality is not None:
        metadata_values.append({'eye_side': manifest_case.laterality})
    for processed_order, array_slice_index_0based in enumerate(range(array_slice_start, array_slice_end + 1)):
        source_slice_index_1based = int(array_slice_index_0based + 1)
        slice_stem = _volume_slice_stem(manifest_case.case_id, source_slice_index_1based)
        filename = _volume_slice_filename(resolved.dicom_path, source_slice_index_1based)
        slices.append(
            XuLingxiSlice(
                stem=slice_stem,
                filename=filename,
                original_filename=None,
                weicai_filename=None,
                slice_stem=slice_stem,
                scan_index=None,
                case_key=manifest_case.case_id,
                original_path=None,
                weicai_path=None,
                metadata_path=None,
                metadata={},
                metadata_present=False,
                image_shape=image_shape,
                source_slice_index_1based=source_slice_index_1based,
                array_slice_index_0based=int(array_slice_index_0based),
                processed_order=int(processed_order),
            )
        )
        preprocessing.append(_volume_slice_preprocessing(resolved.dicom_path, image_shape, source_slice_index_1based))
        ordered_stems.append(slice_stem)
        ordered_filenames.append(filename)

    case = XuLingxiCase(
        case_id=manifest_case.case_id,
        case_key=manifest_case.case_id,
        patient_name=manifest_case.patient_name,
        patient_id=manifest_case.patient_id,
        laterality=manifest_case.laterality,
        diagnosis=manifest_case.diagnosis,
        stage=manifest_case.stage,
        source_excel=manifest_case.source_excel,
        source_excel_basename=manifest_case.source_excel_basename,
        source_row_index=manifest_case.source_row_index,
        input_root=resolved.group_dir,
        originals_dir=None,
        weicai_dir=None,
        metadata_dir=None,
        slices=slices,
        image_shape=image_shape,
        metadata_available=False,
        ordering_mode='dicom_disc_range',
        ordered_stems=ordered_stems,
        ordered_filenames=ordered_filenames,
        identity_hints=_identity_hints_from_case(metadata_values, manifest_case, manifest_case.laterality),
        pixel_grid_consistent=True,
        input_kind='volume_512_dicom',
        resolved_volume_path=resolved.dicom_path,
        disc_slice_start=resolved.disc_slice_start,
        disc_slice_end=resolved.disc_slice_end,
        array_slice_start=array_slice_start,
        array_slice_end=array_slice_end,
        source_volume_slice_count=total_slices,
    )
    return case, processed_stack, preprocessing


def build_volume_stage1_slice_entries(case: XuLingxiCase) -> list[dict]:
    slice_entries = []
    if case.resolved_volume_path is None:
        raise CoordinateExportError('512 volume slice entries require a resolved_volume_path.')
    for slice_case in case.slices:
        preprocessing_item = _volume_slice_preprocessing(
            case.resolved_volume_path,
            slice_case.image_shape,
            slice_case.source_slice_index_1based,
        )
        slice_entries.append({
            'stem': slice_case.slice_stem,
            'slice_stem': slice_case.slice_stem,
            'filename': slice_case.filename,
            'original_filename': slice_case.original_filename,
            'weicai_filename': slice_case.weicai_filename,
            'case_key': slice_case.case_key,
            'scan_index': None,
            'scan_id': None,
            'scan_type': 'volume_bscan',
            'image_shape': [int(slice_case.image_shape[0]), int(slice_case.image_shape[1])],
            'angle_deg': None,
            'metadata_present': slice_case.metadata_present,
            'ordering_source': 'dicom_source_slice_index',
            'source_slice_index_1based': slice_case.source_slice_index_1based,
            'array_slice_index_0based': slice_case.array_slice_index_0based,
            'processed_order': slice_case.processed_order,
            'preprocessing': preprocessing_item,
            'structural_status': 'not_run_step2a',
        })
    return slice_entries


def select_temporary_volume_review_slices(slice_entries: list[dict]) -> list[dict]:
    if not slice_entries:
        return []
    indices_to_reason = {0: 'temporary_range_start', len(slice_entries) - 1: 'temporary_range_end'}
    indices_to_reason[len(slice_entries) // 2] = 'temporary_center'
    if len(slice_entries) >= 5:
        indices_to_reason[len(slice_entries) // 4] = 'temporary_anchor_q1'
        indices_to_reason[(3 * len(slice_entries)) // 4] = 'temporary_anchor_q3'

    selected = []
    for index in sorted(indices_to_reason):
        entry = dict(slice_entries[index])
        entry['selection_reason'] = indices_to_reason[index]
        selected.append(entry)
    return selected


def _build_xu_lingxi_case(
    *,
    case_id: str,
    patient_name: str,
    patient_id: str,
    laterality: str,
    diagnosis: str | None,
    stage: str | None,
    source_excel: str | None,
    source_excel_basename: str | None,
    source_row_index: int | None,
    workflow_input_root: Path,
    originals_dir: Path,
    weicai_dir: Path,
    metadata_dir: Path | None,
    original_paths: dict,
    weicai_paths: dict,
    metadata_paths: dict,
    identity_hints_source_case: ManifestCase | None,
) -> XuLingxiCase:
    original_stems = set(original_paths)
    weicai_stems = set(weicai_paths)
    if original_stems != weicai_stems:
        _raise_stem_set_mismatch('originals', original_stems, 'weicai', weicai_stems)
    if len(original_stems) != XU_LINGXI_EXPECTED_SLICE_COUNT:
        raise CoordinateExportError(
            f'Expected exactly {XU_LINGXI_EXPECTED_SLICE_COUNT} matched slices, found {len(original_stems)}.'
        )

    ordered_stems = _ordered_workflow_stems(original_paths)
    slices = []
    image_shape = None
    case_keys = set()
    metadata_values = []
    ordered_filenames = []
    for stem in ordered_stems:
        original_path = original_paths[stem]
        weicai_path = weicai_paths[stem]
        scan_index = _slice_scan_index_from_filename(original_path)
        case_key = _slice_case_key_from_filename(original_path)
        case_keys.add(case_key)
        ordered_filenames.append(original_path.name)

        metadata_path = metadata_paths.get(stem)
        metadata = {}
        metadata_present = metadata_path is not None and metadata_path.exists()
        if metadata_present:
            with metadata_path.open('r', encoding='utf-8') as handle:
                metadata = json.load(handle)
            metadata_values.append(metadata)

        original_shape = _read_png_shape(original_path)
        weicai_shape = _read_png_shape(weicai_path)
        if original_shape != weicai_shape:
            raise CoordinateExportError(
                f'Original and weicai image shapes do not match for {stem}: {original_shape} vs {weicai_shape}'
            )
        if image_shape is None:
            image_shape = original_shape
        elif original_shape != image_shape:
            raise CoordinateExportError(
                f'Inconsistent original image shapes detected: {image_shape} vs {original_shape} for {original_path}'
            )

        slices.append(
            XuLingxiSlice(
                stem=stem,
                filename=original_path.name,
                original_filename=original_path.name,
                weicai_filename=weicai_path.name,
                slice_stem=stem,
                scan_index=scan_index,
                case_key=case_key,
                original_path=original_path,
                weicai_path=weicai_path,
                metadata_path=metadata_path,
                metadata=metadata,
                metadata_present=metadata_present,
                image_shape=original_shape,
            )
        )

    if len(case_keys) != 1:
        raise CoordinateExportError(f'Expected a single case_key across 12 slices, found {sorted(case_keys)}.')
    resolved_case_key = next(iter(case_keys))
    return XuLingxiCase(
        case_id=case_id,
        case_key=resolved_case_key,
        patient_name=patient_name,
        patient_id=patient_id,
        laterality=laterality,
        diagnosis=diagnosis,
        stage=stage,
        source_excel=source_excel,
        source_excel_basename=source_excel_basename,
        source_row_index=source_row_index,
        input_root=workflow_input_root,
        originals_dir=originals_dir,
        weicai_dir=weicai_dir,
        metadata_dir=metadata_dir if metadata_dir is not None and metadata_dir.exists() else None,
        slices=slices,
        image_shape=image_shape,
        metadata_available=metadata_dir is not None and metadata_dir.exists() and any(slice_case.metadata_present for slice_case in slices),
        ordering_mode='filename_trailing_oct_index',
        ordered_stems=ordered_stems,
        ordered_filenames=ordered_filenames,
        identity_hints=_identity_hints_from_case(metadata_values, identity_hints_source_case, laterality),
        pixel_grid_consistent=True,
    )


def _load_xu_lingxi_case(input_root=None, manifest_case: ManifestCase | None = None, group_root=None, group_directory_map=None) -> XuLingxiCase:
    if manifest_case is not None:
        if group_root is None:
            raise CoordinateExportError('Manifest-driven Stage1 requires a group_root.')
        group_root_path = Path(group_root).expanduser().resolve()
        if not group_root_path.exists():
            raise CoordinateExportError(f'Group root does not exist: {group_root_path}')
        if _is_volume_manifest_case(manifest_case):
            case, _processed_stack, _preprocessing = _build_xu_lingxi_volume_case(
                manifest_case=manifest_case,
                group_root=group_root_path,
                group_directory_map=group_directory_map,
            )
            return case
        patient_dir = _resolve_manifest_patient_dir(manifest_case, group_root_path, group_directory_map)
        originals_dir = patient_dir / 'originals'
        weicai_dir = patient_dir / 'weicai'
        metadata_dir = patient_dir / 'metadata'
        for required_dir in (originals_dir, weicai_dir):
            if not required_dir.exists():
                raise CoordinateExportError(f'Missing required workflow directory: {required_dir}')
        original_paths = _filter_files_by_laterality(
            _collect_files_by_stem(originals_dir, ('.jpg', '.jpeg')),
            manifest_case.laterality,
            'originals',
        )
        weicai_paths = _filter_files_by_laterality(
            _collect_files_by_stem(weicai_dir, ('.png',)),
            manifest_case.laterality,
            'weicai',
        )
        metadata_paths = _collect_stems(metadata_dir, '*.json') if metadata_dir.exists() else {}
        return _build_xu_lingxi_case(
            case_id=manifest_case.case_id,
            patient_name=manifest_case.patient_name,
            patient_id=manifest_case.patient_id,
            laterality=manifest_case.laterality,
            diagnosis=manifest_case.diagnosis,
            stage=manifest_case.stage,
            source_excel=manifest_case.source_excel,
            source_excel_basename=manifest_case.source_excel_basename,
            source_row_index=manifest_case.source_row_index,
            workflow_input_root=patient_dir,
            originals_dir=originals_dir,
            weicai_dir=weicai_dir,
            metadata_dir=metadata_dir,
            original_paths=original_paths,
            weicai_paths=weicai_paths,
            metadata_paths=metadata_paths,
            identity_hints_source_case=manifest_case,
        )

    resolved_root = _resolve_workflow_input_root(input_root)
    if (resolved_root / 'originals').exists() and (resolved_root / 'weicai').exists():
        workflow_input_root = resolved_root
        case_root = resolved_root.parent if resolved_root.name == 'input' else resolved_root
    elif (resolved_root / 'input' / 'originals').exists() and (resolved_root / 'input' / 'weicai').exists():
        workflow_input_root = resolved_root / 'input'
        case_root = resolved_root
    else:
        workflow_input_root = resolved_root
        case_root = resolved_root.parent if resolved_root.name == 'input' else resolved_root
    originals_dir = workflow_input_root / 'originals'
    weicai_dir = workflow_input_root / 'weicai'
    metadata_dir = workflow_input_root / 'metadata'
    for required_dir in (originals_dir, weicai_dir):
        if not required_dir.exists():
            raise CoordinateExportError(f'Missing required workflow directory: {required_dir}')

    original_paths = _collect_files_by_stem(originals_dir, ('.jpg', '.jpeg'))
    weicai_paths = _collect_files_by_stem(weicai_dir, ('.png',))
    metadata_paths = _collect_stems(metadata_dir, '*.json') if metadata_dir.exists() else {}
    laterality_values = {_parse_filename_laterality(path) for path in original_paths.values()}
    if len(laterality_values) != 1:
        raise CoordinateExportError(f'Expected a single laterality across direct input mode, found {sorted(laterality_values)}.')
    laterality = next(iter(laterality_values))
    patient_name = case_root.name
    return _build_xu_lingxi_case(
        case_id=case_root.name,
        patient_name=patient_name,
        patient_id=patient_name,
        laterality=laterality,
        diagnosis=None,
        stage=None,
        source_excel=None,
        source_excel_basename=None,
        source_row_index=None,
        workflow_input_root=workflow_input_root,
        originals_dir=originals_dir,
        weicai_dir=weicai_dir,
        metadata_dir=metadata_dir,
        original_paths=original_paths,
        weicai_paths=weicai_paths,
        metadata_paths=metadata_paths,
        identity_hints_source_case=None,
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


def _contiguous_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    segments = []
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            segments.append((start, index - 1))
            start = None
    if start is not None:
        segments.append((start, len(mask) - 1))
    return segments


def _rolling_window_max_mean(values: np.ndarray, window: int) -> float:
    if len(values) == 0:
        return 0.0
    if len(values) < window:
        return float(np.mean(values))
    return float(max(np.mean(values[index:index + window]) for index in range(0, len(values) - window + 1)))


def _compute_signal_profile(original_image: np.ndarray, usable_x: np.ndarray, usable_y: np.ndarray) -> tuple[np.ndarray, dict]:
    image_height = int(original_image.shape[0])
    half_window = int(np.clip(round(image_height * 0.01), 4, 7))
    scores = []
    for x_value, y_value in zip(usable_x, usable_y):
        center_y = int(round(y_value))
        y_start = max(0, center_y - half_window)
        y_end = min(image_height, center_y + half_window + 1)
        vertical_band = original_image[y_start:y_end, int(x_value)].astype(float)
        if len(vertical_band) == 0:
            scores.append(0.0)
            continue
        denoised_band = _moving_median(vertical_band, 3) if len(vertical_band) >= 3 else vertical_band
        scores.append(_rolling_window_max_mean(denoised_band, min(3, len(denoised_band))))
    raw_profile = np.asarray(scores, dtype=float)
    smoothed_profile = _moving_mean(raw_profile, 5) if len(raw_profile) >= 5 else raw_profile
    return smoothed_profile, {
        'vertical_half_window_px': half_window,
        'signal_profile_median': float(np.median(smoothed_profile)) if len(smoothed_profile) else 0.0,
        'signal_profile_q80': float(np.percentile(smoothed_profile, 80)) if len(smoothed_profile) else 0.0,
    }


def _choose_central_high_signal_band(usable_x: np.ndarray, signal_profile: np.ndarray) -> tuple[tuple[int, int] | None, dict]:
    if len(signal_profile) == 0:
        return None, {'threshold': 0.0, 'central_band_candidates': []}
    profile_median = float(np.median(signal_profile))
    profile_q80 = float(np.percentile(signal_profile, 80))
    threshold = profile_median + 0.35 * max(0.0, profile_q80 - profile_median)
    candidate_segments = _contiguous_segments(signal_profile >= threshold)
    if not candidate_segments:
        best_index = int(np.argmax(signal_profile))
        candidate_segments = [(best_index, best_index)]

    usable_width = max(1.0, float(usable_x[-1] - usable_x[0]))
    center_x = 0.5 * float(usable_x[0] + usable_x[-1])
    central_focus_start = center_x - 0.2 * usable_width
    central_focus_end = center_x + 0.2 * usable_width
    scored_candidates = []
    for start_index, end_index in candidate_segments:
        start_x = float(usable_x[start_index])
        end_x = float(usable_x[end_index])
        overlap = max(0.0, min(end_x, central_focus_end) - max(start_x, central_focus_start))
        length = end_index - start_index + 1
        band_width = max(1.0, end_x - start_x + 1.0)
        mean_signal = float(np.mean(signal_profile[start_index:end_index + 1]))
        segment_center = 0.5 * (start_x + end_x)
        center_distance = abs(segment_center - center_x)
        covers_center = start_x <= center_x <= end_x
        scored_candidates.append({
            'indices': (start_index, end_index),
            'start_x': int(start_x),
            'end_x': int(end_x),
            'overlap': float(overlap),
            'overlap_ratio': float(overlap / band_width),
            'length': int(length),
            'mean_signal': mean_signal,
            'center_distance': float(center_distance),
            'covers_center': bool(covers_center),
        })

    centered = [candidate for candidate in scored_candidates if candidate['covers_center']]
    overlapping = [candidate for candidate in scored_candidates if candidate['overlap'] > 0]
    pool = centered if centered else overlapping if overlapping else scored_candidates
    chosen = max(
        pool,
        key=lambda item: (
            item['covers_center'],
            item['overlap_ratio'],
            -item['center_distance'],
            item['length'],
            item['mean_signal'],
        ),
    )
    return chosen['indices'], {
        'threshold': float(threshold),
        'central_focus_start_x': int(round(central_focus_start)),
        'central_focus_end_x': int(round(central_focus_end)),
        'central_band_candidates': scored_candidates,
        'chosen_band_start_x': chosen['start_x'],
        'chosen_band_end_x': chosen['end_x'],
    }


def _refine_signal_band_boundary(signal_profile: np.ndarray, initial_index: int, side: str, window: int, threshold: float) -> int:
    if len(signal_profile) == 0:
        return initial_index
    if side == 'left':
        indices = range(initial_index, min(len(signal_profile), initial_index + window + 1))
    else:
        indices = range(initial_index, max(-1, initial_index - window - 1), -1)
    gradient = np.abs(np.gradient(signal_profile)) if len(signal_profile) > 1 else np.zeros(len(signal_profile), dtype=float)
    window_indices = list(indices)
    if not window_indices:
        return initial_index
    gradient_limit = float(np.percentile(gradient[window_indices], 65)) if len(window_indices) > 1 else float(gradient[initial_index])
    best_index = initial_index
    for index in indices:
        if side == 'left':
            local_slice = signal_profile[index:min(len(signal_profile), index + 3)]
        else:
            local_slice = signal_profile[max(0, index - 2):index + 1]
        if len(local_slice) == 0:
            continue
        if float(np.mean(local_slice)) < threshold:
            continue
        if float(gradient[index]) > gradient_limit:
            continue
        best_index = index
        break
    return int(best_index)


def _mean_segment(values: np.ndarray, start: int, end: int) -> float | None:
    if start > end or len(values) == 0:
        return None
    start = max(0, start)
    end = min(len(values) - 1, end)
    if start > end:
        return None
    return float(np.mean(values[start:end + 1]))


def _detect_research_endpoints(rnfl_bottom: list, bmo_endpoints: dict | None, original_image: np.ndarray) -> dict:
    if not rnfl_bottom:
        raise CoordinateExportError('Cannot detect research endpoints without RNFL lower-boundary points.')

    x_values = np.asarray([point[0] for point in rnfl_bottom], dtype=int)
    y_values = np.asarray([point[1] for point in rnfl_bottom], dtype=float)
    reasons = []

    if bmo_endpoints is None:
        reasons.append('missing_bmo_endpoints')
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
        reasons.append('usable_span_too_small_after_margin')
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
                'bmo_left_x': int(left_bmo_x),
                'bmo_right_x': int(right_bmo_x),
                'safety_margin_px': int(safety_margin),
                'reasons': reasons + ['insufficient_usable_rnfl_bottom_points'],
            },
        }

    signal_profile, signal_stats = _compute_signal_profile(original_image, usable_x, usable_y)
    initial_band, band_stats = _choose_central_high_signal_band(usable_x, signal_profile)
    if initial_band is None:
        reasons.append('no_central_high_signal_band')
        initial_band = (0, len(usable_x) - 1)

    initial_left, initial_right = initial_band
    refine_window = int(np.clip(round(0.05 * max(1, usable_x[-1] - usable_x[0])), 6, 20))
    refined_left = _refine_signal_band_boundary(signal_profile, initial_left, 'left', refine_window, band_stats['threshold'])
    refined_right = _refine_signal_band_boundary(signal_profile, initial_right, 'right', refine_window, band_stats['threshold'])
    if refined_left > refined_right:
        refined_left, refined_right = initial_left, initial_right
        reasons.append('refinement_inverted_band')

    span = int(usable_x[refined_right] - usable_x[refined_left])
    usable_width = max(1, int(usable_x[-1] - usable_x[0]))
    center_x = 0.5 * float(usable_x[0] + usable_x[-1])
    left_distance = max(1.0, center_x - float(usable_x[refined_left]))
    right_distance = max(1.0, float(usable_x[refined_right]) - center_x)
    central_overlap = max(
        0.0,
        min(float(usable_x[refined_right]), band_stats['central_focus_end_x']) - max(float(usable_x[refined_left]), band_stats['central_focus_start_x']),
    )
    hard_reasons = [reason for reason in reasons]
    central_focus_width = max(1.0, float(band_stats['central_focus_end_x'] - band_stats['central_focus_start_x']))
    if span < max(6, int(round(0.05 * usable_width))):
        hard_reasons.append('endpoint_distance_collapses_toward_center')
    if central_overlap < max(6.0, 0.08 * central_focus_width):
        hard_reasons.append('band_does_not_cover_central_region')
    if max(left_distance / right_distance, right_distance / left_distance) > 4.0:
        reasons.append('endpoint_pair_grossly_imbalanced')

    inner_window = max(3, int(round(max(1, refined_right - refined_left) * 0.15)))
    center_window_start = refined_left + max(0, (refined_right - refined_left) // 3)
    center_window_end = refined_right - max(0, (refined_right - refined_left) // 3)
    central_mean_y = _mean_segment(usable_y, center_window_start, center_window_end)
    left_inner_mean = _mean_segment(usable_y, refined_left, refined_left + inner_window)
    right_inner_mean = _mean_segment(usable_y, refined_right - inner_window, refined_right)
    if central_mean_y is not None and left_inner_mean is not None and right_inner_mean is not None:
        if (central_mean_y - left_inner_mean) > 8.0 or (central_mean_y - right_inner_mean) > 8.0:
            reasons.append('side_wall_residue_remains_between_endpoints')

    left_point = [int(usable_x[refined_left]), int(round(usable_y[refined_left]))]
    right_point = [int(usable_x[refined_right]), int(round(usable_y[refined_right]))]
    return {
        'left_endpoint_auto': left_point,
        'right_endpoint_auto': right_point,
        'confidence_flag': 'high' if not hard_reasons else 'low',
        'confidence_score': float(np.clip(1.0 - 0.15 * len(hard_reasons), 0.0, 1.0)),
        'confidence_reason': 'auto_detection_ok' if not hard_reasons else '; '.join(hard_reasons),
        'diagnostics': {
            'bmo_left_x': int(left_bmo_x),
            'bmo_right_x': int(right_bmo_x),
            'safety_margin_px': int(safety_margin),
            'signal_threshold': band_stats['threshold'],
            'vertical_half_window_px': signal_stats['vertical_half_window_px'],
            'signal_profile_median': signal_stats['signal_profile_median'],
            'signal_profile_q80': signal_stats['signal_profile_q80'],
            'central_focus_start_x': band_stats['central_focus_start_x'],
            'central_focus_end_x': band_stats['central_focus_end_x'],
            'initial_band_start_x': int(usable_x[initial_left]),
            'initial_band_end_x': int(usable_x[initial_right]),
            'refined_band_start_x': int(usable_x[refined_left]),
            'refined_band_end_x': int(usable_x[refined_right]),
            'candidate_bands': band_stats['central_band_candidates'],
            'review_notes': reasons,
            'confidence_reasons': hard_reasons,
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


def _write_labelme_review_json(path: Path, image_path: str, image_shape: tuple, left_point: list, right_point: list) -> None:
    payload = {
        'version': '5.5.0',
        'flags': {},
        'shapes': _build_labelme_shapes(left_point, right_point),
        'imagePath': image_path,
        'imageData': None,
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


def _extract_workflow_structural_slice(slice_case: XuLingxiSlice, mask_2d: np.ndarray, original_image: np.ndarray, scan_index: int) -> dict:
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
    endpoint_detection = _detect_research_endpoints(scan_payload['rnfl_bottom'], bmo_endpoints, original_image)
    return {
        'stem': slice_case.stem,
        'slice_stem': slice_case.slice_stem,
        'filename': slice_case.filename,
        'case_key': slice_case.case_key,
        'scan_index': slice_case.scan_index,
        'scan_id': scan_payload['scan_id'],
        'scan_type': scan_payload['scan_type'],
        'image_shape': scan_payload['image_shape'],
        'input_paths': {
            'original': str(slice_case.original_path),
            'weicai': str(slice_case.weicai_path),
            'metadata': str(slice_case.metadata_path) if slice_case.metadata_path is not None else None,
        },
        'metadata_present': slice_case.metadata_present,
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


def _resolve_review_bundle_dir(output_root_path: Path) -> Path:
    return output_root_path / 'review_bundle'


def _copy_review_bundle_image(source_path: Path, destination_path: Path) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, destination_path)


def _load_existing_qc_selection(qc_selection_path: Path, expected_stems: list[str]) -> str | None:
    if not qc_selection_path.exists():
        return None
    try:
        with qc_selection_path.open('r', encoding='utf-8') as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    if payload.get('matched_stems') != expected_stems:
        return None
    selected_stem = payload.get('selected_stem')
    if selected_stem not in expected_stems:
        return None
    return selected_stem


def export_xu_lingxi_stage1(input_root=None, nnunet_results_root=None, output_root=None) -> dict:
    from oct_onh.stage1_runner import run_stage1

    return run_stage1(
        input_root=input_root,
        stage1_root=output_root,
        nnunet_results_root=nnunet_results_root,
    )


def _load_stage1_results(output_root: Path) -> tuple[dict, Path]:
    manifest_path = output_root / 'stage1' / 'structural' / 'stage1_results.json'
    if not manifest_path.exists():
        raise CoordinateExportError(f'Missing stage-1 results manifest: {manifest_path}')
    with manifest_path.open('r', encoding='utf-8') as handle:
        return json.load(handle), manifest_path


def _review_stems_from_dir(review_dir: Path) -> dict:
    return _collect_stems(review_dir, '*.json')


def export_xu_lingxi_stage2(input_root=None, output_root=None, review_complete=False, stage1_root=None, stage2_root=None, review_bundle_dir=None) -> dict:
    del input_root
    from oct_onh.stage2_runner import run_stage2

    return run_stage2(
        stage1_root=stage1_root or output_root,
        stage2_root=stage2_root or output_root,
        review_complete=review_complete,
        review_bundle_dir=review_bundle_dir,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Export Heidelberg RNFL/ILM/BMO coordinates.')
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
