import argparse
import gzip
import importlib.util
import json
import os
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

    from oct_onh.model import ONHSegmentationModel

    image_stack = np.array([_load_scan_pixels(path) for path in sample.scan_paths])
    model = ONHSegmentationModel(path=str(resolved_weights_path))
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

    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
