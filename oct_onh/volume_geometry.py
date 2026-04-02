import importlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom

from oct_onh.excel_manifest import ManifestCase
from oct_onh.loading_utils import load_dicom
from oct_onh.octbscan import OCTBScan
from oct_onh.opticdisc import OpticDiscRadialBScan, compute_rnfl_mask_2d
from oct_onh.volume_case_resolver import VolumeCaseResolutionError, resolve_volume_case
from oct_onh.workflow_contract import now_timestamp


HEIDELBERG_LATERALITY = 'R'
HEIDELBERG_BSCAN_WIDTH_MM = 0.0057
HEIDELBERG_BSCAN_HEIGHT_MM = 0.0038
HEIDELBERG_ENFACE_RESOLUTION_MM = 0.0057
FIXED_512_INTER_SLICE_SPACING_MM = 0.0117188
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NNUNET_RESULTS_ROOT = Path('weights')
NNUNET_MODEL_SUBPATH = Path('model') / 'nnUNet_plans'


class CoordinateExportError(RuntimeError):
    pass


class SegmentationSourceError(CoordinateExportError):
    pass


@dataclass(frozen=True)
class VolumeSlice:
    slice_stem: str
    filename: str
    image_shape: tuple[int, int]
    source_slice_index_1based: int
    array_slice_index_0based: int
    processed_order: int


@dataclass(frozen=True)
class VolumeGeometryCase:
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
    slices: list[VolumeSlice]
    image_shape: tuple[int, int]
    slice_stems: list[str]
    slice_filenames: list[str]
    identity_hints: dict
    pixel_grid_consistent: bool
    input_kind: str
    resolved_volume_path: Path
    disc_slice_start: int
    disc_slice_end: int
    array_slice_start: int
    array_slice_end: int
    source_volume_slice_count: int


@dataclass(frozen=True)
class VolumeGeometryBundle:
    case: VolumeGeometryCase
    processed_stack: np.ndarray
    preprocessing: list[dict]
    spacing_metadata: dict
    timings: dict


def _serialize_dicom_raw_value(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_serialize_dicom_raw_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, '__iter__') and not isinstance(value, (bytes, bytearray)):
        try:
            return [_serialize_dicom_raw_value(item) for item in list(value)]
        except TypeError:
            pass
    return str(value)


def _raw_dicom_field_record(ds, tag: tuple[int, int], keyword: str) -> dict:
    element = ds.get(tag)
    return {
        'keyword': keyword,
        'tag': f'({tag[0]:04X},{tag[1]:04X})',
        'present': element is not None,
        'raw_value': _serialize_dicom_raw_value(element.value) if element is not None else None,
    }


def _float_or_none(value) -> float | None:
    if value in (None, ''):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _spacing_field_payload(value, units: str, raw_fields: list[str], detail: str) -> dict:
    return {
        'value': value,
        'units': units,
        'raw_dicom_fields_used': raw_fields,
        'detail': detail,
    }


def _build_spacing_metadata(dicom_path: Path) -> dict:
    dataset = pydicom.dcmread(str(dicom_path), stop_before_pixels=True)
    raw_pixel_spacing = _raw_dicom_field_record(dataset, (0x0028, 0x0030), 'PixelSpacing')
    raw_slice_thickness = _raw_dicom_field_record(dataset, (0x0018, 0x0050), 'SliceThickness')
    raw_spacing_between_slices = _raw_dicom_field_record(dataset, (0x0018, 0x0088), 'SpacingBetweenSlices')

    pixel_spacing_values = raw_pixel_spacing['raw_value'] if raw_pixel_spacing['present'] else None
    pixel_spacing_list = pixel_spacing_values if isinstance(pixel_spacing_values, list) else None
    in_slice_depth_spacing = _float_or_none(pixel_spacing_list[0]) if pixel_spacing_list and len(pixel_spacing_list) >= 1 else None
    in_slice_lateral_spacing = _float_or_none(pixel_spacing_list[1]) if pixel_spacing_list and len(pixel_spacing_list) >= 2 else None
    slice_thickness_reported = _float_or_none(raw_slice_thickness['raw_value']) if raw_slice_thickness['present'] else None
    explicit_inter_slice_spacing = _float_or_none(raw_spacing_between_slices['raw_value']) if raw_spacing_between_slices['present'] else None
    inter_slice_spacing = (
        explicit_inter_slice_spacing
        if explicit_inter_slice_spacing is not None
        else float(FIXED_512_INTER_SLICE_SPACING_MM)
    )
    inter_slice_spacing_uses_fixed_512_fallback = explicit_inter_slice_spacing is None

    interpreted_spacing = {
        'raw_pixel_spacing': _spacing_field_payload(
            pixel_spacing_list,
            'mm_per_pixel',
            ['PixelSpacing'] if raw_pixel_spacing['present'] else [],
            'Verbatim PixelSpacing multi-value as read from DICOM.',
        ),
        'in_slice_depth_spacing': _spacing_field_payload(
            in_slice_depth_spacing,
            'mm_per_pixel',
            ['PixelSpacing'] if in_slice_depth_spacing is not None else [],
            'Derived from PixelSpacing[0] for the scanner-native in-slice depth axis.',
        ),
        'in_slice_lateral_spacing': _spacing_field_payload(
            in_slice_lateral_spacing,
            'mm_per_pixel',
            ['PixelSpacing'] if in_slice_lateral_spacing is not None else [],
            'Derived from PixelSpacing[1] for the scanner-native in-slice lateral axis.',
        ),
        'slice_thickness_reported': _spacing_field_payload(
            slice_thickness_reported,
            'mm',
            ['SliceThickness'] if slice_thickness_reported is not None else [],
            'Reported SliceThickness value preserved for provenance only.',
        ),
        'inter_slice_spacing': _spacing_field_payload(
            inter_slice_spacing,
            'mm',
            (
                ['SpacingBetweenSlices']
                if not inter_slice_spacing_uses_fixed_512_fallback
                else ['fixed_512_inter_slice_spacing_fallback']
            ),
            (
                'Derived from explicit SpacingBetweenSlices.'
                if not inter_slice_spacing_uses_fixed_512_fallback
                else (
                    '512 workflow fixed inter-slice spacing fallback of 0.0117188 mm applied because '
                    'SpacingBetweenSlices was missing; this is not an explicit DICOM SpacingBetweenSlices value.'
                )
            ),
        ),
    }
    derivation_map = {
        'raw_pixel_spacing': {
            'from_raw_fields': ['PixelSpacing'] if raw_pixel_spacing['present'] else [],
            'detail': 'Stored verbatim from DICOM without reinterpretation.',
        },
        'in_slice_depth_spacing': {
            'from_raw_fields': ['PixelSpacing'] if in_slice_depth_spacing is not None else [],
            'detail': 'PixelSpacing[0] mapped to the scanner-native in-slice depth axis.',
        },
        'in_slice_lateral_spacing': {
            'from_raw_fields': ['PixelSpacing'] if in_slice_lateral_spacing is not None else [],
            'detail': 'PixelSpacing[1] mapped to the scanner-native in-slice lateral axis.',
        },
        'slice_thickness_reported': {
            'from_raw_fields': ['SliceThickness'] if slice_thickness_reported is not None else [],
            'detail': 'Preserved as reported thickness only; not used as inter-slice spacing automatically.',
        },
        'inter_slice_spacing': {
            'from_raw_fields': (
                ['SpacingBetweenSlices']
                if not inter_slice_spacing_uses_fixed_512_fallback
                else ['fixed_512_inter_slice_spacing_fallback']
            ),
            'detail': (
                'Explicit SpacingBetweenSlices mapped directly to the scanner-native inter-slice axis.'
                if not inter_slice_spacing_uses_fixed_512_fallback
                else (
                    '512 workflow fixed 0.0117188 mm inter-slice spacing fallback applied because '
                    'SpacingBetweenSlices was missing. This fallback is workflow-specific and is not a general DICOM rule.'
                )
            ),
        },
    }
    verification = {
        'in_slice_depth_spacing_verified': in_slice_depth_spacing is not None,
        'in_slice_lateral_spacing_verified': in_slice_lateral_spacing is not None,
        'inter_slice_spacing_verified': inter_slice_spacing is not None,
        'slice_thickness_reported_present': slice_thickness_reported is not None,
        'physical_coordinate_lifting_ready': (
            in_slice_depth_spacing is not None
            and in_slice_lateral_spacing is not None
            and inter_slice_spacing is not None
        ),
    }
    return {
        'raw_dicom_geometry': {
            'PixelSpacing': raw_pixel_spacing,
            'SliceThickness': raw_slice_thickness,
            'SpacingBetweenSlices': raw_spacing_between_slices,
        },
        'interpreted_spacing': interpreted_spacing,
        'derivation_map': derivation_map,
        'verification': verification,
        'notes': [
            (
                'For the 512 workflow only, missing SpacingBetweenSlices falls back to a fixed '
                f'{FIXED_512_INTER_SLICE_SPACING_MM:.7f} mm inter-slice spacing.'
            ),
            'This fixed 512 spacing fallback is workflow-specific and does not represent a general DICOM interpretation rule.',
        ],
    }


def _inference_runtime_visibility(model, requested_device: str) -> dict:
    torch_module = importlib.import_module('torch')
    runtime_device = model.runtime_device()
    model_device = str(runtime_device)
    gpu_name = None
    if torch_module.cuda.is_available():
        try:
            gpu_name = torch_module.cuda.get_device_name(runtime_device)
        except (TypeError, RuntimeError):
            gpu_name = torch_module.cuda.get_device_name(0) if torch_module.cuda.device_count() > 0 else None
    return {
        'torch_cuda_is_available': bool(torch_module.cuda.is_available()),
        'torch_version_cuda': torch_module.version.cuda,
        'requested_device': requested_device,
        'model_device': model_device,
        'input_container_type': 'numpy.ndarray',
        'input_tensor_device': 'nnunet_internal_transfer',
        'input_tensor_device_note': (
            'predict_from_list_of_npy_arrays receives NumPy input and creates tensors internally on the predictor device.'
        ),
        'gpu_name': gpu_name,
    }


def _run_inference_on_image_stack(
    image_stack: np.ndarray,
    weights_path: Path,
    *,
    prefer_cuda: bool = False,
    return_runtime_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    from oct_onh.model import ONHSegmentationModel

    torch_module = importlib.import_module('torch')
    requested_device = 'cuda' if prefer_cuda and torch_module.cuda.is_available() else 'cpu'
    model = ONHSegmentationModel(path=str(weights_path), device=requested_device)
    runtime_info = _inference_runtime_visibility(model, requested_device)
    if runtime_info['model_device'].startswith('cuda'):
        torch_module.cuda.synchronize()
    inference_start = time.perf_counter()
    segmentation = model.predict(image_stack)
    if runtime_info['model_device'].startswith('cuda'):
        torch_module.cuda.synchronize()
    runtime_info['forward_seconds'] = time.perf_counter() - inference_start
    if return_runtime_info:
        return segmentation, runtime_info
    return segmentation


def _resolve_weights_path(weights_path=None) -> Path:
    candidate = Path(weights_path) if weights_path else REPO_ROOT / DEFAULT_NNUNET_RESULTS_ROOT / NNUNET_MODEL_SUBPATH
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


def _resolve_workflow_weights_path(nnunet_results_root=None) -> Path:
    results_root = Path(nnunet_results_root) if nnunet_results_root else REPO_ROOT / DEFAULT_NNUNET_RESULTS_ROOT
    results_root = results_root.expanduser().resolve()
    return _resolve_weights_path(results_root / NNUNET_MODEL_SUBPATH)


def _require_importable_module(module_name: str) -> None:
    try:
        importlib.import_module(module_name)
    except Exception as exc:  # pragma: no cover
        raise SegmentationSourceError(f'Missing {module_name}; cannot run nnUNet inference.') from exc


def verify_workflow_dependencies() -> dict:
    _require_importable_module('torch')
    _require_importable_module('nnunetv2')
    return {'torch': True, 'nnunetv2': True}


def _validate_segmentation_shape(segmentation: np.ndarray, rows: int, cols: int, expected_slice_count: int) -> None:
    if segmentation.ndim != 3:
        raise SegmentationSourceError(f'Expected a 3D segmentation array, got shape {segmentation.shape}.')
    expected_shape = (expected_slice_count, rows, cols)
    if tuple(segmentation.shape) != expected_shape:
        raise SegmentationSourceError(
            f'Segmentation shape mismatch: expected {expected_shape}, got {tuple(segmentation.shape)}.'
        )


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


def _identity_hints_from_manifest_case(manifest_case: ManifestCase) -> dict:
    hints = {
        'name': manifest_case.patient_name,
        'eye_side': manifest_case.laterality,
    }
    if manifest_case.sex_code is not None:
        hints['sex'] = manifest_case.sex_code
    return hints


def _build_volume_case(
    *,
    manifest_case: ManifestCase,
    group_root: Path,
    group_directory_map: dict | None,
) -> tuple[VolumeGeometryCase, np.ndarray, list[dict], dict, dict]:
    resolver_start = time.perf_counter()
    try:
        resolved = resolve_volume_case(
            manifest_case,
            group_root=group_root,
            group_directory_map=group_directory_map,
        )
    except VolumeCaseResolutionError as exc:
        raise CoordinateExportError(str(exc)) from exc
    resolver_seconds = time.perf_counter() - resolver_start

    dicom_load_start = time.perf_counter()
    volume, _slice_thickness, _pixelspacing = load_dicom(str(resolved.dicom_path))
    spacing_metadata = _build_spacing_metadata(resolved.dicom_path)
    dicom_load_seconds = time.perf_counter() - dicom_load_start
    if volume.ndim != 3:
        raise CoordinateExportError(
            f'Expected a 3D DICOM volume for 512 workflow, got shape {tuple(volume.shape)} from {resolved.dicom_path}.'
        )

    total_slices = int(volume.shape[0])
    disc_range_start = time.perf_counter()
    array_slice_start, array_slice_end = _validate_volume_disc_range(
        total_slices,
        resolved.disc_slice_start,
        resolved.disc_slice_end,
    )
    processed_stack = np.asarray(volume[array_slice_start:array_slice_end + 1], dtype=volume.dtype)
    disc_range_extraction_seconds = time.perf_counter() - disc_range_start

    image_shape = (int(processed_stack.shape[1]), int(processed_stack.shape[2]))
    slices = []
    preprocessing = []
    slice_stems = []
    slice_filenames = []
    for processed_order, array_slice_index_0based in enumerate(range(array_slice_start, array_slice_end + 1)):
        source_slice_index_1based = int(array_slice_index_0based + 1)
        slice_stem = _volume_slice_stem(manifest_case.case_id, source_slice_index_1based)
        filename = _volume_slice_filename(resolved.dicom_path, source_slice_index_1based)
        slices.append(
            VolumeSlice(
                slice_stem=slice_stem,
                filename=filename,
                image_shape=image_shape,
                source_slice_index_1based=source_slice_index_1based,
                array_slice_index_0based=int(array_slice_index_0based),
                processed_order=int(processed_order),
            )
        )
        preprocessing.append(_volume_slice_preprocessing(resolved.dicom_path, image_shape, source_slice_index_1based))
        slice_stems.append(slice_stem)
        slice_filenames.append(filename)

    case = VolumeGeometryCase(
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
        slices=slices,
        image_shape=image_shape,
        slice_stems=slice_stems,
        slice_filenames=slice_filenames,
        identity_hints=_identity_hints_from_manifest_case(manifest_case),
        pixel_grid_consistent=True,
        input_kind='volume_512_dicom',
        resolved_volume_path=resolved.dicom_path,
        disc_slice_start=resolved.disc_slice_start,
        disc_slice_end=resolved.disc_slice_end,
        array_slice_start=array_slice_start,
        array_slice_end=array_slice_end,
        source_volume_slice_count=total_slices,
    )
    return case, processed_stack, preprocessing, spacing_metadata, {
        'resolver_manifest_selection_seconds': resolver_seconds,
        'dicom_load_seconds': dicom_load_seconds,
        'disc_range_extraction_seconds': disc_range_extraction_seconds,
    }


def load_volume_geometry_bundle(
    *,
    manifest_case: ManifestCase,
    group_root: Path,
    group_directory_map: dict | None,
) -> VolumeGeometryBundle:
    case, processed_stack, preprocessing, spacing_metadata, timings = _build_volume_case(
        manifest_case=manifest_case,
        group_root=group_root,
        group_directory_map=group_directory_map,
    )
    return VolumeGeometryBundle(
        case=case,
        processed_stack=processed_stack,
        preprocessing=preprocessing,
        spacing_metadata=spacing_metadata,
        timings=timings,
    )


def _volume_coordinate_system() -> dict:
    return {
        'name': 'scanner_native_volume_axes',
        'source_of_truth_axis_names': {
            'axis_0': 'in_slice_lateral',
            'axis_1': 'in_slice_depth',
            'axis_2': 'inter_slice',
        },
        'axis_order': ['in_slice_lateral', 'in_slice_depth', 'inter_slice'],
        'axis_definition': {
            'in_slice_lateral': {
                'description': 'Scanner-native in-slice lateral axis.',
                'index_field': 'in_slice_lateral_px',
                'index_units': 'pixel',
                'physical_field': 'in_slice_lateral_mm',
                'physical_units': 'mm',
            },
            'in_slice_depth': {
                'description': 'Scanner-native in-slice depth axis.',
                'index_field': 'in_slice_depth_px',
                'index_units': 'pixel',
                'physical_field': 'in_slice_depth_mm',
                'physical_units': 'mm',
            },
            'inter_slice': {
                'description': 'Scanner-native inter-slice axis across the volume stack.',
                'index_field': 'inter_slice_index_0based',
                'index_units': 'slice_index',
                'physical_field': 'inter_slice_mm',
                'physical_units': 'mm',
            },
        },
        'coordinate_spaces': {
            'source_2d_coordinates': 'Per-slice source-of-truth coordinates remain in bmo_2d_px and ilm_2d_px.',
            'native_index_coordinates': (
                '3D native index coordinates use the scanner-native axis order '
                '[in_slice_lateral, in_slice_depth, inter_slice].'
            ),
            'native_physical_coordinates': (
                '3D native physical coordinates are emitted only when verified in-slice and inter-slice spacing is available.'
            ),
        },
        'intended_future_use': 'Later code may derive an anatomical frame, but this artifact remains scanner-native.',
    }


def _native_index_point(point_2d: list[int], array_slice_index_0based: int) -> dict:
    return {
        'in_slice_lateral_px': int(point_2d[0]),
        'in_slice_depth_px': int(point_2d[1]),
        'inter_slice_index_0based': int(array_slice_index_0based),
    }


def _native_physical_point(point_2d: list[int], array_slice_index_0based: int, spacing_metadata: dict) -> dict | None:
    interpreted = spacing_metadata['interpreted_spacing']
    lateral_spacing = interpreted['in_slice_lateral_spacing']['value']
    depth_spacing = interpreted['in_slice_depth_spacing']['value']
    inter_slice_spacing = interpreted['inter_slice_spacing']['value']
    if lateral_spacing is None or depth_spacing is None or inter_slice_spacing is None:
        return None
    return {
        'in_slice_lateral_mm': float(point_2d[0]) * float(lateral_spacing),
        'in_slice_depth_mm': float(point_2d[1]) * float(depth_spacing),
        'inter_slice_mm': float(array_slice_index_0based) * float(inter_slice_spacing),
    }


def _physical_3d_status(spacing_metadata: dict) -> str:
    verification = spacing_metadata['verification']
    if verification['physical_coordinate_lifting_ready']:
        return 'verified_native_spacing_ready'
    if not verification['inter_slice_spacing_verified']:
        return 'deferred_unverified_inter_slice_spacing'
    if not verification['in_slice_depth_spacing_verified'] or not verification['in_slice_lateral_spacing_verified']:
        return 'deferred_unverified_in_slice_spacing'
    return 'deferred_unverified_spacing'


def _volume_bmo_probe_location(image_shape: tuple[int, int]) -> dict:
    center_y = int(image_shape[0] // 2)
    return {
        'start': {'x': 0, 'y': center_y},
        'end': {'x': int(image_shape[1] - 1), 'y': center_y},
    }


def _build_bmo_probe_scan(mask_2d: np.ndarray, image_shape: tuple[int, int]):
    bscan = OCTBScan(
        imagedata=np.zeros(image_shape, dtype=np.uint8),
        res_width_mm=HEIDELBERG_BSCAN_WIDTH_MM,
        res_height_mm=HEIDELBERG_BSCAN_HEIGHT_MM,
        rows_y=image_shape[0],
        columns_x=image_shape[1],
        laterality=HEIDELBERG_LATERALITY,
    )
    location = _volume_bmo_probe_location(image_shape)
    return OpticDiscRadialBScan(
        bscan=bscan,
        mask=mask_2d,
        startpoint=(location['start']['x'], location['start']['y']),
        endpoint=(location['end']['x'], location['end']['y']),
        res_y_enface=HEIDELBERG_ENFACE_RESOLUTION_MM,
        res_x_enface=HEIDELBERG_ENFACE_RESOLUTION_MM,
    )


def _extract_boundary_curves(rnfl_mask: np.ndarray) -> tuple[list[list[int]], list[list[int]]]:
    if not np.any(rnfl_mask):
        return [], []
    valid_columns = np.any(rnfl_mask, axis=0)
    x_indices = np.flatnonzero(valid_columns)
    top_indices = np.argmax(rnfl_mask, axis=0)[valid_columns]
    bottom_indices = (rnfl_mask.shape[0] - 1 - np.argmax(rnfl_mask[::-1], axis=0))[valid_columns]
    rnfl_top = [[int(x), int(y)] for x, y in zip(x_indices, top_indices)]
    rnfl_bottom = [[int(x), int(y)] for x, y in zip(x_indices, bottom_indices)]
    return rnfl_top, rnfl_bottom


def _extract_segmentation_geometry(mask_2d: np.ndarray, image_shape: tuple[int, int]) -> tuple[list[list[int]], dict | None]:
    rnfl_mask = compute_rnfl_mask_2d(mask_2d)
    ilm, _rnfl_bottom = _extract_boundary_curves(rnfl_mask)
    radial_scan = _build_bmo_probe_scan(mask_2d, image_shape)
    radial_scan.detect_bm_opening()
    if radial_scan.bmo_startpoint and radial_scan.bmo_endpoint:
        bmo_endpoints = {
            'left': [int(radial_scan.bmo_startpoint[0]), int(radial_scan.bmo_startpoint[1])],
            'right': [int(radial_scan.bmo_endpoint[0]), int(radial_scan.bmo_endpoint[1])],
        }
    else:
        bmo_endpoints = None
    return ilm, bmo_endpoints


def _extract_volume_geometry_slice(
    *,
    slice_case: VolumeSlice,
    preprocessing_item: dict,
    mask_2d: np.ndarray,
    original_image: np.ndarray,
    spacing_metadata: dict,
) -> dict:
    del original_image
    ilm_2d, bmo_2d = _extract_segmentation_geometry(mask_2d, slice_case.image_shape)
    bmo_3d_index = None
    bmo_3d_physical = None
    if bmo_2d is not None:
        bmo_3d_index = {
            'left': _native_index_point(bmo_2d['left'], slice_case.array_slice_index_0based),
            'right': _native_index_point(bmo_2d['right'], slice_case.array_slice_index_0based),
        }
        left_physical = _native_physical_point(bmo_2d['left'], slice_case.array_slice_index_0based, spacing_metadata)
        right_physical = _native_physical_point(bmo_2d['right'], slice_case.array_slice_index_0based, spacing_metadata)
        if left_physical is not None and right_physical is not None:
            bmo_3d_physical = {
                'left': left_physical,
                'right': right_physical,
            }

    ilm_3d_index = [_native_index_point(point, slice_case.array_slice_index_0based) for point in ilm_2d]
    ilm_3d_physical = [
        point_3d for point_3d in (
            _native_physical_point(point, slice_case.array_slice_index_0based, spacing_metadata)
            for point in ilm_2d
        )
        if point_3d is not None
    ]
    return {
        'slice_stem': slice_case.slice_stem,
        'filename': slice_case.filename,
        'source_slice_index_1based': int(slice_case.source_slice_index_1based),
        'array_slice_index_0based': int(slice_case.array_slice_index_0based),
        'processed_order': int(slice_case.processed_order),
        'image_shape': [int(slice_case.image_shape[0]), int(slice_case.image_shape[1])],
        'preprocessing': preprocessing_item,
        'bmo_2d_px': bmo_2d,
        'ilm_2d_px': ilm_2d,
        'bmo_3d_native_index': bmo_3d_index,
        'ilm_3d_native_index': ilm_3d_index,
        'bmo_3d_native_physical': bmo_3d_physical,
        'ilm_3d_native_physical': ilm_3d_physical if len(ilm_3d_physical) == len(ilm_2d) else None,
    }


def build_volume_geometry_artifact(
    *,
    case: VolumeGeometryCase,
    slice_results: list[dict],
    spacing_metadata: dict,
    manifest_case: ManifestCase | None,
    inference_runtime: dict,
    timings: dict,
) -> dict:
    bmo_point_set_3d_native_index = []
    ilm_point_cloud_3d_native_index = []
    bmo_point_set_3d_native_physical = []
    ilm_point_cloud_3d_native_physical = []
    for slice_result in slice_results:
        bmo_3d_index = slice_result.get('bmo_3d_native_index')
        if bmo_3d_index is not None:
            bmo_point_set_3d_native_index.extend([bmo_3d_index['left'], bmo_3d_index['right']])
        ilm_point_cloud_3d_native_index.extend(slice_result.get('ilm_3d_native_index', []))
        bmo_3d_physical = slice_result.get('bmo_3d_native_physical')
        if bmo_3d_physical is not None:
            bmo_point_set_3d_native_physical.extend([bmo_3d_physical['left'], bmo_3d_physical['right']])
        ilm_3d_physical = slice_result.get('ilm_3d_native_physical')
        if ilm_3d_physical is not None:
            ilm_point_cloud_3d_native_physical.extend(ilm_3d_physical)

    physical_3d_status = _physical_3d_status(spacing_metadata)
    return {
        'artifact_kind': 'volume_geometry_ready',
        'workflow_stage': 'stage1',
        'workflow_mode': '512_direct_geometry',
        'case_id': case.case_id,
        'case_key': case.case_key,
        'patient_name': case.patient_name,
        'patient_id': case.patient_id,
        'laterality': case.laterality,
        'diagnosis': case.diagnosis,
        'stage': case.stage,
        'sex_code': manifest_case.sex_code if manifest_case is not None else None,
        'age': manifest_case.age if manifest_case is not None else None,
        'cct': manifest_case.cct if manifest_case is not None else None,
        'signal_strength': manifest_case.signal_strength if manifest_case is not None else None,
        'ad': manifest_case.ad if manifest_case is not None else None,
        'axial_length': manifest_case.axial_length if manifest_case is not None else None,
        'md': manifest_case.md if manifest_case is not None else None,
        'psd': manifest_case.psd if manifest_case is not None else None,
        'vfi': manifest_case.vfi if manifest_case is not None else None,
        'source_excel': manifest_case.source_excel if manifest_case is not None else None,
        'source_excel_basename': manifest_case.source_excel_basename if manifest_case is not None else None,
        'source_row_index': manifest_case.source_row_index if manifest_case is not None else None,
        'input_kind': case.input_kind,
        'resolved_volume_path': str(case.resolved_volume_path),
        'resolved_volume_filename': case.resolved_volume_path.name,
        'disc_slice_start': case.disc_slice_start,
        'disc_slice_end': case.disc_slice_end,
        'array_slice_start': case.array_slice_start,
        'array_slice_end': case.array_slice_end,
        'source_volume_slice_count': case.source_volume_slice_count,
        'slice_count': len(slice_results),
        'image_width': int(case.image_shape[1]),
        'image_height': int(case.image_shape[0]),
        'coordinate_system': _volume_coordinate_system(),
        'spacing_metadata': spacing_metadata,
        'physical_3d_status': physical_3d_status,
        'timings': timings,
        'inference_runtime': inference_runtime,
        'slices': slice_results,
        'bmo_point_set_3d_native_index': bmo_point_set_3d_native_index,
        'ilm_point_cloud_3d_native_index': ilm_point_cloud_3d_native_index,
        'bmo_point_set_3d_native_physical': (
            bmo_point_set_3d_native_physical if physical_3d_status == 'verified_native_spacing_ready' else None
        ),
        'ilm_point_cloud_3d_native_physical': (
            ilm_point_cloud_3d_native_physical if physical_3d_status == 'verified_native_spacing_ready' else None
        ),
        'provenance': {
            'input_root': str(case.input_root),
            'resolved_volume_path_debug': str(case.resolved_volume_path),
            'generated_at': now_timestamp(),
        },
    }
