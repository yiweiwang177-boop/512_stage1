from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from oct_onh.workflow_contract import now_timestamp, read_json, relative_path, write_json


matplotlib.use('Agg')
from matplotlib import pyplot as plt  # noqa: E402


class VolumeAlignmentError(RuntimeError):
    pass


_AXIS_ORDER = ['in_slice_lateral', 'in_slice_depth', 'inter_slice']
_POINT_FIELDS_BY_SPACE = {
    'native_index': ('in_slice_lateral_px', 'in_slice_depth_px', 'inter_slice_index_0based'),
    'native_physical': ('in_slice_lateral_mm', 'in_slice_depth_mm', 'inter_slice_mm'),
}
_NATIVE_BASIS = {
    'in_slice_lateral': np.asarray([1.0, 0.0, 0.0], dtype=float),
    'in_slice_depth': np.asarray([0.0, 1.0, 0.0], dtype=float),
    'inter_slice': np.asarray([0.0, 0.0, 1.0], dtype=float),
}
_QC_VIEW_SPECS = {
    'top': {'elev': 90.0, 'azim': -90.0},
    'oblique': {'elev': 28.0, 'azim': -52.0},
    'side': {'elev': 0.0, 'azim': 0.0},
}


def derive_aligned_geometry_artifact(
    *,
    ready_artifact_path: Path,
    aligned_artifact_path: Path,
    qc_paths: dict[str, Path],
) -> dict:
    ready_artifact = read_json(ready_artifact_path)
    aligned_artifact = build_aligned_geometry_artifact(
        ready_artifact=ready_artifact,
        ready_artifact_path=ready_artifact_path,
        aligned_artifact_path=aligned_artifact_path,
        qc_paths=qc_paths,
    )
    write_json(aligned_artifact_path, aligned_artifact, compact=False)
    return aligned_artifact


def build_aligned_geometry_artifact(
    *,
    ready_artifact: dict,
    ready_artifact_path: Path,
    aligned_artifact_path: Path,
    qc_paths: dict[str, Path],
) -> dict:
    if ready_artifact.get('artifact_kind') != 'volume_geometry_ready':
        raise VolumeAlignmentError(
            f'Alignment expects artifact_kind=volume_geometry_ready, got {ready_artifact.get("artifact_kind")!r}.'
        )

    laterality = _normalize_laterality(ready_artifact.get('laterality'))
    index_alignment = _fit_alignment_space(
        ready_artifact=ready_artifact,
        space_name='native_index',
        laterality=laterality,
    )

    physical_status = ready_artifact.get('physical_3d_status')
    if physical_status == 'verified_native_spacing_ready':
        physical_alignment = _fit_alignment_space(
            ready_artifact=ready_artifact,
            space_name='native_physical',
            laterality=laterality,
        )
    else:
        physical_alignment = {
            'space_name': 'native_physical',
            'available': False,
            'status': 'skipped_unverified_spacing',
            'status_detail': (
                'Aligned native physical coordinates were skipped because verified inter-slice '
                'and in-slice spacing was not available in volume_geometry_ready.json.'
            ),
        }

    render_space = 'aligned_native_physical' if physical_alignment.get('available') else 'aligned_native_index'
    qc_space_key = 'native_physical' if physical_alignment.get('available') else 'native_index'
    qc_source = physical_alignment if physical_alignment.get('available') else index_alignment
    _write_qc_views(qc_source=qc_source, qc_paths=qc_paths, render_space=render_space)

    artifact_dir = aligned_artifact_path.parent
    qc_views = {
        view_name: {
            'path': relative_path(artifact_dir, path),
            'view_name': view_name,
        }
        for view_name, path in qc_paths.items()
    }
    alignment_flags = {
        'aligned_index_space_available': True,
        'aligned_physical_space_available': bool(physical_alignment.get('available')),
        'laterality_mirror_applied': laterality == 'L',
    }

    return {
        'artifact_kind': 'volume_geometry_aligned',
        'workflow_stage': ready_artifact.get('workflow_stage'),
        'workflow_mode': ready_artifact.get('workflow_mode'),
        'case_id': ready_artifact.get('case_id'),
        'case_key': ready_artifact.get('case_key'),
        'patient_name': ready_artifact.get('patient_name'),
        'patient_id': ready_artifact.get('patient_id'),
        'laterality': ready_artifact.get('laterality'),
        'diagnosis': ready_artifact.get('diagnosis'),
        'stage': ready_artifact.get('stage'),
        'source_artifact': relative_path(artifact_dir, ready_artifact_path),
        'coordinate_system': _aligned_coordinate_system(ready_artifact.get('coordinate_system')),
        'spacing_metadata': ready_artifact.get('spacing_metadata'),
        'fitting_status': (
            'aligned_index_and_physical' if physical_alignment.get('available') else 'aligned_index_only'
        ),
        'render_space': render_space,
        'alignment_flags': alignment_flags,
        'bmo_centroid_native_index': index_alignment['bmo_centroid_native'],
        'bmo_centroid_native_physical': (
            physical_alignment['bmo_centroid_native'] if physical_alignment.get('available') else None
        ),
        'bmo_best_fit_plane_normal_native_index': index_alignment['bmo_best_fit_plane_normal_native'],
        'bmo_best_fit_plane_normal_native_physical': (
            physical_alignment['bmo_best_fit_plane_normal_native'] if physical_alignment.get('available') else None
        ),
        'native_index_alignment': index_alignment,
        'native_physical_alignment': physical_alignment,
        'aligned_bmo_points_index': index_alignment['aligned_bmo_points'],
        'aligned_ilm_points_index': index_alignment['aligned_ilm_points'],
        'aligned_bmo_points_physical': (
            physical_alignment['aligned_bmo_points'] if physical_alignment.get('available') else None
        ),
        'aligned_ilm_points_physical': (
            physical_alignment['aligned_ilm_points'] if physical_alignment.get('available') else None
        ),
        'qc_views': qc_views,
        'provenance': {
            'source_artifact_kind': ready_artifact.get('artifact_kind'),
            'source_ready_generated_at': ready_artifact.get('provenance', {}).get('generated_at'),
            'generated_at': now_timestamp(),
        },
    }


def _fit_alignment_space(*, ready_artifact: dict, space_name: str, laterality: str) -> dict:
    bmo_points = _extract_points(ready_artifact, space_name, kind='bmo')
    ilm_points = _extract_points(ready_artifact, space_name, kind='ilm')
    if bmo_points.shape[0] < 3:
        raise VolumeAlignmentError(
            f'Need at least 3 BMO points to fit {space_name}, got {bmo_points.shape[0]}.'
        )
    if ilm_points.shape[0] == 0:
        raise VolumeAlignmentError(f'Need at least 1 ILM point to align {space_name}.')

    mirror_multiplier = _mirror_multiplier(laterality)
    bmo_working = bmo_points * mirror_multiplier
    ilm_working = ilm_points * mirror_multiplier

    centroid = np.mean(bmo_working, axis=0)
    normal = _fit_plane_normal(bmo_working, centroid)
    oriented_normal, normal_orientation_rule = _orient_plane_normal(normal, centroid, ilm_working)
    aligned_basis, in_plane_rule = _aligned_basis(oriented_normal)
    rotation_native_to_aligned = aligned_basis

    centered_bmo = bmo_working - centroid
    centered_ilm = ilm_working - centroid
    aligned_bmo = centered_bmo @ rotation_native_to_aligned.T
    aligned_ilm = centered_ilm @ rotation_native_to_aligned.T

    field_names = _POINT_FIELDS_BY_SPACE[space_name]
    units = 'mm' if space_name == 'native_physical' else 'native_index_units'
    return {
        'space_name': space_name,
        'available': True,
        'status': 'aligned',
        'status_detail': (
            'Alignment used laterality-normalized scanner-native coordinates, translated the BMO centroid to the origin, '
            'and rotated the BMO best-fit plane onto the aligned lateral/inter-slice plane.'
        ),
        'point_counts': {
            'bmo': int(bmo_points.shape[0]),
            'ilm': int(ilm_points.shape[0]),
        },
        'native_point_fields': list(field_names),
        'laterality_normalization': {
            'laterality': laterality,
            'applied': laterality == 'L',
            'rule': (
                'Left-eye fitting mirrors only in_slice_lateral. Right-eye fitting applies no mirror. '
                'in_slice_depth and inter_slice are never mirrored.'
            ),
            'mirror_multiplier': _vector_payload(mirror_multiplier),
        },
        'bmo_centroid_native': _native_point_payload(centroid, field_names),
        'bmo_best_fit_plane_normal_native': _vector_payload(oriented_normal),
        'normal_orientation_rule': normal_orientation_rule,
        'rigid_transform': {
            'input_space': f'scanner_native_{space_name}_laterality_normalized',
            'translation_subtract_centroid': _native_point_payload(centroid, field_names),
            'rotation_matrix_native_to_aligned': [
                [float(value) for value in row]
                for row in rotation_native_to_aligned
            ],
            'aligned_basis_vectors_in_native_space': {
                axis_name: _vector_payload(rotation_native_to_aligned[index])
                for index, axis_name in enumerate(_AXIS_ORDER)
            },
            'in_plane_orientation_rule': in_plane_rule,
            'canonical_reference_plane': (
                'The aligned BMO reference plane is the aligned in_slice_lateral/inter_slice plane with '
                'aligned in_slice_depth = 0 at the BMO centroid.'
            ),
            'transform_order': [
                'apply_laterality_normalization_if_left_eye',
                'subtract_bmo_centroid',
                'apply_rotation_matrix_native_to_aligned',
            ],
        },
        'aligned_units': units,
        'aligned_bmo_points': [_aligned_point_payload(point) for point in aligned_bmo],
        'aligned_ilm_points': [_aligned_point_payload(point) for point in aligned_ilm],
    }


def _extract_points(ready_artifact: dict, space_name: str, *, kind: str) -> np.ndarray:
    field_name = {
        ('native_index', 'bmo'): 'bmo_point_set_3d_native_index',
        ('native_index', 'ilm'): 'ilm_point_cloud_3d_native_index',
        ('native_physical', 'bmo'): 'bmo_point_set_3d_native_physical',
        ('native_physical', 'ilm'): 'ilm_point_cloud_3d_native_physical',
    }[(space_name, kind)]
    payload = ready_artifact.get(field_name)
    if payload is None:
        if space_name == 'native_physical':
            raise VolumeAlignmentError(
                f'{field_name} is missing even though physical alignment was requested from a verified ready artifact.'
            )
        return np.zeros((0, 3), dtype=float)
    field_names = _POINT_FIELDS_BY_SPACE[space_name]
    points = [
        [float(point[field_names[0]]), float(point[field_names[1]]), float(point[field_names[2]])]
        for point in payload
    ]
    return np.asarray(points, dtype=float)


def _fit_plane_normal(points: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    centered = points - centroid
    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    if singular_values.shape[0] < 2:
        raise VolumeAlignmentError('BMO plane fitting failed because the centered point cloud rank is too small.')
    normal = vh[-1]
    normal_norm = np.linalg.norm(normal)
    if normal_norm == 0.0:
        raise VolumeAlignmentError('BMO plane fitting produced a zero normal vector.')
    return normal / normal_norm


def _orient_plane_normal(
    normal: np.ndarray,
    centroid: np.ndarray,
    ilm_points: np.ndarray,
) -> tuple[np.ndarray, str]:
    signed_distances = (ilm_points - centroid) @ normal
    positive_fraction = float(np.mean(signed_distances > 0.0))
    negative_fraction = float(np.mean(signed_distances < 0.0))
    robust_threshold = 0.60
    if positive_fraction >= robust_threshold:
        return normal, (
            'Selected the plane normal orientation that leaves the majority of ILM points on the positive side '
            f'({positive_fraction:.3f} positive fraction).'
        )
    if negative_fraction >= robust_threshold:
        return -normal, (
            'Flipped the plane normal orientation so the majority of ILM points lie on the positive side '
            f'({negative_fraction:.3f} negative fraction before flip).'
        )
    fallback_basis = _NATIVE_BASIS['in_slice_depth']
    if float(np.dot(normal, fallback_basis)) >= 0.0:
        return normal, (
            'ILM sidedness was not robustly separable; kept the deterministic fallback orientation with a '
            'non-negative dot product against native in_slice_depth.'
        )
    return -normal, (
        'ILM sidedness was not robustly separable; flipped the normal to satisfy the deterministic fallback '
        'orientation with a non-negative dot product against native in_slice_depth.'
    )


def _aligned_basis(normal: np.ndarray) -> tuple[np.ndarray, str]:
    aligned_depth = _normalize_vector(normal)
    projected_inter_slice = _project_onto_plane(_NATIVE_BASIS['inter_slice'], aligned_depth)
    if np.linalg.norm(projected_inter_slice) > 1e-8:
        base_inter_slice = _normalize_vector(projected_inter_slice)
        in_plane_rule = 'Aligned inter_slice comes from the projection of native inter_slice onto the BMO plane.'
    else:
        projected_lateral = _project_onto_plane(_NATIVE_BASIS['in_slice_lateral'], aligned_depth)
        if np.linalg.norm(projected_lateral) <= 1e-8:
            raise VolumeAlignmentError(
                'Cannot derive a stable in-plane axis because both inter_slice and in_slice_lateral projections '
                'are degenerate with the fitted BMO plane normal.'
            )
        base_inter_slice = _normalize_vector(projected_lateral)
        in_plane_rule = (
            'Native inter_slice projection was degenerate, so aligned inter_slice uses the projection of native '
            'in_slice_lateral onto the BMO plane.'
        )
    aligned_lateral = _normalize_vector(np.cross(aligned_depth, base_inter_slice))
    aligned_inter_slice = _normalize_vector(np.cross(aligned_lateral, aligned_depth))
    return np.vstack([aligned_lateral, aligned_depth, aligned_inter_slice]), in_plane_rule


def _project_onto_plane(vector: np.ndarray, plane_normal: np.ndarray) -> np.ndarray:
    return vector - np.dot(vector, plane_normal) * plane_normal


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise VolumeAlignmentError('Encountered a zero-length vector while building the aligned basis.')
    return vector / norm


def _write_qc_views(*, qc_source: dict, qc_paths: dict[str, Path], render_space: str) -> None:
    bmo_points = np.asarray([
        [point['in_slice_lateral'], point['in_slice_depth'], point['inter_slice']]
        for point in qc_source['aligned_bmo_points']
    ], dtype=float)
    ilm_points = np.asarray([
        [point['in_slice_lateral'], point['in_slice_depth'], point['inter_slice']]
        for point in qc_source['aligned_ilm_points']
    ], dtype=float)
    for view_name, path in qc_paths.items():
        _render_qc_view(
            bmo_points=bmo_points,
            ilm_points=ilm_points,
            output_path=path,
            view_name=view_name,
            render_space=render_space,
        )


def _render_qc_view(
    *,
    bmo_points: np.ndarray,
    ilm_points: np.ndarray,
    output_path: Path,
    view_name: str,
    render_space: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    view_spec = _QC_VIEW_SPECS[view_name]
    figure = plt.figure(figsize=(6.0, 6.0))
    axis = figure.add_subplot(111, projection='3d')
    axis.scatter(
        ilm_points[:, 0],
        ilm_points[:, 1],
        ilm_points[:, 2],
        s=8,
        c='#1f77b4',
        alpha=0.30,
        label='ILM',
        depthshade=False,
    )
    axis.scatter(
        bmo_points[:, 0],
        bmo_points[:, 1],
        bmo_points[:, 2],
        s=28,
        c='#d62728',
        alpha=0.95,
        label='BMO',
        depthshade=False,
    )
    axis.set_xlabel('aligned in_slice_lateral')
    axis.set_ylabel('aligned in_slice_depth')
    axis.set_zlabel('aligned inter_slice')
    axis.set_title(f'{view_name} ({render_space})')
    axis.view_init(elev=view_spec['elev'], azim=view_spec['azim'])
    axis.legend(loc='upper right')
    axis.grid(False)
    _set_equal_3d_limits(axis, np.vstack([bmo_points, ilm_points]))
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _set_equal_3d_limits(axis, points: np.ndarray) -> None:
    min_corner = np.min(points, axis=0)
    max_corner = np.max(points, axis=0)
    center = (min_corner + max_corner) / 2.0
    half_range = float(np.max(max_corner - min_corner) / 2.0)
    if half_range == 0.0:
        half_range = 1.0
    axis.set_xlim(center[0] - half_range, center[0] + half_range)
    axis.set_ylim(center[1] - half_range, center[1] + half_range)
    axis.set_zlim(center[2] - half_range, center[2] + half_range)


def _aligned_coordinate_system(source_coordinate_system: dict | None) -> dict:
    return {
        'source_native_coordinate_system': source_coordinate_system,
        'source_of_truth_axis_names': {
            'axis_0': 'in_slice_lateral',
            'axis_1': 'in_slice_depth',
            'axis_2': 'inter_slice',
        },
        'laterality_normalization_rule': {
            'right_eye': 'no_mirror',
            'left_eye': 'mirror_in_slice_lateral_only',
            'in_slice_depth': 'never_mirrored',
            'inter_slice': 'never_mirrored',
        },
        'aligned_frame': {
            'origin': 'bmo_centroid',
            'reference_plane': 'bmo_best_fit_plane',
            'axis_order': _AXIS_ORDER,
            'axis_definition': {
                'in_slice_lateral': 'Aligned in-plane axis completing a right-handed basis after fixing aligned inter_slice.',
                'in_slice_depth': 'Aligned BMO plane normal chosen so ILM lies predominantly on the positive side when robustly determinable.',
                'inter_slice': 'Aligned in-plane axis from the projection of native inter_slice onto the BMO plane, with native in_slice_lateral fallback.',
            },
        },
    }


def _native_point_payload(vector: np.ndarray, field_names: tuple[str, str, str]) -> dict:
    return {
        field_names[0]: float(vector[0]),
        field_names[1]: float(vector[1]),
        field_names[2]: float(vector[2]),
    }


def _aligned_point_payload(vector: np.ndarray) -> dict:
    return {
        'in_slice_lateral': float(vector[0]),
        'in_slice_depth': float(vector[1]),
        'inter_slice': float(vector[2]),
    }


def _vector_payload(vector: np.ndarray) -> dict:
    return {
        'in_slice_lateral': float(vector[0]),
        'in_slice_depth': float(vector[1]),
        'inter_slice': float(vector[2]),
    }


def _normalize_laterality(laterality: str | None) -> str:
    normalized = (laterality or '').strip().upper()
    if normalized.startswith('L'):
        return 'L'
    return 'R'


def _mirror_multiplier(laterality: str) -> np.ndarray:
    if laterality == 'L':
        return np.asarray([-1.0, 1.0, 1.0], dtype=float)
    return np.asarray([1.0, 1.0, 1.0], dtype=float)
