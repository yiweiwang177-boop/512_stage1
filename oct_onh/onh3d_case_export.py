from __future__ import annotations

from pathlib import Path

import numpy as np

from oct_onh.workflow_contract import now_timestamp, read_json, relative_path, write_json


ONH3D_CASE_SCHEMA_VERSION = 1
ONH3D_CASE_ALGORITHM_VERSION = 'stage1_onh3d_case_v1'
ONH3D_CASE_GEOMETRY_MODEL = 'aligned_bmo_ring_and_resampled_ilm_strip_surface_v1'
_PHYSICAL_POINT_FIELDS = ('in_slice_lateral_mm', 'in_slice_depth_mm', 'inter_slice_mm')


class Onh3dCaseExportError(RuntimeError):
    pass


def derive_onh3d_case_artifact(
    *,
    ready_artifact_path: Path,
    aligned_artifact_path: Path,
    onh3d_case_path: Path,
) -> dict:
    ready_artifact = read_json(ready_artifact_path)
    aligned_artifact = read_json(aligned_artifact_path)
    onh3d_case = build_onh3d_case_artifact(
        ready_artifact=ready_artifact,
        aligned_artifact=aligned_artifact,
        ready_artifact_path=ready_artifact_path,
        aligned_artifact_path=aligned_artifact_path,
        onh3d_case_path=onh3d_case_path,
    )
    write_json(onh3d_case_path, onh3d_case, compact=False)
    return onh3d_case


def build_onh3d_case_artifact(
    *,
    ready_artifact: dict,
    aligned_artifact: dict,
    ready_artifact_path: Path,
    aligned_artifact_path: Path,
    onh3d_case_path: Path,
) -> dict:
    artifact_dir = onh3d_case_path.parent
    base_payload = {
        'artifact_kind': 'onh3d_case',
        'schema_version': ONH3D_CASE_SCHEMA_VERSION,
        'case_id': ready_artifact.get('case_id'),
        'patient_id': ready_artifact.get('patient_id'),
        'laterality': ready_artifact.get('laterality'),
        'axial_length': ready_artifact.get('axial_length'),
        'algorithm_version': ONH3D_CASE_ALGORITHM_VERSION,
        'geometry_model': ONH3D_CASE_GEOMETRY_MODEL,
        'world_unit': 'mm',
        'qc_meta': {
            'render_space': aligned_artifact.get('render_space'),
            'views': aligned_artifact.get('qc_views'),
        },
        'source_meta': {
            'volume_geometry_ready': relative_path(artifact_dir, ready_artifact_path),
            'volume_geometry_aligned': relative_path(artifact_dir, aligned_artifact_path),
            'source_ready_generated_at': ready_artifact.get('provenance', {}).get('generated_at'),
            'source_aligned_generated_at': aligned_artifact.get('provenance', {}).get('generated_at'),
            'slice_count': ready_artifact.get('slice_count'),
        },
        'notes': [],
        'defaults_applied': [],
        'provenance': {
            'generated_at': now_timestamp(),
        },
    }

    physical_alignment = aligned_artifact.get('native_physical_alignment') or {}
    if not physical_alignment.get('available'):
        return {
            **base_payload,
            'export_status': 'unavailable_unverified_physical_spacing',
            'voxel_spacing_mm_xyz': None,
            'voxel_spacing_axis_order_xyz': ['in_slice_lateral', 'in_slice_depth', 'inter_slice'],
            'voxel_to_world': None,
            'bmo_ring_3d': None,
            'ilm_surface': None,
            'bmo_plane': None,
            'sector_reference': None,
            'notes': [
                'Canonical ONH3D geometry export requires aligned native physical coordinates in millimeters.',
                'The current case did not have verified physical spacing, so Stage3-ready geometry primitives were not emitted.',
            ],
        }

    voxel_spacing = _voxel_spacing_mm_xyz(ready_artifact)
    transform = _physical_alignment_transform(aligned_artifact)
    bmo_ring = _build_bmo_ring(aligned_artifact)
    ilm_surface = _build_ilm_surface(ready_artifact, transform)
    bmo_plane = _build_bmo_plane()
    sector_reference = _build_sector_reference()
    defaults_applied = [
        'bmo_ring_ordered_by_polar_angle_in_aligned_bmo_plane',
        'bmo_ring_closed_by_repeating_first_vertex',
        (
            'ilm_surface_v1_resamples_each_slice_polyline_to_a_common_point_count_before_building_a_strip_mesh'
        ),
        'sector_reference_uses_aligned_bmo_plane_x_axis_as_angle_zero',
    ]
    notes = [
        'World coordinates are aligned BMO-frame millimeters derived from the aligned native physical transform.',
        'ILM surface v1 is a strip mesh reconstructed from per-slice ILM polylines, not a globally optimized surface fit.',
        'BMO ring v1 is a closed polygon through aligned BMO samples ordered by polar angle in the aligned BMO plane.',
    ]
    return {
        **base_payload,
        'export_status': 'complete',
        'voxel_spacing_mm_xyz': voxel_spacing,
        'voxel_spacing_axis_order_xyz': ['in_slice_lateral', 'in_slice_depth', 'inter_slice'],
        'voxel_to_world': _voxel_to_world_payload(transform, voxel_spacing),
        'bmo_ring_3d': bmo_ring,
        'ilm_surface': ilm_surface,
        'bmo_plane': bmo_plane,
        'sector_reference': sector_reference,
        'defaults_applied': defaults_applied,
        'notes': notes,
    }


def _voxel_spacing_mm_xyz(ready_artifact: dict) -> list[float]:
    interpreted = ready_artifact['spacing_metadata']['interpreted_spacing']
    lateral = interpreted['in_slice_lateral_spacing']['value']
    depth = interpreted['in_slice_depth_spacing']['value']
    inter_slice = interpreted['inter_slice_spacing']['value']
    if lateral is None or depth is None or inter_slice is None:
        raise Onh3dCaseExportError('Cannot export ONH3D case without verified voxel spacing in millimeters.')
    return [float(lateral), float(depth), float(inter_slice)]


def _physical_alignment_transform(aligned_artifact: dict) -> dict:
    alignment = aligned_artifact['native_physical_alignment']
    rigid = alignment['rigid_transform']
    mirror = _vector_to_array(alignment['laterality_normalization']['mirror_multiplier'])
    centroid = _point_dict_to_array(alignment['bmo_centroid_native'])
    rotation = np.asarray(rigid['rotation_matrix_native_to_aligned'], dtype=float)
    return {
        'mirror_multiplier': mirror,
        'centroid_mm': centroid,
        'rotation_native_to_world': rotation,
    }


def _build_bmo_ring(aligned_artifact: dict) -> dict:
    points = np.asarray([
        [point['in_slice_lateral'], point['in_slice_depth'], point['inter_slice']]
        for point in aligned_artifact['aligned_bmo_points_physical']
    ], dtype=float)
    if points.shape[0] < 3:
        raise Onh3dCaseExportError(f'Need at least 3 aligned BMO samples to build a ring, got {points.shape[0]}.')
    in_plane = points[:, [0, 2]]
    center = np.mean(in_plane, axis=0)
    angles = np.arctan2(in_plane[:, 1] - center[1], in_plane[:, 0] - center[0])
    order = np.argsort(angles)
    ordered_points = points[order]
    closed_points = np.vstack([ordered_points, ordered_points[0]])
    return {
        'world_frame': 'aligned_bmo_frame_mm',
        'closed': True,
        'order_rule': (
            'BMO samples are projected into the aligned BMO plane and ordered by increasing polar angle around '
            'the aligned BMO-plane origin using (in_slice_lateral, inter_slice).'
        ),
        'ordering_axis_pair': ['in_slice_lateral', 'inter_slice'],
        'equal_arclength_sampling_ready': True,
        'sample_count_open': int(ordered_points.shape[0]),
        'sample_count_closed': int(closed_points.shape[0]),
        'vertices_3d': [[float(value) for value in point] for point in closed_points],
    }


def _build_ilm_surface(ready_artifact: dict, transform: dict) -> dict:
    aligned_polylines = []
    source_slice_indices = []
    for slice_payload in ready_artifact.get('slices', []):
        ilm_points = slice_payload.get('ilm_3d_native_physical')
        if ilm_points is None or len(ilm_points) < 2:
            continue
        native_polyline = np.asarray([
            [float(point[_PHYSICAL_POINT_FIELDS[0]]), float(point[_PHYSICAL_POINT_FIELDS[1]]), float(point[_PHYSICAL_POINT_FIELDS[2]])]
            for point in ilm_points
        ], dtype=float)
        aligned_polyline = _apply_physical_alignment(native_polyline, transform)
        aligned_polylines.append(aligned_polyline)
        source_slice_indices.append(int(slice_payload['array_slice_index_0based']))
    if len(aligned_polylines) < 2:
        raise Onh3dCaseExportError('Need ILM polylines from at least 2 slices to build a v1 ILM surface.')

    common_point_count = min(polyline.shape[0] for polyline in aligned_polylines)
    if common_point_count < 2:
        raise Onh3dCaseExportError(
            f'Need at least 2 samples per ILM slice polyline to build a v1 surface, got {common_point_count}.'
        )

    resampled_polylines = [
        _resample_polyline(polyline, common_point_count)
        for polyline in aligned_polylines
    ]
    vertices = np.vstack(resampled_polylines)
    faces = []
    row_count = len(resampled_polylines)
    col_count = common_point_count
    for row_index in range(row_count - 1):
        base = row_index * col_count
        next_base = (row_index + 1) * col_count
        for col_index in range(col_count - 1):
            current = base + col_index
            current_next = current + 1
            below = next_base + col_index
            below_next = below + 1
            faces.append([int(current), int(below), int(current_next)])
            faces.append([int(current_next), int(below), int(below_next)])
    return {
        'world_frame': 'aligned_bmo_frame_mm',
        'construction_method': (
            'v1 strip mesh from per-slice ILM polylines: transform each native physical slice polyline into the '
            'aligned BMO frame, resample every slice to a common point count, and triangulate between adjacent slices.'
        ),
        'limitations': [
            'This is a local strip-surface reconstruction, not a globally regularized surface fit.',
            'Resampling may smooth fine local variation when slice polylines have uneven point densities.',
        ],
        'slice_count': int(row_count),
        'source_slice_indices_0based': source_slice_indices,
        'resampled_points_per_slice': int(common_point_count),
        'vertices_3d': [[float(value) for value in point] for point in vertices],
        'faces': faces,
    }


def _build_bmo_plane() -> dict:
    return {
        'world_frame': 'aligned_bmo_frame_mm',
        'origin_3d': [0.0, 0.0, 0.0],
        'normal_3d': [0.0, 1.0, 0.0],
        'x_axis_3d': [1.0, 0.0, 0.0],
        'y_axis_3d': [0.0, 0.0, 1.0],
    }


def _build_sector_reference() -> dict:
    return {
        'world_frame': 'aligned_bmo_frame_mm',
        'angle_zero_axis_3d': [1.0, 0.0, 0.0],
        'clockwise_positive': False,
        'source': 'default_aligned_bmo_plane_sector_reference_v1',
    }


def _voxel_to_world_payload(transform: dict, voxel_spacing: list[float]) -> dict:
    spacing_matrix = np.diag(voxel_spacing)
    mirror_matrix = np.diag(transform['mirror_multiplier'])
    rotation = transform['rotation_native_to_world']
    linear = rotation @ mirror_matrix @ spacing_matrix
    translation = -rotation @ transform['centroid_mm']
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = linear
    matrix[:3, 3] = translation
    return {
        'input_axis_order': ['in_slice_lateral_px', 'in_slice_depth_px', 'inter_slice_index_0based'],
        'output_axis_order': ['x_mm', 'y_mm', 'z_mm'],
        'output_world_frame': 'aligned_bmo_frame_mm',
        'matrix_4x4': [[float(value) for value in row] for row in matrix],
        'matrix_convention': (
            'Column-vector affine transform. Multiply [in_slice_lateral_px, in_slice_depth_px, inter_slice_index_0based, 1]^T '
            'to obtain aligned BMO-frame millimeter coordinates.'
        ),
    }


def _apply_physical_alignment(points: np.ndarray, transform: dict) -> np.ndarray:
    working = points * transform['mirror_multiplier']
    centered = working - transform['centroid_mm']
    return centered @ transform['rotation_native_to_world'].T


def _resample_polyline(polyline: np.ndarray, sample_count: int) -> np.ndarray:
    if polyline.shape[0] == sample_count:
        return polyline.copy()
    segment_lengths = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = float(cumulative[-1])
    if total_length == 0.0:
        return np.repeat(polyline[:1], sample_count, axis=0)
    targets = np.linspace(0.0, total_length, sample_count)
    resampled = []
    for target in targets:
        upper_index = int(np.searchsorted(cumulative, target, side='right'))
        if upper_index <= 1:
            resampled.append(polyline[0])
            continue
        if upper_index >= len(cumulative):
            resampled.append(polyline[-1])
            continue
        lower_index = upper_index - 1
        lower_distance = cumulative[lower_index]
        upper_distance = cumulative[upper_index]
        if upper_distance == lower_distance:
            resampled.append(polyline[lower_index])
            continue
        weight = (target - lower_distance) / (upper_distance - lower_distance)
        resampled.append((1.0 - weight) * polyline[lower_index] + weight * polyline[upper_index])
    return np.asarray(resampled, dtype=float)


def _point_dict_to_array(point: dict) -> np.ndarray:
    return np.asarray([
        float(point[_PHYSICAL_POINT_FIELDS[0]]),
        float(point[_PHYSICAL_POINT_FIELDS[1]]),
        float(point[_PHYSICAL_POINT_FIELDS[2]]),
    ], dtype=float)


def _vector_to_array(vector_payload: dict) -> np.ndarray:
    return np.asarray([
        float(vector_payload['in_slice_lateral']),
        float(vector_payload['in_slice_depth']),
        float(vector_payload['inter_slice']),
    ], dtype=float)
