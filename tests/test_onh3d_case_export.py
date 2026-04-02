import unittest
import uuid
from pathlib import Path

from oct_onh.onh3d_case_export import derive_onh3d_case_artifact
from oct_onh.workflow_contract import write_json


class Onh3dCaseExportTests(unittest.TestCase):
    def test_onh3d_case_contains_ring_surface_scale_and_reference(self):
        root = self._tmp_root()
        ready_path = root / 'volume_geometry_ready.json'
        aligned_path = root / 'volume_geometry_aligned.json'
        onh3d_path = root / 'onh3d_case.json'
        write_json(ready_path, self._ready_artifact(), compact=False)
        write_json(aligned_path, self._aligned_artifact(), compact=False)

        artifact = derive_onh3d_case_artifact(
            ready_artifact_path=ready_path,
            aligned_artifact_path=aligned_path,
            onh3d_case_path=onh3d_path,
        )

        self.assertEqual(artifact['artifact_kind'], 'onh3d_case')
        self.assertEqual(artifact['export_status'], 'complete')
        self.assertEqual(artifact['world_unit'], 'mm')
        self.assertEqual(artifact['voxel_spacing_axis_order_xyz'], ['in_slice_lateral', 'in_slice_depth', 'inter_slice'])
        self.assertEqual(artifact['voxel_spacing_mm_xyz'], [0.03, 0.01, 0.2])
        self.assertIn('matrix_4x4', artifact['voxel_to_world'])
        ring = artifact['bmo_ring_3d']
        self.assertTrue(ring['closed'])
        self.assertGreaterEqual(ring['sample_count_open'], 4)
        self.assertEqual(ring['vertices_3d'][0], ring['vertices_3d'][-1])
        surface = artifact['ilm_surface']
        self.assertIn('vertices_3d', surface)
        self.assertIn('faces', surface)
        self.assertGreaterEqual(len(surface['vertices_3d']), 6)
        self.assertGreaterEqual(len(surface['faces']), 4)
        self.assertEqual(artifact['bmo_plane']['origin_3d'], [0.0, 0.0, 0.0])
        self.assertEqual(artifact['sector_reference']['angle_zero_axis_3d'], [1.0, 0.0, 0.0])

    def test_onh3d_case_marks_export_unavailable_without_physical_alignment(self):
        root = self._tmp_root()
        ready_path = root / 'volume_geometry_ready.json'
        aligned_path = root / 'volume_geometry_aligned.json'
        onh3d_path = root / 'onh3d_case.json'
        ready = self._ready_artifact()
        aligned = self._aligned_artifact()
        aligned['native_physical_alignment'] = {
            'available': False,
            'status': 'skipped_unverified_spacing',
        }
        aligned['render_space'] = 'aligned_native_index'
        write_json(ready_path, ready, compact=False)
        write_json(aligned_path, aligned, compact=False)

        artifact = derive_onh3d_case_artifact(
            ready_artifact_path=ready_path,
            aligned_artifact_path=aligned_path,
            onh3d_case_path=onh3d_path,
        )

        self.assertEqual(artifact['export_status'], 'unavailable_unverified_physical_spacing')
        self.assertIsNone(artifact['bmo_ring_3d'])
        self.assertIsNone(artifact['ilm_surface'])

    @staticmethod
    def _ready_artifact() -> dict:
        slices = []
        ilm_polylines = [
            [[0.0, 0.03], [1.0, 0.04], [2.0, 0.05]],
            [[0.0, 0.23], [1.0, 0.24], [2.0, 0.25]],
            [[0.0, 0.43], [1.0, 0.44], [2.0, 0.45]],
        ]
        for slice_index, ilm_points in enumerate(ilm_polylines):
            slices.append({
                'array_slice_index_0based': slice_index,
                'ilm_3d_native_physical': [
                    {
                        'in_slice_lateral_mm': float(lateral),
                        'in_slice_depth_mm': float(depth),
                        'inter_slice_mm': 0.2 * slice_index,
                    }
                    for lateral, depth in ilm_points
                ],
            })
        return {
            'artifact_kind': 'volume_geometry_ready',
            'case_id': 'CaseAlpha',
            'patient_id': 'PatientAlpha',
            'laterality': 'R',
            'axial_length': 24.3,
            'slice_count': 3,
            'spacing_metadata': {
                'interpreted_spacing': {
                    'in_slice_lateral_spacing': {'value': 0.03},
                    'in_slice_depth_spacing': {'value': 0.01},
                    'inter_slice_spacing': {'value': 0.2},
                },
            },
            'slices': slices,
            'provenance': {'generated_at': '2026-04-02T00:00:00+00:00'},
        }

    @staticmethod
    def _aligned_artifact() -> dict:
        return {
            'artifact_kind': 'volume_geometry_aligned',
            'render_space': 'aligned_native_physical',
            'qc_views': {
                'top': {'path': 'volume_geometry_qc_top.png'},
                'oblique': {'path': 'volume_geometry_qc_oblique.png'},
                'side': {'path': 'volume_geometry_qc_side.png'},
            },
            'aligned_bmo_points_physical': [
                {'in_slice_lateral': 1.0, 'in_slice_depth': 0.0, 'inter_slice': 0.0},
                {'in_slice_lateral': 0.0, 'in_slice_depth': 0.0, 'inter_slice': 1.0},
                {'in_slice_lateral': -1.0, 'in_slice_depth': 0.0, 'inter_slice': 0.0},
                {'in_slice_lateral': 0.0, 'in_slice_depth': 0.0, 'inter_slice': -1.0},
            ],
            'native_physical_alignment': {
                'available': True,
                'laterality_normalization': {
                    'mirror_multiplier': {
                        'in_slice_lateral': 1.0,
                        'in_slice_depth': 1.0,
                        'inter_slice': 1.0,
                    },
                },
                'bmo_centroid_native': {
                    'in_slice_lateral_mm': 1.0,
                    'in_slice_depth_mm': 0.02,
                    'inter_slice_mm': 0.2,
                },
                'rigid_transform': {
                    'rotation_matrix_native_to_aligned': [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                },
            },
            'provenance': {'generated_at': '2026-04-02T00:00:01+00:00'},
        }

    @staticmethod
    def _tmp_root() -> Path:
        path = Path.cwd() / 'cache' / 'tmp' / 'onh3d_case_export_tests' / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == '__main__':
    unittest.main()
