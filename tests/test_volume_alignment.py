import unittest
import uuid
from pathlib import Path

from oct_onh.volume_alignment import derive_aligned_geometry_artifact
from oct_onh.workflow_contract import write_json


class VolumeAlignmentTests(unittest.TestCase):
    def test_alignment_uses_physical_render_space_when_verified(self):
        root = self._tmp_root()
        ready_path = root / 'volume_geometry_ready.json'
        aligned_path = root / 'volume_geometry_aligned.json'
        qc_paths = self._qc_paths(root)
        ready_artifact = self._ready_artifact(laterality='L', include_physical=True)
        write_json(ready_path, ready_artifact, compact=False)

        aligned = derive_aligned_geometry_artifact(
            ready_artifact_path=ready_path,
            aligned_artifact_path=aligned_path,
            qc_paths=qc_paths,
        )

        self.assertEqual(aligned['render_space'], 'aligned_native_physical')
        self.assertTrue(aligned['alignment_flags']['laterality_mirror_applied'])
        self.assertEqual(aligned['source_artifact'], 'volume_geometry_ready.json')
        self.assertEqual(
            aligned['native_index_alignment']['laterality_normalization']['mirror_multiplier'],
            {
                'in_slice_lateral': -1.0,
                'in_slice_depth': 1.0,
                'inter_slice': 1.0,
            },
        )
        self.assertAlmostEqual(aligned['bmo_centroid_native_index']['in_slice_lateral_px'], -1.0)
        self.assertAlmostEqual(aligned['bmo_centroid_native_index']['in_slice_depth_px'], 1.5)
        self.assertAlmostEqual(aligned['bmo_centroid_native_index']['inter_slice_index_0based'], 1.0)
        for qc_path in qc_paths.values():
            self.assertTrue(qc_path.exists())

    def test_alignment_falls_back_to_index_render_space_without_verified_spacing(self):
        root = self._tmp_root()
        ready_path = root / 'volume_geometry_ready.json'
        aligned_path = root / 'volume_geometry_aligned.json'
        qc_paths = self._qc_paths(root)
        ready_artifact = self._ready_artifact(laterality='R', include_physical=False)
        write_json(ready_path, ready_artifact, compact=False)

        aligned = derive_aligned_geometry_artifact(
            ready_artifact_path=ready_path,
            aligned_artifact_path=aligned_path,
            qc_paths=qc_paths,
        )

        self.assertEqual(aligned['render_space'], 'aligned_native_index')
        self.assertFalse(aligned['native_physical_alignment']['available'])
        self.assertEqual(aligned['native_physical_alignment']['status'], 'skipped_unverified_spacing')
        self.assertIsNone(aligned['aligned_bmo_points_physical'])
        self.assertIsNone(aligned['aligned_ilm_points_physical'])

    def test_alignment_flattens_bmo_plane_and_keeps_ilm_on_positive_depth_side(self):
        root = self._tmp_root()
        ready_path = root / 'volume_geometry_ready.json'
        aligned_path = root / 'volume_geometry_aligned.json'
        qc_paths = self._qc_paths(root)
        ready_artifact = self._ready_artifact(laterality='R', include_physical=False)
        write_json(ready_path, ready_artifact, compact=False)

        aligned = derive_aligned_geometry_artifact(
            ready_artifact_path=ready_path,
            aligned_artifact_path=aligned_path,
            qc_paths=qc_paths,
        )

        bmo_depths = [point['in_slice_depth'] for point in aligned['aligned_bmo_points_index']]
        ilm_depths = [point['in_slice_depth'] for point in aligned['aligned_ilm_points_index']]
        self.assertTrue(all(abs(depth) < 1e-6 for depth in bmo_depths))
        self.assertTrue(all(depth > 0.0 for depth in ilm_depths))

    @staticmethod
    def _ready_artifact(*, laterality: str, include_physical: bool) -> dict:
        bmo_index = [
            {'in_slice_lateral_px': 0.0, 'in_slice_depth_px': 1.0, 'inter_slice_index_0based': 0.0},
            {'in_slice_lateral_px': 2.0, 'in_slice_depth_px': 1.0, 'inter_slice_index_0based': 0.0},
            {'in_slice_lateral_px': 0.0, 'in_slice_depth_px': 2.0, 'inter_slice_index_0based': 2.0},
            {'in_slice_lateral_px': 2.0, 'in_slice_depth_px': 2.0, 'inter_slice_index_0based': 2.0},
        ]
        ilm_index = [
            {'in_slice_lateral_px': 0.0, 'in_slice_depth_px': 3.0, 'inter_slice_index_0based': 0.0},
            {'in_slice_lateral_px': 2.0, 'in_slice_depth_px': 3.0, 'inter_slice_index_0based': 0.0},
            {'in_slice_lateral_px': 0.0, 'in_slice_depth_px': 4.0, 'inter_slice_index_0based': 2.0},
            {'in_slice_lateral_px': 2.0, 'in_slice_depth_px': 4.0, 'inter_slice_index_0based': 2.0},
        ]
        artifact = {
            'artifact_kind': 'volume_geometry_ready',
            'workflow_stage': 'stage1',
            'workflow_mode': '512_direct_geometry',
            'case_id': 'CaseAlpha',
            'case_key': 'CaseAlpha',
            'patient_name': 'Alice',
            'patient_id': 'Alice',
            'laterality': laterality,
            'diagnosis': 'PACG',
            'stage': 'early',
            'coordinate_system': {
                'name': 'scanner_native_volume_axes',
                'axis_order': ['in_slice_lateral', 'in_slice_depth', 'inter_slice'],
            },
            'spacing_metadata': {
                'verification': {
                    'physical_coordinate_lifting_ready': include_physical,
                }
            },
            'physical_3d_status': 'verified_native_spacing_ready' if include_physical else 'deferred_unverified_inter_slice_spacing',
            'bmo_point_set_3d_native_index': bmo_index,
            'ilm_point_cloud_3d_native_index': ilm_index,
            'bmo_point_set_3d_native_physical': None,
            'ilm_point_cloud_3d_native_physical': None,
            'provenance': {
                'generated_at': '2026-03-31T00:00:00+00:00',
            },
        }
        if include_physical:
            artifact['bmo_point_set_3d_native_physical'] = [
                {
                    'in_slice_lateral_mm': 0.03 * point['in_slice_lateral_px'],
                    'in_slice_depth_mm': 0.01 * point['in_slice_depth_px'],
                    'inter_slice_mm': 0.2 * point['inter_slice_index_0based'],
                }
                for point in bmo_index
            ]
            artifact['ilm_point_cloud_3d_native_physical'] = [
                {
                    'in_slice_lateral_mm': 0.03 * point['in_slice_lateral_px'],
                    'in_slice_depth_mm': 0.01 * point['in_slice_depth_px'],
                    'inter_slice_mm': 0.2 * point['inter_slice_index_0based'],
                }
                for point in ilm_index
            ]
        return artifact

    @staticmethod
    def _qc_paths(root: Path) -> dict[str, Path]:
        return {
            'top': root / 'volume_geometry_qc_top.png',
            'oblique': root / 'volume_geometry_qc_oblique.png',
            'side': root / 'volume_geometry_qc_side.png',
        }

    @staticmethod
    def _tmp_root() -> Path:
        path = Path.cwd() / 'cache' / 'tmp' / 'volume_alignment_tests' / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == '__main__':
    unittest.main()
