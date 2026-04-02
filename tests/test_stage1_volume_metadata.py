import json
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from oct_onh.excel_manifest import ManifestCase
from oct_onh.stage1_runner import run_stage1


class Stage1VolumeMetadataTests(unittest.TestCase):
    def test_stage1_volume_writes_direct_geometry_artifact(self):
        root = self._tmp_root()
        group_dir = root / 'PACG_early'
        group_dir.mkdir(parents=True, exist_ok=True)
        right_eye = group_dir / 'Alice_OD_volume_001.dcm'
        left_eye = group_dir / 'Alice_OS_volume_001.dcm'
        self._write_dicom_volume(right_eye, np.arange(10 * 6 * 8, dtype=np.uint8).reshape(10, 6, 8))
        self._write_dicom_volume(left_eye, np.arange(10 * 6 * 8, dtype=np.uint8).reshape(10, 6, 8))
        stage1_root = root / 'stage1_volume'

        def fake_run_inference(image_stack, weights_path, *, prefer_cuda=False, return_runtime_info=False):
            segmentation = np.zeros_like(image_stack, dtype=np.uint8)
            runtime = {
                'torch_cuda_is_available': False,
                'torch_version_cuda': None,
                'requested_device': 'cpu',
                'model_device': 'cpu',
                'input_container_type': 'numpy.ndarray',
                'input_tensor_device': 'nnunet_internal_transfer',
                'input_tensor_device_note': 'test',
                'gpu_name': None,
                'forward_seconds': 0.01,
            }
            if return_runtime_info:
                return segmentation, runtime
            return segmentation

        def fake_extract_volume_geometry_slice(*, slice_case, preprocessing_item, mask_2d, original_image, spacing_metadata):
            left = [1, 2]
            right = [6, 2]
            ilm = [[1, 1], [2, 1], [3, 1], [4, 1]]
            return {
                'slice_stem': slice_case.slice_stem,
                'filename': slice_case.filename,
                'source_slice_index_1based': int(slice_case.source_slice_index_1based),
                'array_slice_index_0based': int(slice_case.array_slice_index_0based),
                'processed_order': int(slice_case.processed_order),
                'image_shape': [int(slice_case.image_shape[0]), int(slice_case.image_shape[1])],
                'preprocessing': preprocessing_item,
                'bmo_2d_px': {'left': left, 'right': right},
                'ilm_2d_px': ilm,
                'bmo_3d_native_index': {
                    'left': {
                        'in_slice_lateral_px': left[0],
                        'in_slice_depth_px': left[1],
                        'inter_slice_index_0based': int(slice_case.array_slice_index_0based),
                    },
                    'right': {
                        'in_slice_lateral_px': right[0],
                        'in_slice_depth_px': right[1],
                        'inter_slice_index_0based': int(slice_case.array_slice_index_0based),
                    },
                },
                'ilm_3d_native_index': [
                    {
                        'in_slice_lateral_px': point[0],
                        'in_slice_depth_px': point[1],
                        'inter_slice_index_0based': int(slice_case.array_slice_index_0based),
                    }
                    for point in ilm
                ],
                'bmo_3d_native_physical': {
                    'left': {
                        'in_slice_lateral_mm': 0.03,
                        'in_slice_depth_mm': 0.01,
                        'inter_slice_mm': 0.2 * int(slice_case.array_slice_index_0based),
                    },
                    'right': {
                        'in_slice_lateral_mm': 0.18,
                        'in_slice_depth_mm': 0.01,
                        'inter_slice_mm': 0.2 * int(slice_case.array_slice_index_0based),
                    },
                },
                'ilm_3d_native_physical': [
                    {
                        'in_slice_lateral_mm': 0.03 * point[0],
                        'in_slice_depth_mm': 0.01 * point[1],
                        'inter_slice_mm': 0.2 * int(slice_case.array_slice_index_0based),
                    }
                    for point in ilm
                ],
            }

        with mock.patch('oct_onh.volume_geometry.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.volume_geometry._resolve_workflow_weights_path', return_value=stage1_root / 'weights'), \
             mock.patch('oct_onh.volume_geometry._run_inference_on_image_stack', side_effect=fake_run_inference), \
             mock.patch('oct_onh.volume_geometry._extract_volume_geometry_slice', side_effect=fake_extract_volume_geometry_slice):
            result = run_stage1(
                manifest_case=self._manifest_case(),
                group_root=root,
                stage1_root=stage1_root,
            )

        self.assertEqual(result['input_kind'], 'volume_512_dicom')
        self.assertNotIn('review_bundle_dir', result)
        payload = json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))
        geometry = json.loads(Path(result['volume_geometry_ready_path']).read_text(encoding='utf-8'))
        aligned = json.loads(Path(result['volume_geometry_aligned_path']).read_text(encoding='utf-8'))
        onh3d_case = json.loads(Path(result['onh3d_case_path']).read_text(encoding='utf-8'))
        self.assertEqual(payload['workflow_mode'], '512_direct_geometry')
        self.assertEqual(payload['input_kind'], 'volume_512_dicom')
        self.assertEqual(payload['source'], 'nnunet_volume_geometry_inference')
        self.assertEqual(payload['preferred_stage3_input']['artifact_kind'], 'onh3d_case')
        self.assertEqual(payload['preferred_stage3_input']['consumer'], 'stage3')
        self.assertEqual(payload['preferred_stage3_input']['path'], 'onh3d_case.json')
        self.assertEqual(payload['preferred_stage3_input']['export_status'], 'complete')
        self.assertEqual(payload['artifacts']['volume_geometry_ready'], 'volume_geometry_ready.json')
        self.assertEqual(payload['artifacts']['volume_geometry_aligned'], 'volume_geometry_aligned.json')
        self.assertEqual(payload['artifacts']['onh3d_case'], 'onh3d_case.json')
        self.assertEqual(payload['artifacts']['volume_geometry_qc_top'], 'volume_geometry_qc_top.png')
        self.assertEqual(payload['artifacts']['volume_geometry_qc_oblique'], 'volume_geometry_qc_oblique.png')
        self.assertEqual(payload['artifacts']['volume_geometry_qc_side'], 'volume_geometry_qc_side.png')
        self.assertEqual(payload['resolved_volume_filename'], right_eye.name)
        self.assertEqual(payload['disc_slice_start'], 2)
        self.assertEqual(payload['disc_slice_end'], 8)
        self.assertEqual(payload['array_slice_start'], 1)
        self.assertEqual(payload['array_slice_end'], 7)
        self.assertEqual(payload['slice_count'], 7)
        self.assertEqual(payload['slice_stems'][0], 'PACG_early__Alice__R__volslice_0002')
        self.assertEqual(payload['slices'][0]['source_slice_index_1based'], 2)
        self.assertEqual(payload['slices'][0]['array_slice_index_0based'], 1)
        self.assertEqual(payload['slices'][0]['processed_order'], 0)
        self.assertNotIn('review_bundle_dir', payload['artifacts'])
        self.assertEqual(geometry['artifact_kind'], 'volume_geometry_ready')
        self.assertEqual(geometry['coordinate_system']['axis_order'], ['in_slice_lateral', 'in_slice_depth', 'inter_slice'])
        self.assertIn('raw_dicom_geometry', geometry['spacing_metadata'])
        self.assertIn('derivation_map', geometry['spacing_metadata'])
        self.assertIn('verification', geometry['spacing_metadata'])
        self.assertIn('PixelSpacing', geometry['spacing_metadata']['raw_dicom_geometry'])
        self.assertIn('timings', geometry)
        self.assertIn('inference_runtime', geometry)
        self.assertEqual(geometry['physical_3d_status'], 'verified_native_spacing_ready')
        self.assertNotIn('render_space', geometry)
        self.assertNotIn('qc_views', geometry)
        first_slice = geometry['slices'][0]
        self.assertIn('bmo_2d_px', first_slice)
        self.assertIn('ilm_2d_px', first_slice)
        self.assertIn('bmo_3d_native_index', first_slice)
        self.assertIn('ilm_3d_native_index', first_slice)
        self.assertIsNotNone(first_slice['bmo_3d_native_physical'])
        self.assertEqual(aligned['artifact_kind'], 'volume_geometry_aligned')
        self.assertEqual(aligned['source_artifact'], 'volume_geometry_ready.json')
        self.assertEqual(aligned['render_space'], 'aligned_native_physical')
        self.assertTrue(aligned['alignment_flags']['aligned_physical_space_available'])
        self.assertIn('native_index_alignment', aligned)
        self.assertIn('native_physical_alignment', aligned)
        self.assertEqual(aligned['qc_views']['top']['path'], 'volume_geometry_qc_top.png')
        self.assertEqual(aligned['qc_views']['oblique']['path'], 'volume_geometry_qc_oblique.png')
        self.assertEqual(aligned['qc_views']['side']['path'], 'volume_geometry_qc_side.png')
        self.assertEqual(payload['onh3d_case_export_status'], 'complete')
        self.assertEqual(onh3d_case['artifact_kind'], 'onh3d_case')
        self.assertEqual(onh3d_case['export_status'], 'complete')
        self.assertEqual(onh3d_case['world_unit'], 'mm')
        self.assertIn('bmo_ring_3d', onh3d_case)
        self.assertIn('ilm_surface', onh3d_case)
        self.assertEqual(
            onh3d_case['bmo_ring_3d']['vertices_3d'][0],
            onh3d_case['bmo_ring_3d']['vertices_3d'][-1],
        )
        self.assertGreater(len(onh3d_case['ilm_surface']['faces']), 0)
        self.assertEqual(onh3d_case['sector_reference']['angle_zero_axis_3d'], [1.0, 0.0, 0.0])

    def test_stage1_volume_uses_fixed_512_inter_slice_spacing_fallback_when_spacing_between_slices_is_missing(self):
        root = self._tmp_root()
        group_dir = root / 'PACG_early'
        group_dir.mkdir(parents=True, exist_ok=True)
        right_eye = group_dir / 'Alice_OD_volume_001.dcm'
        self._write_dicom_volume(
            right_eye,
            np.arange(10 * 6 * 8, dtype=np.uint8).reshape(10, 6, 8),
            include_spacing_between_slices=False,
        )

        def fake_run_inference(image_stack, weights_path, *, prefer_cuda=False, return_runtime_info=False):
            segmentation = np.zeros_like(image_stack, dtype=np.uint8)
            runtime = {
                'torch_cuda_is_available': False,
                'torch_version_cuda': None,
                'requested_device': 'cpu',
                'model_device': 'cpu',
                'input_container_type': 'numpy.ndarray',
                'input_tensor_device': 'nnunet_internal_transfer',
                'input_tensor_device_note': 'test',
                'gpu_name': None,
                'forward_seconds': 0.01,
            }
            if return_runtime_info:
                return segmentation, runtime
            return segmentation

        def fake_extract_volume_geometry_slice(*, slice_case, preprocessing_item, mask_2d, original_image, spacing_metadata):
            ilm = [[1, 1], [2, 1]]
            inter_slice_spacing = spacing_metadata['interpreted_spacing']['inter_slice_spacing']['value']
            return {
                'slice_stem': slice_case.slice_stem,
                'filename': slice_case.filename,
                'source_slice_index_1based': int(slice_case.source_slice_index_1based),
                'array_slice_index_0based': int(slice_case.array_slice_index_0based),
                'processed_order': int(slice_case.processed_order),
                'image_shape': [int(slice_case.image_shape[0]), int(slice_case.image_shape[1])],
                'preprocessing': preprocessing_item,
                'bmo_2d_px': {'left': [1, 2], 'right': [6, 2]},
                'ilm_2d_px': ilm,
                'bmo_3d_native_index': {
                    'left': {
                        'in_slice_lateral_px': 1,
                        'in_slice_depth_px': 2,
                        'inter_slice_index_0based': int(slice_case.array_slice_index_0based),
                    },
                    'right': {
                        'in_slice_lateral_px': 6,
                        'in_slice_depth_px': 2,
                        'inter_slice_index_0based': int(slice_case.array_slice_index_0based),
                    },
                },
                'ilm_3d_native_index': [
                    {
                        'in_slice_lateral_px': point[0],
                        'in_slice_depth_px': point[1],
                        'inter_slice_index_0based': int(slice_case.array_slice_index_0based),
                    }
                    for point in ilm
                ],
                'bmo_3d_native_physical': {
                    'left': {
                        'in_slice_lateral_mm': 0.03,
                        'in_slice_depth_mm': 0.02,
                        'inter_slice_mm': float(inter_slice_spacing) * int(slice_case.array_slice_index_0based),
                    },
                    'right': {
                        'in_slice_lateral_mm': 0.18,
                        'in_slice_depth_mm': 0.02,
                        'inter_slice_mm': float(inter_slice_spacing) * int(slice_case.array_slice_index_0based),
                    },
                },
                'ilm_3d_native_physical': [
                    {
                        'in_slice_lateral_mm': 0.03 * point[0],
                        'in_slice_depth_mm': 0.01 * point[1],
                        'inter_slice_mm': float(inter_slice_spacing) * int(slice_case.array_slice_index_0based),
                    }
                    for point in ilm
                ],
            }

        with mock.patch('oct_onh.volume_geometry.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.volume_geometry._resolve_workflow_weights_path', return_value=root / 'weights'), \
             mock.patch('oct_onh.volume_geometry._run_inference_on_image_stack', side_effect=fake_run_inference), \
             mock.patch('oct_onh.volume_geometry._extract_volume_geometry_slice', side_effect=fake_extract_volume_geometry_slice):
            result = run_stage1(
                manifest_case=self._manifest_case(),
                group_root=root,
                stage1_root=root / 'stage1_missing_spacing',
            )

        geometry = json.loads(Path(result['volume_geometry_ready_path']).read_text(encoding='utf-8'))
        aligned = json.loads(Path(result['volume_geometry_aligned_path']).read_text(encoding='utf-8'))
        onh3d_case = json.loads(Path(result['onh3d_case_path']).read_text(encoding='utf-8'))
        self.assertEqual(geometry['physical_3d_status'], 'verified_native_spacing_ready')
        self.assertEqual(geometry['spacing_metadata']['interpreted_spacing']['inter_slice_spacing']['value'], 0.0117188)
        self.assertEqual(
            geometry['spacing_metadata']['interpreted_spacing']['inter_slice_spacing']['raw_dicom_fields_used'],
            ['fixed_512_inter_slice_spacing_fallback'],
        )
        self.assertTrue(geometry['spacing_metadata']['verification']['inter_slice_spacing_verified'])
        self.assertTrue(geometry['spacing_metadata']['verification']['physical_coordinate_lifting_ready'])
        self.assertIn('fixed 0.0117188 mm inter-slice spacing fallback', geometry['spacing_metadata']['derivation_map']['inter_slice_spacing']['detail'])
        self.assertIn('fixed 0.0117188 mm inter-slice spacing', geometry['spacing_metadata']['notes'][0])
        self.assertIsNotNone(geometry['bmo_point_set_3d_native_physical'])
        self.assertIsNotNone(geometry['ilm_point_cloud_3d_native_physical'])
        self.assertEqual(aligned['render_space'], 'aligned_native_physical')
        self.assertTrue(aligned['alignment_flags']['aligned_physical_space_available'])
        self.assertEqual(aligned['native_physical_alignment']['status'], 'aligned')
        self.assertEqual(payload := json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))['onh3d_case_export_status'], 'complete')
        stage1_results = json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))
        self.assertEqual(stage1_results['preferred_stage3_input']['path'], 'onh3d_case.json')
        self.assertEqual(stage1_results['preferred_stage3_input']['export_status'], 'complete')
        self.assertEqual(onh3d_case['export_status'], 'complete')
        self.assertIsNotNone(onh3d_case['voxel_to_world'])
        self.assertIsNotNone(onh3d_case['bmo_ring_3d'])
        self.assertIsNotNone(onh3d_case['ilm_surface'])

    def test_stage1_volume_disc_range_out_of_bounds_fails_clearly(self):
        root = self._tmp_root()
        group_dir = root / 'PACG_early'
        group_dir.mkdir(parents=True, exist_ok=True)
        right_eye = group_dir / 'Alice_OD_volume_001.dcm'
        self._write_dicom_volume(right_eye, np.arange(5 * 6 * 8, dtype=np.uint8).reshape(5, 6, 8))

        with self.assertRaisesRegex(Exception, 'exceeds loaded DICOM slice count'):
            run_stage1(
                manifest_case=self._manifest_case(disc_i=2, disc_u=9, disc_slice_start=2, disc_slice_end=9),
                group_root=root,
                stage1_root=root / 'stage1_bad_range',
            )

    def test_stage1_rejects_manifest_rows_without_disc_range(self):
        root = self._tmp_root()
        with self.assertRaisesRegex(Exception, 'requires both disc_I and disc_U'):
            run_stage1(
                manifest_case=self._manifest_case(disc_i=None, disc_u=None, disc_slice_start=None, disc_slice_end=None),
                group_root=root,
                stage1_root=root / 'stage1_missing_disc_range',
            )

    @staticmethod
    def _manifest_case(**overrides) -> ManifestCase:
        payload = {
            'patient_name': 'Alice',
            'patient_id': 'Alice',
            'case_id': 'PACG_early__Alice__R',
            'laterality': 'R',
            'sex_code': None,
            'age': None,
            'cct': None,
            'signal_strength': None,
            'ad': None,
            'axial_length': None,
            'md': None,
            'psd': None,
            'vfi': None,
            'group_key': 'PACG_early',
            'diagnosis': 'PACG',
            'stage': 'early',
            'source_excel': 'C:/tmp/PACG_early.xlsx',
            'source_excel_basename': 'PACG_early',
            'source_row_index': 2,
            'disc_i': 2,
            'disc_u': 8,
            'disc_slice_start': 2,
            'disc_slice_end': 8,
        }
        payload.update(overrides)
        return ManifestCase(**payload)

    @staticmethod
    def _write_dicom_volume(path: Path, volume: np.ndarray, *, include_spacing_between_slices: bool = True) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b'\0' * 128)
        ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.Modality = 'OT'
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = 'MONOCHROME2'
        ds.Rows = int(volume.shape[1])
        ds.Columns = int(volume.shape[2])
        ds.NumberOfFrames = int(volume.shape[0])
        ds.PixelSpacing = ['0.01', '0.03']
        ds.SliceThickness = '0.40'
        if include_spacing_between_slices:
            ds.SpacingBetweenSlices = '0.20'
        ds.BitsAllocated = 8
        ds.BitsStored = 8
        ds.HighBit = 7
        ds.PixelRepresentation = 0
        ds.PixelData = volume.tobytes()
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.save_as(str(path), write_like_original=False)

    @staticmethod
    def _tmp_root() -> Path:
        path = Path.cwd() / 'cache' / 'tmp' / 'stage1_volume_metadata_tests' / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == '__main__':
    unittest.main()
