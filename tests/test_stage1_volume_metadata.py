import json
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from oct_onh.excel_manifest import ManifestCase
from oct_onh.stage1_runner import run_stage1


class Stage1VolumeMetadataTests(unittest.TestCase):
    def test_stage1_volume_metadata_only_writes_processed_and_review_selected_slices(self):
        root = self._tmp_root()
        group_dir = root / 'PACG_early'
        group_dir.mkdir(parents=True, exist_ok=True)
        right_eye = group_dir / 'Alice_OD_volume_001.dcm'
        left_eye = group_dir / 'Alice_OS_volume_001.dcm'
        self._write_dicom_volume(right_eye, np.arange(10 * 6 * 8, dtype=np.uint8).reshape(10, 6, 8))
        self._write_dicom_volume(left_eye, np.arange(10 * 6 * 8, dtype=np.uint8).reshape(10, 6, 8))
        stage1_root = root / 'stage1_volume'

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', side_effect=AssertionError('should not run inference deps')):
            result = run_stage1(
                manifest_case=self._manifest_case(),
                group_root=root,
                stage1_root=stage1_root,
            )

        self.assertIsNone(result['segmentation_stack_path'])
        self.assertIsNone(result['review_bundle_dir'])
        payload = json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))
        self.assertEqual(payload['workflow_mode'], '512_step2a_metadata_only')
        self.assertEqual(payload['input_kind'], 'volume_512_dicom')
        self.assertFalse(payload['stage2_ready'])
        self.assertEqual(payload['stage2_blocker'], '512_step2a_metadata_only_no_structural_outputs')
        self.assertEqual(payload['resolved_volume_filename'], right_eye.name)
        self.assertEqual(payload['disc_slice_start'], 2)
        self.assertEqual(payload['disc_slice_end'], 8)
        self.assertEqual(payload['array_slice_start'], 1)
        self.assertEqual(payload['array_slice_end'], 7)
        self.assertEqual(payload['slice_count'], 7)
        self.assertEqual(payload['slices'][0]['source_slice_index_1based'], 2)
        self.assertEqual(payload['slices'][0]['array_slice_index_0based'], 1)
        self.assertEqual(payload['slices'][0]['processed_order'], 0)
        self.assertEqual(payload['slices'][-1]['source_slice_index_1based'], 8)
        self.assertEqual(payload['slices'][-1]['array_slice_index_0based'], 7)
        self.assertEqual(payload['review_selection_policy'], 'temporary_step2a_metadata_only')
        self.assertTrue(payload['review_selected_slices'])
        self.assertTrue(all(item['slice_stem'] in {entry['slice_stem'] for entry in payload['slices']} for item in payload['review_selected_slices']))
        self.assertIsNone(payload['artifacts']['review_bundle_dir'])
        self.assertIsNone(payload['artifacts']['qc_selection'])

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

    def test_stage1_legacy_radial_path_still_runs(self):
        root = self._tmp_root()
        case_root = root / 'CaseAlpha'
        input_root = case_root / 'input'
        originals_dir = input_root / 'originals'
        weicai_dir = input_root / 'weicai'
        originals_dir.mkdir(parents=True, exist_ok=True)
        weicai_dir.mkdir(parents=True, exist_ok=True)
        for index in range(1, 13):
            stem = f'CaseAlpha_M_OD_slice{index}'
            Image.fromarray(np.full((24, 32), 100, dtype=np.uint8)).save(originals_dir / f'{stem}.jpg')
            Image.fromarray(np.full((24, 32, 3), 0, dtype=np.uint8)).save(weicai_dir / f'{stem}.png')
        segmentation = np.zeros((12, 24, 32), dtype=np.uint8)
        segmentation[:, 4:9, 2:30] = 1
        segmentation[:, 10, :] = 2
        segmentation[:, 10, 8:24] = 0

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation), \
             mock.patch('oct_onh.export_coordinates._slice_scan_index_from_filename', side_effect=lambda path: int(path.stem.split('slice')[-1])), \
             mock.patch('oct_onh.export_coordinates._slice_case_key_from_filename', return_value='CaseAlpha_M_OD'):
            result = run_stage1(
                input_root=case_root,
                stage1_root=case_root / 'artifacts' / 'stage1',
                nnunet_results_root=case_root / 'nnUNet_results',
            )

        payload = json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))
        self.assertEqual(payload['source'], 'nnunet_inference')
        self.assertNotIn('workflow_mode', payload)
        self.assertEqual(payload['slice_count'], 12)
        self.assertTrue(Path(result['review_bundle_dir']).exists())
        self.assertTrue(Path(result['qc_selection_path']).exists())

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
    def _write_dicom_volume(path: Path, volume: np.ndarray) -> None:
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
