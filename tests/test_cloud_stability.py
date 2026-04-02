import contextlib
import io
import json
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from openpyxl import Workbook
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

import run_stage1
import run_stage1_batch
from oct_onh.batch_runner import run_stage1_batch as execute_stage1_batch
from oct_onh.excel_manifest import ExcelManifestError, load_excel_manifest


class CloudStabilityTests(unittest.TestCase):
    def test_unknown_excel_basename_fails_fast_with_supported_groups(self):
        excel_path = self._tmp_dir() / 'UNKNOWN_GROUP.xlsx'
        self._write_excel(excel_path, [['CaseAlpha', 'od', 2, 8]])

        with self.assertRaisesRegex(ExcelManifestError, 'supported_groups'):
            load_excel_manifest(excel_files=[str(excel_path)])

        with self.assertRaisesRegex(ExcelManifestError, 'UNKNOWN_GROUP'):
            load_excel_manifest(excel_files=[str(excel_path)])

    def test_stage1_help_does_not_expose_group_directory_map(self):
        stage1_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(stage1_buffer):
            run_stage1.main(['--help'])
        self.assertNotIn('--group-directory-map', stage1_buffer.getvalue())

        batch_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(batch_buffer):
            run_stage1_batch.stage1_batch_main(['--help'])
        self.assertNotIn('--group-directory-map', batch_buffer.getvalue())

    def test_stage1_batch_smoke_writes_required_volume_artifacts(self):
        root = self._tmp_dir()
        excel_path = root / 'PACG_late.xlsx'
        self._write_excel(excel_path, [['CaseAlpha', 'od', 2, 8]])
        group_dir = root / 'data' / 'PACG_late'
        group_dir.mkdir(parents=True, exist_ok=True)
        dicom_path = group_dir / 'CaseAlpha_OD_volume_001.dcm'
        self._write_dicom_volume(dicom_path, np.arange(10 * 6 * 8, dtype=np.uint8).reshape(10, 6, 8))

        segmentation = np.zeros((7, 6, 8), dtype=np.uint8)

        def fake_extract_volume_geometry_slice(*, slice_case, preprocessing_item, mask_2d, original_image, spacing_metadata):
            ilm = [[1, 1], [2, 1]]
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
                        'inter_slice_mm': 0.2 * int(slice_case.array_slice_index_0based),
                    },
                    'right': {
                        'in_slice_lateral_mm': 0.18,
                        'in_slice_depth_mm': 0.02,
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

        runtime_info = {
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

        with mock.patch('oct_onh.volume_geometry.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.volume_geometry._resolve_workflow_weights_path', return_value=root / 'weights' / 'model' / 'nnUNet_plans'), \
             mock.patch('oct_onh.volume_geometry._run_inference_on_image_stack', return_value=(segmentation, runtime_info)), \
             mock.patch('oct_onh.volume_geometry._extract_volume_geometry_slice', side_effect=fake_extract_volume_geometry_slice):
            result = execute_stage1_batch(
                excel_files=[str(excel_path)],
                group_root=str(root / 'data'),
                nnunet_results_root=str(root / 'weights'),
                stage1_root_template=str(root / 'runs' / 'stage1' / '{case_id}'),
            )

        self.assertEqual(result['failure_count'], 0)
        case_entry = result['cases'][0]
        stage1_root = Path(case_entry['stage1_root'])
        self.assertTrue((stage1_root / 'stage1_results.json').exists())
        self.assertTrue((stage1_root / 'volume_geometry_ready.json').exists())
        self.assertTrue((stage1_root / 'volume_geometry_aligned.json').exists())
        self.assertTrue((stage1_root / 'onh3d_case.json').exists())
        self.assertFalse((stage1_root / 'review_bundle').exists())

        stage1_results = json.loads((stage1_root / 'stage1_results.json').read_text(encoding='utf-8'))
        self.assertEqual(stage1_results['case_id'], 'PACG_late__CaseAlpha__R')
        self.assertEqual(stage1_results['laterality'], 'R')
        self.assertEqual(stage1_results['diagnosis'], 'PACG')
        self.assertEqual(stage1_results['stage'], 'late')
        self.assertNotIn('manual_review_pending', case_entry)

    @staticmethod
    def _write_excel(path: Path, data_rows: list[list]):
        workbook = Workbook()
        worksheet = workbook.active
        worksheet.title = 'Sheet1'
        worksheet.append(['姓名', '眼别', 'disc_I', 'disc_U'])
        for row in data_rows:
            worksheet.append(row)
        workbook.save(path)

    @staticmethod
    def _write_dicom_volume(path: Path, volume: np.ndarray):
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
    def _tmp_root():
        path = Path.cwd() / 'cache' / 'tmp'
        path.mkdir(parents=True, exist_ok=True)
        return path

    @classmethod
    def _tmp_dir(cls):
        path = cls._tmp_root() / 'cloud_stability_tests' / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == '__main__':
    unittest.main()
