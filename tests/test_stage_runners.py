import contextlib
import io
import json
import os
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from openpyxl import Workbook
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

import run_stage1
from oct_onh.stage1_runner import run_stage1 as execute_stage1


class StageRunnerTests(unittest.TestCase):
    def test_stage1_skip_completed_unless_forced(self):
        root = self._tmp_root()
        group_dir = root / 'PACG_early'
        group_dir.mkdir(parents=True, exist_ok=True)
        dicom_path = group_dir / 'Alice_OD_volume_001.dcm'
        self._write_dicom_volume(dicom_path, np.arange(10 * 6 * 8, dtype=np.uint8).reshape(10, 6, 8))
        stage1_root = root / 'artifacts' / 'stage1'
        segmentation = np.zeros((7, 6, 8), dtype=np.uint8)

        with mock.patch('oct_onh.volume_geometry.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.volume_geometry._resolve_workflow_weights_path', return_value=root / 'weights'), \
             mock.patch('oct_onh.volume_geometry._run_inference_on_image_stack', return_value=(segmentation, self._runtime_info())), \
             mock.patch('oct_onh.volume_geometry._extract_volume_geometry_slice', side_effect=self._fake_extract_volume_geometry_slice):
            first = execute_stage1(manifest_case=self._manifest_case(), group_root=root, stage1_root=stage1_root)
            second = execute_stage1(manifest_case=self._manifest_case(), group_root=root, stage1_root=stage1_root)

        self.assertFalse(first['skipped'])
        self.assertTrue(second['skipped'])

        with mock.patch('oct_onh.volume_geometry.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.volume_geometry._resolve_workflow_weights_path', return_value=root / 'weights'), \
             mock.patch('oct_onh.volume_geometry._run_inference_on_image_stack', return_value=(segmentation, self._runtime_info())), \
             mock.patch('oct_onh.volume_geometry._extract_volume_geometry_slice', side_effect=self._fake_extract_volume_geometry_slice):
            forced = execute_stage1(manifest_case=self._manifest_case(), group_root=root, stage1_root=stage1_root, force=True)
        self.assertFalse(forced['skipped'])

    def test_stage1_main_cli_uses_cli_values_over_config(self):
        root = self._tmp_root()
        excel_path = root / 'PACG_early.xlsx'
        self._write_excel(excel_path, [['Alice', 'od', 2, 8]])
        group_dir = root / 'PACG_early'
        group_dir.mkdir(parents=True, exist_ok=True)
        dicom_path = group_dir / 'Alice_OD_volume_001.dcm'
        self._write_dicom_volume(dicom_path, np.arange(10 * 6 * 8, dtype=np.uint8).reshape(10, 6, 8))
        config_path = root / 'workflow.json'
        config_path.write_text(
            json.dumps(
                {
                    'group_root': str(root / 'wrong_data_root'),
                    'stage1_root_template': str(root / 'from_config' / '{case_id}'),
                    'nnunet_results_root': str(root / 'config_weights'),
                    'force': False,
                },
                indent=2,
            ),
            encoding='utf-8',
        )
        segmentation = np.zeros((7, 6, 8), dtype=np.uint8)
        cli_stage1_root = root / 'from_cli'

        with mock.patch.dict(os.environ, {'OCT_DATA_ROOT': str(root / 'env_data_root')}, clear=False), \
             mock.patch('oct_onh.volume_geometry.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.volume_geometry._resolve_workflow_weights_path', return_value=root / 'weights'), \
             mock.patch('oct_onh.volume_geometry._run_inference_on_image_stack', return_value=(segmentation, self._runtime_info())), \
             mock.patch('oct_onh.volume_geometry._extract_volume_geometry_slice', side_effect=self._fake_extract_volume_geometry_slice):
            exit_code = run_stage1.main([
                '--config', str(config_path),
                '--excel-file', str(excel_path),
                '--group-root', str(root),
                '--stage1-root', str(cli_stage1_root),
                '--nnunet-results-root', str(root / 'cli_weights'),
            ])

        self.assertEqual(exit_code, 0)
        self.assertTrue((cli_stage1_root / 'stage1_results.json').exists())
        self.assertTrue((cli_stage1_root / 'volume_geometry_ready.json').exists())
        self.assertTrue((cli_stage1_root / 'volume_geometry_aligned.json').exists())
        self.assertTrue((cli_stage1_root / 'onh3d_case.json').exists())
        self.assertTrue((cli_stage1_root / 'volume_geometry_qc_top.png').exists())
        self.assertTrue((cli_stage1_root / 'volume_geometry_qc_oblique.png').exists())
        self.assertTrue((cli_stage1_root / 'volume_geometry_qc_side.png').exists())

    def test_root_wrapper_help_smoke(self):
        buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(buffer):
            run_stage1.main(['--help'])
        help_text = buffer.getvalue()
        self.assertIn('--config', help_text)
        self.assertIn('--max-cases', help_text)
        self.assertNotIn('--stage2-root-template', help_text)
        self.assertNotIn('--review-complete', help_text)

    @staticmethod
    def _manifest_case():
        from oct_onh.excel_manifest import ManifestCase

        return ManifestCase(
            patient_name='Alice',
            patient_id='Alice',
            case_id='PACG_early__Alice__R',
            laterality='R',
            sex_code=None,
            age=None,
            cct=None,
            signal_strength=None,
            ad=None,
            axial_length=None,
            md=None,
            psd=None,
            vfi=None,
            group_key='PACG_early',
            diagnosis='PACG',
            stage='early',
            source_excel='C:/tmp/PACG_early.xlsx',
            source_excel_basename='PACG_early',
            source_row_index=2,
            disc_i=2,
            disc_u=8,
            disc_slice_start=2,
            disc_slice_end=8,
        )

    @staticmethod
    def _runtime_info():
        return {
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

    @staticmethod
    def _fake_extract_volume_geometry_slice(*, slice_case, preprocessing_item, mask_2d, original_image, spacing_metadata):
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
        path = Path.cwd() / 'cache' / 'tmp' / 'stage_runner_tests' / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == '__main__':
    unittest.main()
