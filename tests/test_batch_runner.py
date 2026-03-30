import contextlib
import io
import json
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import run_stage1_batch as run_stage1_batch_script
import run_stage2_batch as run_stage2_batch_script
from oct_onh.batch_runner import run_stage1_batch, run_stage2_batch
from oct_onh.excel_manifest import ManifestCase
from oct_onh.stage1_runner import run_stage1 as execute_stage1


class BatchRunnerTests(unittest.TestCase):
    def test_stage1_batch_manifest_is_generated_and_failure_does_not_abort_batch(self):
        good_case = self._manifest_case('CaseAlpha')
        bad_case = self._manifest_case('CaseBroken')

        with mock.patch('oct_onh.batch_runner.load_excel_manifest', return_value=[good_case, bad_case]), \
             mock.patch('oct_onh.batch_runner.run_stage1', side_effect=[
                 {
                     'case_id': good_case.case_id,
                     'case_key': good_case.case_id,
                     'volume_geometry_ready_path': None,
                     'skipped': False,
                 },
                 RuntimeError('synthetic stage1 failure'),
             ]):
            result = run_stage1_batch(excel_files=['dummy.xlsx'], group_root='C:/tmp/group')

        manifest = json.loads(Path(result['batch_manifest_path']).read_text(encoding='utf-8'))
        self.assertEqual(manifest['case_count'], 2)
        statuses = {item['case_id']: item['status'] for item in manifest['cases']}
        self.assertEqual(statuses[good_case.case_id], 'completed')
        self.assertEqual(statuses[bad_case.case_id], 'failed')
        completed = next(item for item in manifest['cases'] if item['case_id'] == good_case.case_id)
        self.assertTrue(completed['manual_review_pending'])
        self.assertEqual(completed['manual_review_pending_reason'], 'stage1_completed_waiting_for_manual_review')

    def test_stage2_batch_manifest_tracks_manual_review_pending_reason(self):
        cases_root = self._case_dir() / 'cases'
        case_dir = self._create_case(cases_root, 'CaseAlpha')
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_dir / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            execute_stage1(input_root=case_dir, stage1_root=case_dir / 'artifacts' / 'stage1', nnunet_results_root=case_dir / 'nnUNet_results')

        review_json = cases_root / 'CaseAlpha' / 'artifacts' / 'stage1' / 'review_bundle' / 'CaseAlpha_M_OD_OCT图_12.json'
        review_json.unlink()
        result = run_stage2_batch(cases_root=cases_root)
        manifest = json.loads(Path(result['batch_manifest_path']).read_text(encoding='utf-8'))
        failed = manifest['cases'][0]
        self.assertEqual(failed['status'], 'failed')
        self.assertTrue(failed['manual_review_pending'])
        self.assertEqual(failed['manual_review_pending_reason'], 'review_bundle_incomplete')

    def test_stage1_batch_case_list_mode_and_cli_smoke(self):
        manifest_case = self._manifest_case('CaseListA')
        with mock.patch('oct_onh.batch_runner.load_excel_manifest', return_value=[manifest_case]), \
             mock.patch('oct_onh.batch_runner.run_stage1', return_value={
                 'case_id': manifest_case.case_id,
                 'case_key': manifest_case.case_id,
                 'volume_geometry_ready_path': None,
                 'skipped': False,
             }):
            result = run_stage1_batch(excel_files=['dummy.xlsx'], group_root='C:/tmp/group')
        self.assertEqual(result['failure_count'], 0)

        help_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(help_buffer):
            run_stage1_batch_script.stage1_batch_main(['--help'])
        self.assertIn('--excel-file', help_buffer.getvalue())
        self.assertIn('--max-cases', help_buffer.getvalue())

        help_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(help_buffer):
            run_stage2_batch_script.stage2_batch_main(['--help'])
        self.assertIn('--cases-root', help_buffer.getvalue())

    def test_stage1_batch_manifest_marks_volume_geometry_case_complete_without_manual_review(self):
        manifest_case = ManifestCase(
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
        with mock.patch('oct_onh.batch_runner.load_excel_manifest', return_value=[manifest_case]), \
             mock.patch('oct_onh.batch_runner.run_stage1', return_value={
                 'case_id': manifest_case.case_id,
                 'case_key': manifest_case.case_id,
                 'volume_geometry_ready_path': 'C:/tmp/volume_geometry_ready.json',
                 'skipped': False,
             }):
            result = run_stage1_batch(excel_files=['dummy.xlsx'], group_root='C:/tmp/group')

        manifest = json.loads(Path(result['batch_manifest_path']).read_text(encoding='utf-8'))
        completed = manifest['cases'][0]
        self.assertEqual(completed['status'], 'completed')
        self.assertFalse(completed['manual_review_pending'])
        self.assertIsNone(completed['manual_review_pending_reason'])

    def test_stage1_batch_max_cases_truncates_manifest_cases_before_processing(self):
        cases = [
            self._manifest_case('CaseA'),
            self._manifest_case('CaseB'),
            self._manifest_case('CaseC'),
        ]
        with mock.patch('oct_onh.batch_runner.load_excel_manifest', return_value=cases), \
             mock.patch('oct_onh.batch_runner.run_stage1', side_effect=[
                 {'case_id': 'CaseA', 'case_key': 'CaseA', 'volume_geometry_ready_path': None, 'skipped': False},
                 {'case_id': 'CaseB', 'case_key': 'CaseB', 'volume_geometry_ready_path': None, 'skipped': False},
             ]) as run_stage1_mock:
            result = run_stage1_batch(excel_files=['dummy.xlsx'], group_root='C:/tmp/group', max_cases=2)

        self.assertEqual(run_stage1_mock.call_count, 2)
        self.assertEqual(result['case_count'], 2)

    @classmethod
    def _create_case(cls, cases_root: Path, case_id: str, mismatch_weicai_index=None):
        case_dir = cases_root / case_id
        input_root = case_dir / 'input'
        originals_dir = input_root / 'originals'
        weicai_dir = input_root / 'weicai'
        originals_dir.mkdir(parents=True, exist_ok=True)
        weicai_dir.mkdir(parents=True, exist_ok=True)
        for index in range(1, 13):
            stem = f'{case_id}_M_OD_OCT图_{index}'
            original = np.full((24, 32, 3), 50, dtype=np.uint8)
            Image.fromarray(original).save(originals_dir / f'{stem}.jpg')
            weicai_stem = stem if mismatch_weicai_index != index else f'{stem}_bad'
            weicai = np.zeros((24, 32, 3), dtype=np.uint8)
            Image.fromarray(weicai).save(weicai_dir / f'{weicai_stem}.png')
        return case_dir

    @staticmethod
    def _workflow_segmentation():
        segmentation = np.zeros((12, 24, 32), dtype=np.uint8)
        segmentation[:, 4:9, 2:30] = 1
        segmentation[:, 10, :] = 2
        segmentation[:, 10, 8:24] = 0
        return segmentation

    @staticmethod
    def _manifest_case(case_id: str) -> ManifestCase:
        return ManifestCase(
            patient_name=case_id,
            patient_id=case_id,
            case_id=case_id,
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
            disc_i=None,
            disc_u=None,
            disc_slice_start=None,
            disc_slice_end=None,
        )

    @staticmethod
    def _tmp_root():
        path = Path.cwd() / 'cache' / 'tmp'
        path.mkdir(parents=True, exist_ok=True)
        return path

    @classmethod
    def _case_dir(cls):
        path = cls._tmp_root() / 'batch_runner_tests' / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == '__main__':
    unittest.main()
