import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

import run_stage1_batch as run_stage1_batch_script
from oct_onh.batch_runner import run_stage1_batch
from oct_onh.excel_manifest import ManifestCase


class BatchRunnerTests(unittest.TestCase):
    def test_stage1_batch_manifest_is_generated_and_failure_does_not_abort_batch(self):
        good_case = self._manifest_case('CaseAlpha')
        bad_case = self._manifest_case('CaseBroken')

        with mock.patch('oct_onh.batch_runner.load_excel_manifest', return_value=[good_case, bad_case]), \
             mock.patch('oct_onh.batch_runner.run_stage1', side_effect=[
                 {
                     'case_id': good_case.case_id,
                     'case_key': good_case.case_id,
                     'stage1_results_path': 'C:/tmp/stage1_results.json',
                     'volume_geometry_ready_path': 'C:/tmp/volume_geometry_ready.json',
                     'volume_geometry_aligned_path': 'C:/tmp/volume_geometry_aligned.json',
                     'onh3d_case_path': 'C:/tmp/onh3d_case.json',
                     'onh3d_case_export_status': 'complete',
                     'preferred_stage3_input_path': 'C:/tmp/onh3d_case.json',
                     'status_path': 'C:/tmp/status.json',
                     'failure_path': 'C:/tmp/failure.json',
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
        self.assertEqual(completed['volume_geometry_ready_path'], 'C:/tmp/volume_geometry_ready.json')
        self.assertEqual(completed['volume_geometry_aligned_path'], 'C:/tmp/volume_geometry_aligned.json')
        self.assertEqual(completed['onh3d_case_path'], 'C:/tmp/onh3d_case.json')
        self.assertEqual(completed['onh3d_case_export_status'], 'complete')
        self.assertEqual(completed['preferred_stage3_input_path'], 'C:/tmp/onh3d_case.json')
        self.assertEqual(completed['status_path'], 'C:/tmp/status.json')
        self.assertEqual(completed['failure_path'], 'C:/tmp/failure.json')
        self.assertNotIn('manual_review_pending', completed)
        self.assertNotIn('stage2_root', completed)

    def test_stage1_batch_help_smoke_has_no_stage2_flags(self):
        help_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(help_buffer):
            run_stage1_batch_script.stage1_batch_main(['--help'])
        help_text = help_buffer.getvalue()
        self.assertIn('--excel-file', help_text)
        self.assertIn('--max-cases', help_text)
        self.assertNotIn('--stage2-root-template', help_text)
        self.assertNotIn('--review-bundle-dir-template', help_text)

    def test_stage1_batch_max_cases_truncates_manifest_cases_before_processing(self):
        cases = [
            self._manifest_case('CaseA'),
            self._manifest_case('CaseB'),
            self._manifest_case('CaseC'),
        ]
        with mock.patch('oct_onh.batch_runner.load_excel_manifest', return_value=cases), \
             mock.patch('oct_onh.batch_runner.run_stage1', side_effect=[
                 {
                     'case_id': 'CaseA',
                     'case_key': 'CaseA',
                     'stage1_results_path': 'C:/tmp/a_stage1.json',
                     'volume_geometry_ready_path': 'C:/tmp/a_geometry.json',
                     'volume_geometry_aligned_path': 'C:/tmp/a_geometry_aligned.json',
                     'onh3d_case_path': 'C:/tmp/a_onh3d_case.json',
                     'onh3d_case_export_status': 'complete',
                     'preferred_stage3_input_path': 'C:/tmp/a_onh3d_case.json',
                     'status_path': 'C:/tmp/a_status.json',
                     'failure_path': 'C:/tmp/a_failure.json',
                     'skipped': False,
                 },
                 {
                     'case_id': 'CaseB',
                     'case_key': 'CaseB',
                     'stage1_results_path': 'C:/tmp/b_stage1.json',
                     'volume_geometry_ready_path': 'C:/tmp/b_geometry.json',
                     'volume_geometry_aligned_path': 'C:/tmp/b_geometry_aligned.json',
                     'onh3d_case_path': 'C:/tmp/b_onh3d_case.json',
                     'onh3d_case_export_status': 'complete',
                     'preferred_stage3_input_path': 'C:/tmp/b_onh3d_case.json',
                     'status_path': 'C:/tmp/b_status.json',
                     'failure_path': 'C:/tmp/b_failure.json',
                     'skipped': False,
                 },
             ]) as run_stage1_mock:
            result = run_stage1_batch(excel_files=['dummy.xlsx'], group_root='C:/tmp/group', max_cases=2)

        self.assertEqual(run_stage1_mock.call_count, 2)
        self.assertEqual(result['case_count'], 2)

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
            disc_i=2,
            disc_u=8,
            disc_slice_start=2,
            disc_slice_end=8,
        )


if __name__ == '__main__':
    unittest.main()
