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


class BatchRunnerTests(unittest.TestCase):
    def test_stage1_batch_manifest_is_generated_and_failure_does_not_abort_batch(self):
        cases_root = self._case_dir() / 'cases'
        good_case = self._create_case(cases_root, 'CaseAlpha')
        bad_case = self._create_case(cases_root, 'CaseBroken', mismatch_weicai_index=4)
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=good_case / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            result = run_stage1_batch(cases_root=cases_root, nnunet_results_root=good_case / 'nnUNet_results')

        manifest = json.loads(Path(result['batch_manifest_path']).read_text(encoding='utf-8'))
        self.assertEqual(manifest['case_count'], 2)
        statuses = {item['case_id']: item['status'] for item in manifest['cases']}
        self.assertEqual(statuses['CaseAlpha'], 'completed')
        self.assertEqual(statuses['CaseBroken'], 'failed')
        completed = next(item for item in manifest['cases'] if item['case_id'] == 'CaseAlpha')
        self.assertTrue(completed['manual_review_pending'])
        self.assertEqual(completed['manual_review_pending_reason'], 'stage1_completed_waiting_for_manual_review')

    def test_stage2_batch_manifest_tracks_manual_review_pending_reason(self):
        cases_root = self._case_dir() / 'cases'
        case_dir = self._create_case(cases_root, 'CaseAlpha')
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_dir / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            run_stage1_batch(cases_root=cases_root, nnunet_results_root=case_dir / 'nnUNet_results')

        review_json = cases_root / 'CaseAlpha' / 'artifacts' / 'stage1' / 'review_bundle' / 'CaseAlpha_M_OD_OCT图_12.json'
        review_json.unlink()
        result = run_stage2_batch(cases_root=cases_root)
        manifest = json.loads(Path(result['batch_manifest_path']).read_text(encoding='utf-8'))
        failed = manifest['cases'][0]
        self.assertEqual(failed['status'], 'failed')
        self.assertTrue(failed['manual_review_pending'])
        self.assertEqual(failed['manual_review_pending_reason'], 'review_bundle_incomplete')

    def test_stage1_batch_case_list_mode_and_cli_smoke(self):
        root = self._case_dir()
        case_dir = self._create_case(root, 'CaseListA')
        case_list_path = root / 'cases.json'
        case_list_path.write_text(
            json.dumps([
                {
                    'case_id': 'CaseListA',
                    'input_root': str(case_dir / 'input'),
                    'stage1_root': str(case_dir / 'artifacts' / 'stage1'),
                    'stage2_root': str(case_dir / 'artifacts' / 'stage2'),
                }
            ], indent=2),
            encoding='utf-8',
        )
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_dir / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            result = run_stage1_batch(case_list_path=case_list_path, nnunet_results_root=case_dir / 'nnUNet_results')
        self.assertEqual(result['failure_count'], 0)

        help_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(help_buffer):
            run_stage1_batch_script.stage1_batch_main(['--help'])
        self.assertIn('--case-list', help_buffer.getvalue())

        help_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(help_buffer):
            run_stage2_batch_script.stage2_batch_main(['--help'])
        self.assertIn('--cases-root', help_buffer.getvalue())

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
            Image.fromarray(original).save(originals_dir / f'{stem}.png')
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
