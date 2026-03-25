import contextlib
import io
import json
import os
import shutil
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import run_stage1
import run_stage2
from oct_onh.stage1_runner import run_stage1 as execute_stage1
from oct_onh.stage2_runner import run_stage2 as execute_stage2


class StageRunnerTests(unittest.TestCase):
    def test_stage1_runs_with_metadata_present_and_writes_status(self):
        case_root = self._create_case_dir(with_metadata=True)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        stage1_results = json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))
        status_payload = json.loads(Path(result['status_path']).read_text(encoding='utf-8'))
        self.assertEqual(stage1_results['workflow_stage'], 'stage1')
        self.assertEqual(stage1_results['slice_count'], 12)
        self.assertEqual(stage1_results['case_key'], 'CaseAlpha_M_OD')
        self.assertTrue(stage1_results['metadata_available'])
        self.assertEqual(status_payload['status'], 'completed')
        self.assertTrue(Path(result['segmentation_stack_path']).exists())
        self.assertTrue(Path(result['review_bundle_dir']).exists())
        self.assertTrue(Path(result['qc_selection_path']).exists())

    def test_stage1_runs_without_metadata_directory(self):
        case_root = self._create_case_dir(with_metadata=False)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        stage1_results = json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))
        self.assertFalse(stage1_results['metadata_available'])
        first_slice = stage1_results['slices'][0]
        self.assertFalse(first_slice['metadata_present'])
        self.assertEqual(first_slice['scan_index'], 1)
        self.assertEqual(first_slice['ordering_source'], 'fallback_fixed_12')

    def test_stage1_runs_with_partial_metadata_missing(self):
        case_root = self._create_case_dir(with_metadata=True, missing_metadata_indices={3, 9})
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        stage1_results = json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))
        metadata_flags = {item['scan_index']: item['metadata_present'] for item in stage1_results['slices']}
        self.assertFalse(metadata_flags[3])
        self.assertFalse(metadata_flags[9])
        self.assertTrue(metadata_flags[1])

    def test_stage1_fails_clearly_if_slice_count_not_12(self):
        case_root = self._create_case_dir(slice_indices=range(1, 12), with_metadata=False)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'

        with self.assertRaisesRegex(Exception, 'Expected exactly 12 matched slices'):
            execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')
        status_payload = json.loads((stage1_root / 'status.json').read_text(encoding='utf-8'))
        self.assertEqual(status_payload['status'], 'failed')

    def test_stage1_fails_clearly_if_required_filenames_do_not_match(self):
        case_root = self._create_case_dir(with_metadata=False, mismatch_weicai_index=5)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'

        with self.assertRaisesRegex(Exception, 'Stem mismatch between originals and weicai'):
            execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')
        failure_payload = json.loads((stage1_root / 'failure.json').read_text(encoding='utf-8'))
        self.assertIn('Stem mismatch', failure_payload['error_message'])

    def test_stage1_fails_if_filename_suffix_pattern_is_invalid(self):
        case_root = self._create_case_dir(with_metadata=False, invalid_suffix_index=7)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'

        with self.assertRaisesRegex(Exception, 'Filename does not match required trailing pattern'):
            execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

    def test_stage1_skip_completed_unless_forced(self):
        case_root = self._create_case_dir(with_metadata=False)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            first = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')
            second = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        self.assertFalse(first['skipped'])
        self.assertTrue(second['skipped'])

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            forced = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results', force=True)
        self.assertFalse(forced['skipped'])

    def test_stage1_low_conf_summary_json_and_qc_rule(self):
        case_root = self._create_case_dir(with_metadata=False)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        segmentation = self._workflow_segmentation()

        def fake_structural_slice(slice_case, mask_2d, original_image, scan_index):
            confidence_flag = 'low' if slice_case.scan_index in (1, 2, 3) else 'high'
            confidence_score = {1: 0.6, 2: 0.1, 3: 0.4}.get(slice_case.scan_index, 1.0)
            return {
                'stem': slice_case.stem,
                'slice_stem': slice_case.slice_stem,
                'filename': slice_case.filename,
                'case_key': slice_case.case_key,
                'scan_index': slice_case.scan_index,
                'scan_id': f'OCT-0_{scan_index}',
                'scan_type': 'radial',
                'image_shape': list(slice_case.image_shape),
                'input_paths': {
                    'original': str(slice_case.original_path),
                    'weicai': str(slice_case.weicai_path),
                    'metadata': str(slice_case.metadata_path) if slice_case.metadata_path else None,
                },
                'metadata_present': slice_case.metadata_present,
                'ilm': [[0, 1], [1, 1]],
                'rnfl_top': [[0, 1], [1, 1]],
                'rnfl_bottom': [[0, 2], [1, 2], [2, 2]],
                'bmo_endpoints': {'left': [0, 2], 'right': [2, 2]},
                'bmo_source': 'segmentation',
                'left_endpoint_auto': [0, 2],
                'right_endpoint_auto': [2, 2],
                'auto_confidence_flag': confidence_flag,
                'auto_confidence_score': confidence_score,
                'auto_confidence_reason': f'confidence_{slice_case.scan_index}',
                'endpoint_diagnostics': {'scan_index': slice_case.scan_index},
            }

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation), \
             mock.patch('oct_onh.export_coordinates._extract_workflow_structural_slice', side_effect=fake_structural_slice):
            result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        low_conf_summary = json.loads(Path(result['low_conf_summary_path']).read_text(encoding='utf-8'))
        self.assertEqual([item['slice_stem'] for item in low_conf_summary['low_confidence_slices']], [
            'CaseAlpha_M_OD_OCT图_1',
            'CaseAlpha_M_OD_OCT图_2',
            'CaseAlpha_M_OD_OCT图_3',
        ])
        qc_selection = json.loads(Path(result['qc_selection_path']).read_text(encoding='utf-8'))
        self.assertIn('random_sample', qc_selection)
        self.assertIn('low_confidence_sample', qc_selection)
        self.assertEqual(qc_selection['low_confidence_sample']['scan_index'], 2)
        self.assertTrue((stage1_root / qc_selection['random_sample']['qc_image']).exists())
        self.assertTrue((stage1_root / qc_selection['low_confidence_sample']['qc_image']).exists())

    def test_stage2_uses_stage1_artifacts_without_input_root_and_emits_stage3_ready(self):
        case_root = self._create_case_dir(with_metadata=False)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        stage2_root = self._case_dir() / 'artifacts' / 'stage2'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            stage1_result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        review_dir = Path(stage1_result['review_bundle_dir'])
        first_review = review_dir / 'CaseAlpha_M_OD_OCT图_1.json'
        review_payload = json.loads(first_review.read_text(encoding='utf-8'))
        review_payload['shapes'][0]['points'][0][0] += 2
        first_review.write_text(json.dumps(review_payload, indent=2), encoding='utf-8')
        shutil.rmtree(case_root)

        with mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', side_effect=AssertionError('should not rerun inference')):
            stage2_result = execute_stage2(stage1_root=stage1_root, stage2_root=stage2_root, review_complete=True)

        stage2_payload = json.loads(Path(stage2_result['stage2_results_path']).read_text(encoding='utf-8'))
        stage3_ready = json.loads(Path(stage2_result['stage3_ready_path']).read_text(encoding='utf-8'))
        first_slice = next(item for item in stage2_payload['slices'] if item['slice_stem'] == 'CaseAlpha_M_OD_OCT图_1')
        self.assertEqual(first_slice['endpoint_final']['source'], 'manual')
        self.assertEqual(stage3_ready['workflow_stage'], 'stage3_ready')
        self.assertEqual(stage3_ready['case_key'], 'CaseAlpha_M_OD')
        self.assertEqual(stage3_ready['slices'][0]['review_status'], 'manually_adjusted')
        self.assertIn('rnfl_research_segment', stage3_ready['slices'][0])

    def test_stage2_requires_exact_review_stems(self):
        case_root = self._create_case_dir(with_metadata=False)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        stage2_root = self._case_dir() / 'artifacts' / 'stage2'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            stage1_result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        review_dir = Path(stage1_result['review_bundle_dir'])
        (review_dir / 'CaseAlpha_M_OD_OCT图_12.json').unlink()
        with self.assertRaisesRegex(Exception, 'Stem mismatch between expected_reviews and reviewed_jsons'):
            execute_stage2(stage1_root=stage1_root, stage2_root=stage2_root, review_complete=True)
        failure_payload = json.loads((stage2_root / 'failure.json').read_text(encoding='utf-8'))
        self.assertEqual(failure_payload['context']['manual_review_pending_reason'], 'review_bundle_incomplete')

    def test_stage2_requires_review_complete_flag(self):
        case_root = self._create_case_dir(with_metadata=False)
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        stage2_root = self._case_dir() / 'artifacts' / 'stage2'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        with self.assertRaisesRegex(Exception, 'requires the explicit --review-complete flag'):
            execute_stage2(stage1_root=stage1_root, stage2_root=stage2_root, review_complete=False)

    def test_config_priority_cli_overrides_config_and_env(self):
        case_root = self._create_case_dir(with_metadata=False)
        alt_case_root = self._create_case_dir(case_prefix='CaseBeta', with_metadata=False)
        config_path = self._case_dir() / 'workflow.json'
        config_path.write_text(
            json.dumps({
                'input_root': str(case_root),
                'stage1_root': str(self._case_dir() / 'from_config'),
                'nnunet_results_root': str(case_root / 'config_weights'),
                'force': False,
            }, indent=2),
            encoding='utf-8',
        )
        args = run_stage1.main
        stage1_root = self._case_dir() / 'from_cli'
        segmentation = self._workflow_segmentation()

        with mock.patch.dict(os.environ, {'OCT_ONH_STAGE1_INPUT_ROOT': str(alt_case_root)}, clear=False), \
             mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            exit_code = args([
                '--config', str(config_path),
                '--input-root', str(case_root),
                '--stage1-root', str(stage1_root),
                '--nnunet-results-root', str(case_root / 'cli_weights'),
            ])
        self.assertEqual(exit_code, 0)
        self.assertTrue((stage1_root / 'stage1_results.json').exists())

    def test_root_wrapper_help_smoke(self):
        stage1_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(stage1_buffer):
            run_stage1.main(['--help'])
        self.assertIn('--config', stage1_buffer.getvalue())
        self.assertIn('--force', stage1_buffer.getvalue())

        stage2_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(stage2_buffer):
            run_stage2.main(['--help'])
        self.assertIn('--config', stage2_buffer.getvalue())
        self.assertIn('--force', stage2_buffer.getvalue())

    @classmethod
    def _create_case_dir(
        cls,
        case_prefix='CaseAlpha',
        with_metadata=True,
        missing_metadata_indices=None,
        mismatch_weicai_index=None,
        invalid_suffix_index=None,
        slice_indices=range(1, 13),
    ):
        case_root = cls._case_dir() / case_prefix
        input_root = case_root / 'input'
        originals_dir = input_root / 'originals'
        weicai_dir = input_root / 'weicai'
        metadata_dir = input_root / 'metadata'
        originals_dir.mkdir(parents=True, exist_ok=True)
        weicai_dir.mkdir(parents=True, exist_ok=True)
        if with_metadata:
            metadata_dir.mkdir(parents=True, exist_ok=True)
        missing_metadata_indices = set(missing_metadata_indices or ())

        for index in slice_indices:
            stem = f'{case_prefix}_M_OD_OCT图_{index}'
            if invalid_suffix_index == index:
                stem = f'{case_prefix}_M_OD_scan_{index}'
            original = np.full((24, 32, 3), 25, dtype=np.uint8)
            original[6:11, 12:20, :] = 180
            original[18:23, 5:8, :] = 255
            original[10, 5, :] = 255
            Image.fromarray(original).save(originals_dir / f'{stem}.png')

            weicai_stem = stem
            if mismatch_weicai_index == index:
                weicai_stem = f'{case_prefix}_M_OD_OCT图_{index}_mismatch'
            weicai = np.zeros((24, 32, 3), dtype=np.uint8)
            weicai[..., 1] = 100 + index
            Image.fromarray(weicai).save(weicai_dir / f'{weicai_stem}.png')

            if with_metadata and index not in missing_metadata_indices and invalid_suffix_index != index:
                metadata = {
                    'image_name': f'{stem}.png',
                    'name': case_prefix,
                    'sex': 'M',
                    'eye_side': 'OD',
                    'angle_deg': float((index - 1) * 15.0),
                    'rule_derived_auxiliary_elements': [
                        {
                            'name': 'BMO_endpoints_or_candidates',
                            'points': [
                                {'x': 8, 'y': 10},
                                {'x': 24, 'y': 10},
                            ],
                        }
                    ],
                }
                (metadata_dir / f'{stem}.json').write_text(json.dumps(metadata), encoding='utf-8')
        return input_root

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
        path = cls._tmp_root() / 'stage_runner_tests' / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == '__main__':
    unittest.main()
