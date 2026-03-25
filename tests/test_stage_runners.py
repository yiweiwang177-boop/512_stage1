import contextlib
import io
import json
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
    def test_stage1_writes_new_contract_with_relative_paths(self):
        case_root = self._create_case_dir()
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        stage1_results = json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))
        self.assertEqual(stage1_results['workflow_stage'], 'stage1')
        self.assertEqual(stage1_results['slice_count'], 12)
        self.assertTrue(Path(result['segmentation_stack_path']).exists())
        self.assertTrue(Path(result['low_conf_summary_path']).exists())
        self.assertTrue(Path(result['qc_selection_path']).exists())
        self.assertTrue(Path(result['review_bundle_dir']).exists())
        for artifact_path in stage1_results['artifacts'].values():
            self.assertFalse(Path(artifact_path).is_absolute())
        first_slice = stage1_results['slices'][0]
        self.assertFalse(Path(first_slice['review_bundle']['image_file']).is_absolute())
        self.assertFalse(Path(first_slice['review_bundle']['json_file']).is_absolute())
        self.assertIn('structural_payload', first_slice)
        self.assertIn('endpoint_detection', first_slice)

    def test_stage1_low_conf_summary_json_and_qc_rule(self):
        case_root = self._create_case_dir()
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        segmentation = self._workflow_segmentation()

        def fake_structural_slice(slice_case, mask_2d, original_image, scan_index):
            confidence_flag = 'low' if scan_index in (0, 1, 2) else 'high'
            confidence_score = {0: 0.6, 1: 0.1, 2: 0.4}.get(scan_index, 1.0)
            return {
                'stem': slice_case.stem,
                'scan_id': f'OCT-0_{scan_index}',
                'scan_type': 'radial',
                'image_shape': list(slice_case.image_shape),
                'input_paths': {
                    'original': str(slice_case.original_path),
                    'weicai': str(slice_case.weicai_path),
                    'metadata': str(slice_case.metadata_path),
                },
                'ilm': [[0, 1], [1, 1]],
                'rnfl_top': [[0, 1], [1, 1]],
                'rnfl_bottom': [[0, 2], [1, 2], [2, 2]],
                'bmo_endpoints': {'left': [0, 2], 'right': [2, 2]},
                'bmo_source': 'segmentation',
                'left_endpoint_auto': [0, 2],
                'right_endpoint_auto': [2, 2],
                'auto_confidence_flag': confidence_flag,
                'auto_confidence_score': confidence_score,
                'auto_confidence_reason': f'confidence_{scan_index}',
                'endpoint_diagnostics': {'index': scan_index},
            }

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation), \
             mock.patch('oct_onh.export_coordinates._extract_workflow_structural_slice', side_effect=fake_structural_slice):
            result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        low_conf_summary = json.loads(Path(result['low_conf_summary_path']).read_text(encoding='utf-8'))
        self.assertEqual([item['stem'] for item in low_conf_summary['low_confidence_slices']], ['001', '002', '003'])
        self.assertEqual(Path(result['low_conf_stems_path']).read_text(encoding='utf-8').splitlines(), ['001', '002', '003'])
        qc_selection = json.loads(Path(result['qc_selection_path']).read_text(encoding='utf-8'))
        self.assertIn('random_sample', qc_selection)
        self.assertIn('low_confidence_sample', qc_selection)
        self.assertIsNotNone(qc_selection['low_confidence_sample'])
        self.assertTrue((stage1_root / qc_selection['random_sample']['qc_image']).exists())
        self.assertTrue((stage1_root / qc_selection['low_confidence_sample']['qc_image']).exists())
        self.assertEqual(qc_selection['low_confidence_sample']['stem'], '002')

    def test_stage1_writes_empty_low_conf_summary_when_no_slice_is_low_confidence(self):
        case_root = self._create_case_dir()
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        segmentation = self._workflow_segmentation()

        def fake_structural_slice(slice_case, mask_2d, original_image, scan_index):
            return {
                'stem': slice_case.stem,
                'scan_id': f'OCT-0_{scan_index}',
                'scan_type': 'radial',
                'image_shape': list(slice_case.image_shape),
                'input_paths': {
                    'original': str(slice_case.original_path),
                    'weicai': str(slice_case.weicai_path),
                    'metadata': str(slice_case.metadata_path),
                },
                'ilm': [[0, 1], [1, 1]],
                'rnfl_top': [[0, 1], [1, 1]],
                'rnfl_bottom': [[0, 2], [1, 2], [2, 2]],
                'bmo_endpoints': {'left': [0, 2], 'right': [2, 2]},
                'bmo_source': 'segmentation',
                'left_endpoint_auto': [0, 2],
                'right_endpoint_auto': [2, 2],
                'auto_confidence_flag': 'high',
                'auto_confidence_score': 1.0,
                'auto_confidence_reason': 'auto_detection_ok',
                'endpoint_diagnostics': {},
            }

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation), \
             mock.patch('oct_onh.export_coordinates._extract_workflow_structural_slice', side_effect=fake_structural_slice):
            result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        low_conf_summary = json.loads(Path(result['low_conf_summary_path']).read_text(encoding='utf-8'))
        self.assertEqual(low_conf_summary['low_confidence_slices'], [])
        self.assertEqual(Path(result['low_conf_stems_path']).read_text(encoding='utf-8'), '')
        qc_selection = json.loads(Path(result['qc_selection_path']).read_text(encoding='utf-8'))
        self.assertIsNone(qc_selection['low_confidence_sample'])

    def test_stage2_uses_stage1_artifacts_and_review_bundle_without_input_root(self):
        case_root = self._create_case_dir()
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        stage2_root = self._case_dir() / 'artifacts' / 'stage2'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            stage1_result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        review_dir = Path(stage1_result['review_bundle_dir'])
        first_review = review_dir / '001.json'
        review_payload = json.loads(first_review.read_text(encoding='utf-8'))
        review_payload['shapes'][0]['points'][0][0] += 2
        first_review.write_text(json.dumps(review_payload, indent=2), encoding='utf-8')
        shutil.rmtree(case_root)

        with mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', side_effect=AssertionError('should not rerun inference')):
            stage2_result = execute_stage2(stage1_root=stage1_root, stage2_root=stage2_root, review_complete=True)

        final_payload = json.loads(Path(stage2_result['stage2_results_path']).read_text(encoding='utf-8'))
        first_slice = next(item for item in final_payload['slices'] if item['stem'] == '001')
        second_slice = next(item for item in final_payload['slices'] if item['stem'] == '002')
        self.assertEqual(first_slice['endpoint_final']['source'], 'manual')
        self.assertEqual(second_slice['endpoint_final']['source'], 'auto')
        export_payload = json.loads(Path(stage2_result['final_export_path']).read_text(encoding='utf-8'))
        export_first = next(item for item in export_payload['scans'] if item['stem'] == '001')
        self.assertIn('rnfl_research_segment', export_first)

    def test_stage2_requires_exact_review_stems(self):
        case_root = self._create_case_dir()
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        stage2_root = self._case_dir() / 'artifacts' / 'stage2'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            stage1_result = execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        review_dir = Path(stage1_result['review_bundle_dir'])
        (review_dir / '012.json').unlink()
        with self.assertRaisesRegex(Exception, 'Stem mismatch between expected_reviews and reviewed_jsons'):
            execute_stage2(stage1_root=stage1_root, stage2_root=stage2_root, review_complete=True)

    def test_stage2_requires_review_complete_flag(self):
        case_root = self._create_case_dir()
        stage1_root = self._case_dir() / 'artifacts' / 'stage1'
        stage2_root = self._case_dir() / 'artifacts' / 'stage2'
        segmentation = self._workflow_segmentation()

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            execute_stage1(input_root=case_root, stage1_root=stage1_root, nnunet_results_root=case_root / 'nnUNet_results')

        with self.assertRaisesRegex(Exception, 'requires the explicit --review-complete flag'):
            execute_stage2(stage1_root=stage1_root, stage2_root=stage2_root, review_complete=False)

    def test_root_wrapper_help_smoke(self):
        stage1_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(stage1_buffer):
            run_stage1.main(['--help'])
        self.assertIn('--stage1-root', stage1_buffer.getvalue())

        stage2_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(stage2_buffer):
            run_stage2.main(['--help'])
        self.assertIn('--stage2-root', stage2_buffer.getvalue())

    @classmethod
    def _create_case_dir(cls, missing_weicai_stems=None):
        case_root = cls._case_dir() / 'case_input'
        originals_dir = case_root / 'originals'
        weicai_dir = case_root / 'weicai'
        metadata_dir = case_root / 'metadata'
        originals_dir.mkdir(parents=True, exist_ok=True)
        weicai_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)
        missing_weicai_stems = set(missing_weicai_stems or ())
        for index in range(1, 13):
            stem = f'{index:03d}'
            original = np.full((24, 32, 3), 25, dtype=np.uint8)
            original[6:11, 12:20, :] = 180
            original[18:23, 5:8, :] = 255
            original[10, 5, :] = 255
            Image.fromarray(original).save(originals_dir / f'{stem}.png')
            if stem not in missing_weicai_stems:
                weicai = np.zeros((24, 32, 3), dtype=np.uint8)
                weicai[..., 1] = 100 + index
                Image.fromarray(weicai).save(weicai_dir / f'{stem}.png')
            metadata = {
                'image_name': f'{stem}.png',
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
        return case_root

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
