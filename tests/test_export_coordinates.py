import gzip
import json
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from oct_onh.export_coordinates import (
    SegmentationSourceError,
    _build_scan_object,
    _detect_research_endpoints,
    _extract_boundary_curves,
    _load_xu_lingxi_case,
    _resolve_workflow_weights_path,
    compute_rnfl_mask_2d,
    export_xu_lingxi_stage1,
    export_xu_lingxi_stage2,
    export_target_coordinates,
)


class ExportCoordinatesTests(unittest.TestCase):
    def test_boundary_curves_and_ilm_alias(self):
        tmpdir = self._case_dir()
        segmentation = np.zeros((1, 6, 8), dtype=np.uint8)
        segmentation[0, 1:4, 2:6] = 1
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[{'start': {'x': 10.0, 'y': 20.0}, 'end': {'x': 14.0, 'y': 2.0}}],
            segmentation=segmentation,
            image_shape=(6, 8),
        )
        result = export_target_coordinates(
            sample_dir=sample_dir,
            compare_baseline=False,
            validate=True,
        )
        scan = result['coordinates']['scans'][0]
        self.assertEqual(scan['rnfl_top'], [[2, 1], [3, 1], [4, 1], [5, 1]])
        self.assertEqual(scan['rnfl_bottom'], [[2, 3], [3, 3], [4, 3], [5, 3]])
        self.assertEqual(scan['ilm'], scan['rnfl_top'])

    def test_empty_rnfl_exports_empty_curves(self):
        rnfl_top, rnfl_bottom = _extract_boundary_curves(np.zeros((4, 5), dtype=bool))
        self.assertEqual(rnfl_top, [])
        self.assertEqual(rnfl_bottom, [])

    def test_radial_bmo_passthrough_matches_detect_bm_opening(self):
        location = {
            'start': {'x': 10.0, 'y': 20.0},
            'end': {'x': 14.0, 'y': 2.0},
        }
        mask = np.zeros((24, 32), dtype=np.uint8)
        mask[10, :] = 2
        mask[10, 12:22] = 0
        scan = _build_scan_object(location, mask, mask.shape)
        scan.detect_bm_opening()
        self.assertIsNotNone(scan.bmo_startpoint)
        self.assertIsNotNone(scan.bmo_endpoint)
        exported = {
            'left': [int(scan.bmo_startpoint[0]), int(scan.bmo_startpoint[1])],
            'right': [int(scan.bmo_endpoint[0]), int(scan.bmo_endpoint[1])],
        }

        reference = _build_scan_object(location, mask, mask.shape)
        reference.detect_bm_opening()
        expected = {
            'left': [int(reference.bmo_startpoint[0]), int(reference.bmo_startpoint[1])],
            'right': [int(reference.bmo_endpoint[0]), int(reference.bmo_endpoint[1])],
        }
        self.assertEqual(exported, expected)

    def test_invalid_radial_bmo_returns_null_in_export(self):
        tmpdir = self._case_dir()
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[{'start': {'x': 10.0, 'y': 20.0}, 'end': {'x': 14.0, 'y': 2.0}}],
            segmentation=np.zeros((1, 24, 32), dtype=np.uint8),
        )
        result = export_target_coordinates(
            sample_dir=sample_dir,
            compare_baseline=False,
            validate=True,
        )
        self.assertIsNone(result['coordinates']['scans'][0]['bmo_endpoints'])

    def test_circular_scan_exports_null_bmo(self):
        tmpdir = self._case_dir()
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[{
                'centre': {'x': 10.0, 'y': 20.0},
                'radius': 12.0,
                'start_angle': 3.141592653589793,
            }],
            segmentation=np.zeros((1, 24, 32), dtype=np.uint8),
        )
        result = export_target_coordinates(
            sample_dir=sample_dir,
            compare_baseline=False,
            validate=True,
        )
        self.assertIsNone(result['coordinates']['scans'][0]['bmo_endpoints'])

    def test_lfs_pointer_segmentation_raises_explicit_error(self):
        tmpdir = self._case_dir()
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[{'start': {'x': 10.0, 'y': 20.0}, 'end': {'x': 14.0, 'y': 2.0}}],
            segmentation=None,
        )
        pointer_path = sample_dir / 'segmentation.binary.gz'
        pointer_path.write_text(
            'version https://git-lfs.github.com/spec/v1\n'
            'oid sha256:test\n'
            'size 123\n',
            encoding='utf-8',
        )
        with self.assertRaisesRegex(SegmentationSourceError, 'Git LFS pointer'):
            export_target_coordinates(
                sample_dir=sample_dir,
                compare_baseline=False,
                validate=False,
            )

    def test_missing_torch_error_is_explicit(self):
        tmpdir = self._case_dir()
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[{'start': {'x': 10.0, 'y': 20.0}, 'end': {'x': 14.0, 'y': 2.0}}],
            segmentation=None,
        )
        with mock.patch('oct_onh.export_coordinates.importlib.util.find_spec', side_effect=lambda name: None if name == 'torch' else object()):
            with self.assertRaisesRegex(SegmentationSourceError, 'Missing torch'):
                export_target_coordinates(
                    sample_dir=sample_dir,
                    segmentation_path=sample_dir / 'missing.binary.gz',
                    weights_path=sample_dir,
                    compare_baseline=False,
                    validate=False,
                )

    def test_missing_nnunet_error_is_explicit(self):
        tmpdir = self._case_dir()
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[{'start': {'x': 10.0, 'y': 20.0}, 'end': {'x': 14.0, 'y': 2.0}}],
            segmentation=None,
        )
        def fake_find_spec(name):
            if name == 'torch':
                return object()
            if name == 'nnunetv2':
                return None
            return object()

        with mock.patch('oct_onh.export_coordinates.importlib.util.find_spec', side_effect=fake_find_spec):
            with self.assertRaisesRegex(SegmentationSourceError, 'Missing nnunetv2'):
                export_target_coordinates(
                    sample_dir=sample_dir,
                    segmentation_path=sample_dir / 'missing.binary.gz',
                    weights_path=sample_dir,
                    compare_baseline=False,
                    validate=False,
                )

    def test_missing_weights_error_is_explicit(self):
        tmpdir = self._case_dir()
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[{'start': {'x': 10.0, 'y': 20.0}, 'end': {'x': 14.0, 'y': 2.0}}],
            segmentation=None,
        )
        with mock.patch('oct_onh.export_coordinates.importlib.util.find_spec', return_value=object()):
            with self.assertRaisesRegex(SegmentationSourceError, 'Missing local nnUNet weights folder'):
                export_target_coordinates(
                    sample_dir=sample_dir,
                    segmentation_path=sample_dir / 'missing.binary.gz',
                    weights_path=sample_dir / 'weights',
                    compare_baseline=False,
                    validate=False,
                )

    def test_shared_segmentation_dir_is_used_as_local_source(self):
        tmpdir = self._case_dir()
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[{'start': {'x': 10.0, 'y': 20.0}, 'end': {'x': 14.0, 'y': 2.0}}],
            segmentation=None,
        )
        seg_root = tmpdir / 'seg_root'
        seg_dir = seg_root / 'validation_refs' / 'bundled_samples' / 'selected_labels'
        seg_dir.mkdir(parents=True, exist_ok=True)
        np.save(seg_dir / 'OCT-0_0.npy', np.zeros((24, 32), dtype=np.uint8))
        with mock.patch.dict('os.environ', {'OCT_ONH_SEG_ROOT': str(seg_root)}, clear=False):
            result = export_target_coordinates(
                sample_dir=sample_dir,
                compare_baseline=False,
                validate=False,
            )
        self.assertEqual(result['coordinates']['source'], 'local_segmentation')

    def test_qc_false_does_not_load_scan_pixels(self):
        tmpdir = self._case_dir()
        segmentation = np.zeros((1, 24, 32), dtype=np.uint8)
        segmentation[0, 10, :] = 2
        segmentation[0, 1:4, 5:10] = 1
        segmentation[0, 10, 12:22] = 0
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[{'start': {'x': 10.0, 'y': 20.0}, 'end': {'x': 14.0, 'y': 2.0}}],
            segmentation=segmentation,
        )
        with mock.patch('oct_onh.export_coordinates._load_scan_pixels', side_effect=AssertionError('should not load pixels')):
            export_target_coordinates(
                sample_dir=sample_dir,
                qc=False,
                compare_baseline=False,
                validate=True,
            )

    def test_qc_true_loads_exactly_one_scan_image(self):
        tmpdir = self._case_dir()
        segmentation = np.zeros((2, 24, 32), dtype=np.uint8)
        segmentation[:, 1:4, 5:10] = 1
        segmentation[0, 10, :] = 2
        segmentation[0, 10, 12:24] = 0
        segmentation[1, 10, :] = 2
        segmentation[1, 10, 8:14] = 0
        sample_dir = self._create_sample_dir(
            tmpdir,
            locations=[
                {'start': {'x': 10.0, 'y': 20.0}, 'end': {'x': 14.0, 'y': 2.0}},
                {'start': {'x': 11.0, 'y': 20.0}, 'end': {'x': 13.0, 'y': 2.0}},
            ],
            segmentation=segmentation,
        )
        call_count = 0
        original = __import__('oct_onh.export_coordinates', fromlist=['_load_scan_pixels'])._load_scan_pixels

        def wrapped(path):
            nonlocal call_count
            call_count += 1
            return original(path)

        with mock.patch('oct_onh.export_coordinates._load_scan_pixels', side_effect=wrapped):
            result = export_target_coordinates(
                sample_dir=sample_dir,
                qc=True,
                compare_baseline=False,
                validate=True,
            )
        self.assertEqual(call_count, 1)
        self.assertIsNotNone(result['qc_path'])

    def test_workflow_requires_exact_stem_sets_across_inputs(self):
        case_root = self._create_xu_lingxi_case_dir(missing_weicai_stems={'012'})
        with self.assertRaisesRegex(Exception, 'Stem mismatch between originals and weicai'):
            _load_xu_lingxi_case(case_root)

    def test_signal_detector_uses_tight_rnfl_lower_boundary_window_and_central_band(self):
        rnfl_bottom = [[x, 10] for x in range(4, 28)]
        bmo_endpoints = {'left': [4, 10], 'right': [27, 10]}
        image = np.full((32, 32), 30, dtype=np.uint8)
        image[8:13, 12:20] = 180
        image[20:30, 6:9] = 255
        image[10, 6] = 255

        result = _detect_research_endpoints(rnfl_bottom, bmo_endpoints, image)

        self.assertEqual(result['left_endpoint_auto'][1], 10)
        self.assertEqual(result['right_endpoint_auto'][1], 10)
        self.assertGreaterEqual(result['left_endpoint_auto'][0], 12)
        self.assertLessEqual(result['right_endpoint_auto'][0], 20)
        self.assertGreaterEqual(result['diagnostics']['vertical_half_window_px'], 4)
        self.assertIn('candidate_bands', result['diagnostics'])

    def test_workflow_stage1_converts_rgb_originals_to_grayscale_in_memory(self):
        case_root = self._create_xu_lingxi_case_dir()
        output_root = self._case_dir() / 'outputs'
        segmentation = self._workflow_segmentation()

        def fake_inference(image_stack, weights_path):
            self.assertEqual(image_stack.ndim, 3)
            self.assertEqual(tuple(image_stack.shape), (12, 24, 32))
            return segmentation

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', side_effect=fake_inference):
            result = export_xu_lingxi_stage1(input_root=case_root, output_root=output_root)

        stage1_results_path = Path(result['stage1_results_path'])
        payload = json.loads(stage1_results_path.read_text(encoding='utf-8'))
        self.assertTrue(all(item['preprocessing']['converted_to_grayscale'] for item in payload['slices']))
        self.assertFalse((output_root / 'stage1' / 'preprocessed_originals').exists())

    def test_workflow_stage1_persists_structural_outputs_and_minimal_labelme(self):
        case_root = self._create_xu_lingxi_case_dir()
        output_root = self._case_dir() / 'outputs'
        segmentation = self._workflow_segmentation()
        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            result = export_xu_lingxi_stage1(input_root=case_root, output_root=output_root)

        stage1_results = json.loads(Path(result['stage1_results_path']).read_text(encoding='utf-8'))
        self.assertEqual(stage1_results['slice_count'], 12)
        self.assertTrue(Path(result['segmentation_stack_path']).exists())
        first_slice = stage1_results['slices'][0]
        self.assertIn('ilm', first_slice)
        self.assertIn('rnfl_bottom', first_slice)
        self.assertIn('bmo_endpoints', first_slice)
        self.assertIn('left_endpoint_auto', first_slice)
        self.assertIn('right_endpoint_auto', first_slice)
        low_conf_summary_path = Path(result['low_conf_summary_path'])
        expected_low_conf_stems = [
            item['stem'] for item in stage1_results['slices']
            if item['auto_confidence_flag'] == 'low'
        ]
        self.assertTrue(low_conf_summary_path.exists())
        self.assertEqual(
            low_conf_summary_path.read_text(encoding='utf-8').splitlines(),
            expected_low_conf_stems,
        )
        labelme_path = Path(first_slice['review_json_path'])
        review_png_path = Path(first_slice['review_image_path'])
        labelme = json.loads(labelme_path.read_text(encoding='utf-8'))
        self.assertTrue(review_png_path.exists())
        self.assertIsNone(labelme['imageData'])
        self.assertEqual(labelme['imagePath'], '001.png')
        self.assertEqual([shape['label'] for shape in labelme['shapes']], ['left_endpoint', 'right_endpoint'])
        self.assertFalse(any(path.name.startswith('low_conf') for path in Path(result['review_package_dir']).iterdir()))
        self.assertFalse((output_root / 'low_conf_review_bundle').exists())
        self.assertTrue(Path(result['qc_image_path']).exists())

    def test_workflow_stage1_writes_empty_low_conf_summary_when_no_slices_are_low_confidence(self):
        case_root = self._create_xu_lingxi_case_dir()
        output_root = self._case_dir() / 'outputs'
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
                'rnfl_bottom': [[0, 2], [1, 2]],
                'bmo_endpoints': {'left': [0, 2], 'right': [1, 2]},
                'bmo_source': 'segmentation',
                'left_endpoint_auto': [0, 2],
                'right_endpoint_auto': [1, 2],
                'auto_confidence_flag': 'high',
                'auto_confidence_score': 1.0,
                'auto_confidence_reason': 'auto_detection_ok',
                'endpoint_diagnostics': {},
            }

        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation), \
             mock.patch('oct_onh.export_coordinates._extract_workflow_structural_slice', side_effect=fake_structural_slice):
            result = export_xu_lingxi_stage1(input_root=case_root, output_root=output_root)

        low_conf_summary_path = Path(result['low_conf_summary_path'])
        self.assertTrue(low_conf_summary_path.exists())
        self.assertEqual(low_conf_summary_path.read_text(encoding='utf-8'), '')

    def test_workflow_stage2_requires_exact_review_stems(self):
        case_root = self._create_xu_lingxi_case_dir()
        output_root = self._case_dir() / 'outputs'
        segmentation = self._workflow_segmentation()
        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            stage1_result = export_xu_lingxi_stage1(input_root=case_root, output_root=output_root)
        review_dir = Path(stage1_result['review_package_dir'])
        (review_dir / '012.json').unlink()
        with self.assertRaisesRegex(Exception, 'Stem mismatch between expected_reviews and reviewed_jsons'):
            export_xu_lingxi_stage2(input_root=case_root, output_root=output_root, review_complete=True)

    def test_workflow_stage2_requires_review_complete_flag(self):
        case_root = self._create_xu_lingxi_case_dir()
        output_root = self._case_dir() / 'outputs'
        segmentation = self._workflow_segmentation()
        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            export_xu_lingxi_stage1(input_root=case_root, output_root=output_root)
        with self.assertRaisesRegex(Exception, 'requires the explicit --review-complete flag'):
            export_xu_lingxi_stage2(input_root=case_root, output_root=output_root, review_complete=False)

    def test_workflow_stage2_marks_manual_only_when_points_change_and_does_not_rerun_inference(self):
        case_root = self._create_xu_lingxi_case_dir()
        output_root = self._case_dir() / 'outputs'
        segmentation = self._workflow_segmentation()
        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            stage1_result = export_xu_lingxi_stage1(input_root=case_root, output_root=output_root)

        review_dir = Path(stage1_result['review_package_dir'])
        first_review = review_dir / '001.json'
        review_payload = json.loads(first_review.read_text(encoding='utf-8'))
        review_payload['shapes'][0]['points'][0][0] += 2
        first_review.write_text(json.dumps(review_payload, indent=2), encoding='utf-8')

        with mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', side_effect=AssertionError('should not rerun inference')):
            stage2_result = export_xu_lingxi_stage2(input_root=case_root, output_root=output_root, review_complete=True)

        final_payload = json.loads(Path(stage2_result['stage2_results_path']).read_text(encoding='utf-8'))
        first_slice = next(item for item in final_payload['slices'] if item['stem'] == '001')
        second_slice = next(item for item in final_payload['slices'] if item['stem'] == '002')
        self.assertEqual(first_slice['endpoint_source'], 'manual')
        self.assertEqual(second_slice['endpoint_source'], 'auto')
        export_payload = json.loads(Path(stage2_result['final_export_path']).read_text(encoding='utf-8'))
        export_first = next(item for item in export_payload['scans'] if item['scan_id'] == first_slice['scan_id'])
        self.assertIn('rnfl_research_segment', export_first)

    def test_workflow_stage1_reuses_existing_qc_selection(self):
        case_root = self._create_xu_lingxi_case_dir()
        output_root = self._case_dir() / 'outputs'
        segmentation = self._workflow_segmentation()
        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            export_xu_lingxi_stage1(input_root=case_root, output_root=output_root)
        qc_selection_path = output_root / 'qc' / 'qc_selection.json'
        qc_selection_path.write_text(
            json.dumps({
                'selected_stem': '003',
                'qc_image_path': str(output_root / 'qc' / '003.workflow_qc.png'),
                'matched_stems': [f'{index:03d}' for index in range(1, 13)],
            }, indent=2),
            encoding='utf-8',
        )
        with mock.patch('oct_onh.export_coordinates.verify_workflow_dependencies', return_value={'torch': True, 'nnunetv2': True}), \
             mock.patch('oct_onh.export_coordinates._resolve_workflow_weights_path', return_value=case_root / 'weights'), \
             mock.patch('oct_onh.export_coordinates._run_inference_on_image_stack', return_value=segmentation):
            result = export_xu_lingxi_stage1(input_root=case_root, output_root=output_root)
        self.assertTrue(str(result['qc_image_path']).endswith('003.workflow_qc.png'))

    def test_workflow_weight_resolution_uses_only_configured_results_subpath(self):
        results_root = self._case_dir() / 'nnUNet_results'
        weights_dir = results_root / 'model' / 'nnUNet_plans' / 'fold_0'
        weights_dir.mkdir(parents=True, exist_ok=True)
        (weights_dir / 'checkpoint_final.pth').write_bytes(b'test')
        resolved = _resolve_workflow_weights_path(results_root)
        self.assertEqual(resolved, (results_root / 'model' / 'nnUNet_plans').resolve())

    @staticmethod
    def _create_sample_dir(base_dir: Path, locations: list, segmentation, image_shape=(24, 32)):
        sample_dir = base_dir / 'heidelberg_example'
        sample_dir.mkdir(parents=True, exist_ok=True)
        (sample_dir / 'locations.json').write_text(json.dumps(locations), encoding='utf-8')
        for index in range(len(locations)):
            image = Image.fromarray(np.full(image_shape, index, dtype=np.uint8))
            image.save(sample_dir / f'OCT-0_{index}.png')
        if segmentation is not None:
            with gzip.open(sample_dir / 'segmentation.binary.gz', 'wb') as handle:
                handle.write(segmentation.astype(np.uint8).tobytes())
        return sample_dir

    @classmethod
    def _create_xu_lingxi_case_dir(cls, missing_weicai_stems=None):
        case_root = cls._case_dir() / 'xu_lingxi'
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
        path = cls._tmp_root() / 'export_coordinates_tests' / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == '__main__':
    unittest.main()
