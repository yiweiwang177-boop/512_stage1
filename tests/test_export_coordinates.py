import contextlib
import gzip
import io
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
    _resolve_workflow_weights_path,
    export_target_coordinates,
    main as legacy_main,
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

    def test_workflow_weight_resolution_uses_only_configured_results_subpath(self):
        results_root = self._case_dir() / 'nnUNet_results'
        weights_dir = results_root / 'model' / 'nnUNet_plans' / 'fold_0'
        weights_dir.mkdir(parents=True, exist_ok=True)
        (weights_dir / 'checkpoint_final.pth').write_bytes(b'test')
        resolved = _resolve_workflow_weights_path(results_root)
        self.assertEqual(resolved, (results_root / 'model' / 'nnUNet_plans').resolve())

    def test_legacy_cli_help_no_longer_mentions_workflow_stage(self):
        buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(buffer):
            legacy_main(['--help'])
        help_text = buffer.getvalue()
        self.assertIn('--sample-dir', help_text)
        self.assertNotIn('--workflow-stage', help_text)
        self.assertNotIn('--review-complete', help_text)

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
