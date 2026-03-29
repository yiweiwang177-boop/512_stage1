import contextlib
import io
import json
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from openpyxl import Workbook
from PIL import Image

import run_stage1
import run_stage1_batch
from oct_onh.batch_runner import run_stage1_batch as execute_stage1_batch
from oct_onh.excel_manifest import ExcelManifestError, load_excel_manifest


class CloudStabilityTests(unittest.TestCase):
    def test_unknown_excel_basename_fails_fast_with_supported_groups(self):
        excel_path = self._tmp_dir() / "UNKNOWN_GROUP.xlsx"
        self._write_excel(excel_path, [["CaseAlpha", "od", 0, 55]])

        with self.assertRaisesRegex(ExcelManifestError, "supported_groups"):
            load_excel_manifest(excel_files=[str(excel_path)])

        with self.assertRaisesRegex(ExcelManifestError, "UNKNOWN_GROUP"):
            load_excel_manifest(excel_files=[str(excel_path)])

    def test_stage1_help_does_not_expose_group_directory_map(self):
        stage1_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(stage1_buffer):
            run_stage1.main(["--help"])
        self.assertNotIn("--group-directory-map", stage1_buffer.getvalue())

        batch_buffer = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(batch_buffer):
            run_stage1_batch.stage1_batch_main(["--help"])
        self.assertNotIn("--group-directory-map", batch_buffer.getvalue())

    def test_stage1_smoke_without_group_directory_map_writes_required_artifacts(self):
        root = self._tmp_dir()
        excel_path = root / "PACG_late.xlsx"
        self._write_excel(excel_path, [["CaseAlpha", "od", 0, 55]])
        patient_dir = root / "data" / "PACG_late" / "CaseAlpha"
        originals_dir = patient_dir / "originals"
        weicai_dir = patient_dir / "weicai"
        originals_dir.mkdir(parents=True, exist_ok=True)
        weicai_dir.mkdir(parents=True, exist_ok=True)

        for index in range(1, 13):
            stem = f"CaseAlpha_OD_OCT图_{index}"
            Image.fromarray(np.full((24, 32, 3), 32 + index, dtype=np.uint8)).save(originals_dir / f"{stem}.jpg")
            Image.fromarray(np.full((24, 32, 3), 64 + index, dtype=np.uint8)).save(weicai_dir / f"{stem}.png")

        segmentation = np.zeros((12, 24, 32), dtype=np.uint8)

        def fake_structural_slice(slice_case, mask_2d, original_image, scan_index):
            return {
                "stem": slice_case.slice_stem,
                "slice_stem": slice_case.slice_stem,
                "filename": slice_case.filename,
                "case_key": slice_case.case_key,
                "scan_index": slice_case.scan_index,
                "scan_id": f"OCT-0_{scan_index}",
                "scan_type": "radial",
                "image_shape": list(slice_case.image_shape),
                "ilm": [[0, 1], [1, 1]],
                "rnfl_top": [[0, 1], [1, 1]],
                "rnfl_bottom": [[0, 2], [1, 2], [2, 2]],
                "bmo_endpoints": {"left": [0, 2], "right": [2, 2]},
                "bmo_source": "segmentation",
                "left_endpoint_auto": [0, 2],
                "right_endpoint_auto": [2, 2],
                "auto_confidence_flag": "high",
                "auto_confidence_score": 0.95,
                "auto_confidence_reason": "ok",
                "endpoint_diagnostics": {"scan_index": scan_index},
            }

        with mock.patch("oct_onh.export_coordinates.verify_workflow_dependencies", return_value={"torch": True, "nnunetv2": True}), \
             mock.patch("oct_onh.export_coordinates._resolve_workflow_weights_path", return_value=root / "weights" / "model" / "nnUNet_plans"), \
             mock.patch("oct_onh.export_coordinates._prepare_inference_image_stack", return_value=([np.zeros((24, 32), dtype=np.uint8)] * 12, [{"normalized": True}] * 12)), \
             mock.patch("oct_onh.export_coordinates._run_inference_on_image_stack", return_value=segmentation), \
             mock.patch("oct_onh.export_coordinates._extract_workflow_structural_slice", side_effect=fake_structural_slice), \
             mock.patch("oct_onh.export_coordinates._render_qc_image", return_value=None):
            result = execute_stage1_batch(
                excel_files=[str(excel_path)],
                group_root=str(root / "data"),
                nnunet_results_root=str(root / "weights"),
                stage1_root_template=str(root / "runs" / "stage1" / "{case_id}"),
                stage2_root_template=str(root / "runs" / "stage2" / "{case_id}"),
            )

        self.assertEqual(result["failure_count"], 0)
        case_entry = result["cases"][0]
        stage1_root = Path(case_entry["stage1_root"])
        self.assertTrue((stage1_root / "stage1_results.json").exists())
        self.assertTrue((stage1_root / "review_bundle").exists())
        self.assertTrue((stage1_root / "low_conf_summary.json").exists())

        stage1_results = json.loads((stage1_root / "stage1_results.json").read_text(encoding="utf-8"))
        self.assertEqual(stage1_results["case_id"], "PACG_late__CaseAlpha__R")
        self.assertEqual(stage1_results["laterality"], "R")
        self.assertEqual(stage1_results["diagnosis"], "PACG")
        self.assertEqual(stage1_results["stage"], "late")

    @staticmethod
    def _write_excel(path: Path, data_rows: list[list]):
        workbook = Workbook()
        worksheet = workbook.active
        worksheet.title = "Sheet1"
        worksheet.append(["姓名", "眼别", "男0/女1", "年龄"])
        for row in data_rows:
            worksheet.append(row)
        workbook.save(path)

    @staticmethod
    def _tmp_root():
        path = Path.cwd() / "cache" / "tmp"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @classmethod
    def _tmp_dir(cls):
        path = cls._tmp_root() / "cloud_stability_tests" / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == "__main__":
    unittest.main()
