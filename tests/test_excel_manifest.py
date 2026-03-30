import unittest
import uuid
from pathlib import Path

from openpyxl import Workbook

from oct_onh.excel_manifest import (
    COL_DISC_I,
    COL_DISC_U,
    COL_LATERALITY,
    COL_PATIENT_NAME,
    ExcelManifestError,
    load_excel_manifest,
)


class ExcelManifestTests(unittest.TestCase):
    def test_legacy_row_without_disc_columns_still_loads(self):
        workbook_path = self._tmp_root() / "PACG_late.xlsx"
        self._write_workbook(
            workbook_path,
            headers=[COL_PATIENT_NAME, COL_LATERALITY],
            rows=[["Alice", "od"]],
        )

        cases = load_excel_manifest(excel_files=[workbook_path])

        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertEqual(case.patient_name, "Alice")
        self.assertIsNone(case.disc_i)
        self.assertIsNone(case.disc_u)
        self.assertIsNone(case.disc_slice_start)
        self.assertIsNone(case.disc_slice_end)

    def test_disc_range_is_normalized_when_both_columns_present(self):
        workbook_path = self._tmp_root() / "PACG_late.xlsx"
        self._write_workbook(
            workbook_path,
            headers=[COL_PATIENT_NAME, COL_LATERALITY, COL_DISC_I, COL_DISC_U],
            rows=[["Alice", "od", 120, 80]],
        )

        case = load_excel_manifest(excel_files=[workbook_path])[0]

        self.assertEqual(case.disc_i, 120)
        self.assertEqual(case.disc_u, 80)
        self.assertEqual(case.disc_slice_start, 80)
        self.assertEqual(case.disc_slice_end, 120)

    def test_incomplete_disc_range_raises_row_specific_error(self):
        workbook_path = self._tmp_root() / "PACG_late.xlsx"
        self._write_workbook(
            workbook_path,
            headers=[COL_PATIENT_NAME, COL_LATERALITY, COL_DISC_I, COL_DISC_U],
            rows=[["Alice", "od", 120, None]],
        )

        with self.assertRaisesRegex(ExcelManifestError, r"Incomplete disc slice range.*row 2"):
            load_excel_manifest(excel_files=[workbook_path])

    def test_non_numeric_disc_value_raises_column_specific_error(self):
        workbook_path = self._tmp_root() / "PACG_late.xlsx"
        self._write_workbook(
            workbook_path,
            headers=[COL_PATIENT_NAME, COL_LATERALITY, COL_DISC_I, COL_DISC_U],
            rows=[["Alice", "od", 120, "abc"]],
        )

        with self.assertRaisesRegex(ExcelManifestError, r'Invalid "disc_U" value.*row 2.*abc'):
            load_excel_manifest(excel_files=[workbook_path])

    @staticmethod
    def _write_workbook(path: Path, headers: list[str], rows: list[list]):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(headers)
        for row in rows:
            sheet.append(row)
        path.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(path)
        workbook.close()

    @staticmethod
    def _tmp_root() -> Path:
        path = Path.cwd() / "cache" / "tmp" / "excel_manifest_tests" / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == "__main__":
    unittest.main()
