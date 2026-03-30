import unittest
import uuid
from pathlib import Path

from oct_onh.excel_manifest import ManifestCase
from oct_onh.volume_case_resolver import VolumeCaseResolutionError, resolve_volume_case


class VolumeCaseResolverTests(unittest.TestCase):
    def test_unique_dicom_match_resolves_path_and_disc_range(self):
        root = self._tmp_root()
        group_dir = root / "PACG_late"
        group_dir.mkdir(parents=True, exist_ok=True)
        target = group_dir / "Alice_OD_volume_001.dcm"
        target.write_bytes(b"test")
        (group_dir / "Bob_OS_volume_001.dcm").write_bytes(b"test")

        resolved = resolve_volume_case(self._manifest_case(), root)

        self.assertEqual(resolved.dicom_path, target.resolve())
        self.assertEqual(resolved.disc_slice_start, 80)
        self.assertEqual(resolved.disc_slice_end, 120)
        self.assertEqual(resolved.matching_mode, "filename_tokens_v1")

    def test_no_candidate_found_raises_explicit_error(self):
        root = self._tmp_root()
        group_dir = root / "PACG_late"
        group_dir.mkdir(parents=True, exist_ok=True)
        (group_dir / "Bob_OS_volume_001.dcm").write_bytes(b"test")

        with self.assertRaisesRegex(VolumeCaseResolutionError, r"No candidate DICOM found.*Alice.*PACG_late"):
            resolve_volume_case(self._manifest_case(), root)

    def test_multiple_candidates_raise_explicit_error(self):
        root = self._tmp_root()
        group_dir = root / "PACG_late"
        group_dir.mkdir(parents=True, exist_ok=True)
        (group_dir / "Alice_OD_scan_a.dcm").write_bytes(b"test")
        (group_dir / "Alice_OD_scan_b.dcm").write_bytes(b"test")

        with self.assertRaisesRegex(VolumeCaseResolutionError, r"Multiple candidate DICOM files found.*Alice_OD_scan_a.dcm"):
            resolve_volume_case(self._manifest_case(), root)

    def test_missing_disc_range_raises_explicit_error(self):
        root = self._tmp_root()
        group_dir = root / "PACG_late"
        group_dir.mkdir(parents=True, exist_ok=True)
        (group_dir / "Alice_OD_volume_001.dcm").write_bytes(b"test")

        with self.assertRaisesRegex(VolumeCaseResolutionError, r'requires both "disc_I" and "disc_U"'):
            resolve_volume_case(self._manifest_case(disc_slice_start=None, disc_slice_end=None), root)

    def test_laterality_disambiguates_same_patient_both_eyes(self):
        root = self._tmp_root()
        group_dir = root / "PACG_late"
        group_dir.mkdir(parents=True, exist_ok=True)
        right_eye = group_dir / "Alice_OD_volume_001.dcm"
        left_eye = group_dir / "Alice_OS_volume_001.dcm"
        right_eye.write_bytes(b"test")
        left_eye.write_bytes(b"test")

        resolved_left = resolve_volume_case(self._manifest_case(laterality="L"), root)
        resolved_right = resolve_volume_case(self._manifest_case(laterality="R"), root)

        self.assertEqual(resolved_left.dicom_path, left_eye.resolve())
        self.assertEqual(resolved_right.dicom_path, right_eye.resolve())

    def test_laterality_token_families_include_r_l_and_chinese(self):
        root = self._tmp_root()
        group_dir = root / "PACG_late"
        group_dir.mkdir(parents=True, exist_ok=True)
        left_eye = group_dir / "Alice_\u5de6\u773c_volume_001.dcm"
        right_eye = group_dir / "Alice_r_volume_001.dcm"
        left_eye.write_bytes(b"test")
        right_eye.write_bytes(b"test")

        resolved_left = resolve_volume_case(self._manifest_case(laterality="os"), root)
        resolved_right = resolve_volume_case(self._manifest_case(laterality="od"), root)

        self.assertEqual(resolved_left.dicom_path, left_eye.resolve())
        self.assertEqual(resolved_right.dicom_path, right_eye.resolve())

    @staticmethod
    def _manifest_case(**overrides) -> ManifestCase:
        payload = {
            "patient_name": "Alice",
            "patient_id": "Alice",
            "case_id": "PACG_late__Alice__R",
            "laterality": "R",
            "sex_code": None,
            "age": None,
            "cct": None,
            "signal_strength": None,
            "ad": None,
            "axial_length": None,
            "md": None,
            "psd": None,
            "vfi": None,
            "group_key": "PACG_late",
            "diagnosis": "PACG",
            "stage": "late",
            "source_excel": "C:/tmp/PACG_late.xlsx",
            "source_excel_basename": "PACG_late",
            "source_row_index": 2,
            "disc_i": 120,
            "disc_u": 80,
            "disc_slice_start": 80,
            "disc_slice_end": 120,
        }
        payload.update(overrides)
        return ManifestCase(**payload)

    @staticmethod
    def _tmp_root() -> Path:
        path = Path.cwd() / "cache" / "tmp" / "volume_case_resolver_tests" / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
        return path


if __name__ == "__main__":
    unittest.main()
