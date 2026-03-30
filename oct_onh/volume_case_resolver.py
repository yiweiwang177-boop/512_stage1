import re
from dataclasses import dataclass
from pathlib import Path

from oct_onh.excel_manifest import ManifestCase


class VolumeCaseResolutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResolvedVolumeCase:
    manifest_case: ManifestCase
    group_dir: Path
    dicom_path: Path
    disc_slice_start: int
    disc_slice_end: int
    matching_mode: str = "filename_tokens_v1"


def _canonical_laterality(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized in {"r", "od", "right", "右眼"}:
        return "R"
    if normalized in {"l", "os", "left", "左眼"}:
        return "L"
    raise VolumeCaseResolutionError(f"Unsupported laterality value for volume resolution: {value!r}")


def _resolve_group_directory(group_root: Path, manifest_case: ManifestCase, group_directory_map: dict | None) -> Path:
    if group_directory_map and manifest_case.group_key in group_directory_map:
        candidate = Path(group_directory_map[manifest_case.group_key]).expanduser()
        group_dir = candidate if candidate.is_absolute() else (group_root / candidate)
    else:
        group_dir = group_root / manifest_case.group_key
    group_dir = group_dir.resolve()
    if not group_dir.exists():
        raise VolumeCaseResolutionError(
            f'Group directory does not exist for group "{manifest_case.group_key}": {group_dir}'
        )
    if not group_dir.is_dir():
        raise VolumeCaseResolutionError(
            f'Group path is not a directory for group "{manifest_case.group_key}": {group_dir}'
        )
    return group_dir


def _normalize_patient_name(value: str) -> str:
    return re.sub(r"[\s_-]+", "", value).lower()


def _filename_matches_patient_name(filename_stem: str, patient_name: str) -> bool:
    return _normalize_patient_name(patient_name) in _normalize_patient_name(filename_stem)


def _filename_laterality_tokens(filename_stem: str) -> set[str]:
    lowered = filename_stem.lower()
    tokens = set()
    if "右眼" in filename_stem:
        tokens.add("R")
    if "左眼" in filename_stem:
        tokens.add("L")
    if re.search(r"(^|[^a-z0-9])od([^a-z0-9]|$)", lowered):
        tokens.add("R")
    if re.search(r"(^|[^a-z0-9])os([^a-z0-9]|$)", lowered):
        tokens.add("L")
    if re.search(r"(^|[^a-z0-9])r([^a-z0-9]|$)", lowered):
        tokens.add("R")
    if re.search(r"(^|[^a-z0-9])l([^a-z0-9]|$)", lowered):
        tokens.add("L")
    return tokens


def _filename_matches_laterality(filename_stem: str, manifest_laterality: str) -> bool:
    return _canonical_laterality(manifest_laterality) in _filename_laterality_tokens(filename_stem)


def _candidate_dicom_files(group_dir: Path) -> list[Path]:
    return sorted(
        path for path in group_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".dcm"
    )


def resolve_volume_case(
    manifest_case: ManifestCase,
    group_root,
    group_directory_map: dict | None = None,
) -> ResolvedVolumeCase:
    if manifest_case.disc_slice_start is None or manifest_case.disc_slice_end is None:
        raise VolumeCaseResolutionError(
            f'512-volume resolution requires both "disc_I" and "disc_U" for '
            f'{manifest_case.source_excel} row {manifest_case.source_row_index} '
            f'({manifest_case.patient_name}, laterality={manifest_case.laterality}, group={manifest_case.group_key}).'
        )

    group_root_path = Path(group_root).expanduser().resolve()
    group_dir = _resolve_group_directory(group_root_path, manifest_case, group_directory_map)
    dicom_files = _candidate_dicom_files(group_dir)
    matches = [
        path for path in dicom_files
        if _filename_matches_patient_name(path.stem, manifest_case.patient_name)
        and _filename_matches_laterality(path.stem, manifest_case.laterality)
    ]

    debug_context = (
        f'patient="{manifest_case.patient_name}", laterality="{manifest_case.laterality}", '
        f'group="{manifest_case.group_key}", searched_dir="{group_dir}", dcm_count={len(dicom_files)}'
    )
    if not matches:
        raise VolumeCaseResolutionError(f"No candidate DICOM found for {debug_context}.")
    if len(matches) > 1:
        candidate_names = ", ".join(path.name for path in matches)
        raise VolumeCaseResolutionError(
            f"Multiple candidate DICOM files found for {debug_context}. candidates=[{candidate_names}]"
        )

    return ResolvedVolumeCase(
        manifest_case=manifest_case,
        group_dir=group_dir,
        dicom_path=matches[0].resolve(),
        disc_slice_start=manifest_case.disc_slice_start,
        disc_slice_end=manifest_case.disc_slice_end,
    )
