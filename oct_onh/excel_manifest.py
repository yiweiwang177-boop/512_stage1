import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from openpyxl import load_workbook


COL_PATIENT_NAME = "\u59d3\u540d"
COL_LATERALITY = "\u773c\u522b"
COL_SEX_CODE = "\u75370/\u59731"
COL_AGE = "\u5e74\u9f84"
COL_SIGNAL_STRENGTH = "\u56fe\u50cf\u4fe1\u53f7\u5f3a\u5ea6"
COL_AD = "\u4e2d\u592e\u524d\u623f\u6df1\u5ea6\uff08AD\uff09"
COL_AXIAL_LENGTH = "\u773c\u8f74"
COL_DISC_I = "disc_I"
COL_DISC_U = "disc_U"

MEANINGFUL_COLUMNS = {
    COL_PATIENT_NAME: "patient_name",
    COL_LATERALITY: "laterality",
    COL_SEX_CODE: "sex_code",
    COL_AGE: "age",
    "cct": "cct",
    COL_SIGNAL_STRENGTH: "signal_strength",
    COL_AD: "ad",
    COL_AXIAL_LENGTH: "axial_length",
    "md": "md",
    "psd": "psd",
    "VFI%": "vfi",
    COL_DISC_I: "disc_i",
    COL_DISC_U: "disc_u",
}

FORWARD_FILL_COLUMNS = (COL_PATIENT_NAME, COL_SEX_CODE, COL_AGE)
CASE_ID_UNSAFE_PATTERN = re.compile(r'[<>:"/\\\\|?*\x00-\x1f]')
LATERALITY_MAP = {
    "od": "R",
    "os": "L",
}
GROUP_BASENAME_MAP = {
    "PACG_late": ("PACG", "late"),
    "PACG_early": ("PACG", "early"),
    "PACG_middle": ("PACG", "middle"),
    "POAG_late": ("POAG", "late"),
    "POAG_early": ("POAG", "early"),
    "POAG_middle": ("POAG", "middle"),
    "normal_control": ("normal", "control"),
}
SUPPORTED_GROUP_KEYS = tuple(GROUP_BASENAME_MAP.keys())


class ExcelManifestError(ValueError):
    pass


@dataclass(frozen=True)
class ManifestCase:
    patient_name: str
    patient_id: str
    case_id: str
    laterality: str
    sex_code: int | None
    age: int | float | None
    cct: float | None
    signal_strength: float | None
    ad: float | None
    axial_length: float | None
    md: float | None
    psd: float | None
    vfi: float | None
    group_key: str
    diagnosis: str
    stage: str
    source_excel: str
    source_excel_basename: str
    source_row_index: int
    disc_i: int | None = None
    disc_u: int | None = None
    disc_slice_start: int | None = None
    disc_slice_end: int | None = None

    def asdict(self) -> dict:
        return asdict(self)


def _coerce_text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip()
        return normalized or None
    normalized = str(value).strip()
    return normalized or None


def _coerce_number(value, field_name: str, allow_float: bool = True):
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ExcelManifestError(f'Invalid boolean value for "{field_name}": {value}')
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return float(value) if allow_float else int(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as exc:
        raise ExcelManifestError(f'Invalid numeric value for "{field_name}": {value!r}') from exc
    if number.is_integer():
        return int(number)
    return number if allow_float else int(number)


def _coerce_integer(value, field_name: str):
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ExcelManifestError(f'Invalid boolean value for "{field_name}": {value}')
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise ExcelManifestError(f'Invalid integer value for "{field_name}": {value!r}')
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as exc:
        raise ExcelManifestError(f'Invalid integer value for "{field_name}": {value!r}') from exc
    if not number.is_integer():
        raise ExcelManifestError(f'Invalid integer value for "{field_name}": {value!r}')
    return int(number)


def _normalize_laterality(value) -> str:
    text = _coerce_text(value)
    if text is None:
        raise ExcelManifestError(f'Excel row missing required "{COL_LATERALITY}" value.')
    normalized = LATERALITY_MAP.get(text.lower())
    if normalized is None:
        raise ExcelManifestError(f'Unsupported "{COL_LATERALITY}" value: {value!r}. Expected od/os.')
    return normalized


def sanitize_case_id_component(value: str) -> str:
    sanitized = CASE_ID_UNSAFE_PATTERN.sub("_", value)
    sanitized = sanitized.replace("\r", "_").replace("\n", "_")
    return sanitized.strip() or "_"


def build_case_id(source_excel_basename: str, patient_name: str, laterality: str) -> str:
    return "__".join(
        sanitize_case_id_component(component)
        for component in (source_excel_basename, patient_name, laterality)
    )


def parse_excel_group(excel_path: str | Path) -> tuple[str, str, str, str]:
    path = Path(excel_path)
    basename = path.stem.strip()
    if basename in GROUP_BASENAME_MAP:
        diagnosis, stage = GROUP_BASENAME_MAP[basename]
        return diagnosis, stage, basename, basename
    raise ExcelManifestError(
        "Unsupported Excel basename for group resolution: "
        f"path={path}, basename={basename!r}, supported_groups={list(SUPPORTED_GROUP_KEYS)}"
    )


def parse_excel_basename(excel_path: str | Path) -> tuple[str, str, str]:
    diagnosis, stage, _group_key, basename = parse_excel_group(excel_path)
    return diagnosis, stage, basename


def _discover_excel_paths(excel_files=None, excel_dir=None) -> list[Path]:
    discovered = []
    if excel_files:
        for item in excel_files:
            path = Path(item).expanduser().resolve()
            if path.suffix.lower() != ".xlsx":
                raise ExcelManifestError(f"Only .xlsx files are supported: {path}")
            if not path.exists():
                raise FileNotFoundError(f"Excel file does not exist: {path}")
            discovered.append(path)
    if excel_dir:
        root = Path(excel_dir).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Excel directory does not exist: {root}")
        discovered.extend(sorted(path.resolve() for path in root.glob("*.xlsx")))
    if not discovered:
        raise ExcelManifestError("No Excel files provided. Use --excel-file and/or --excel-dir.")
    deduped = []
    seen = set()
    for path in discovered:
        if path not in seen:
            deduped.append(path)
            seen.add(path)
    return deduped


def _find_header_row(worksheet) -> tuple[int, dict[int, str]]:
    for row_index, row in enumerate(worksheet.iter_rows(values_only=True), start=1):
        normalized_values = [_coerce_text(value) for value in row]
        if not normalized_values:
            continue
        header_map = {}
        for column_index, value in enumerate(normalized_values):
            if value in MEANINGFUL_COLUMNS:
                header_map[column_index] = value
        if COL_PATIENT_NAME in header_map.values() and COL_LATERALITY in header_map.values():
            return row_index, header_map
    raise ExcelManifestError(f'Worksheet "{worksheet.title}" is missing a recognizable header row.')


def _has_cell_value(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _parse_disc_slice_range(raw_row: dict, workbook_path: Path, row_index: int) -> dict:
    raw_disc_i = raw_row.get(COL_DISC_I)
    raw_disc_u = raw_row.get(COL_DISC_U)
    has_disc_i = _has_cell_value(raw_disc_i)
    has_disc_u = _has_cell_value(raw_disc_u)
    if not has_disc_i and not has_disc_u:
        return {
            "disc_i": None,
            "disc_u": None,
            "disc_slice_start": None,
            "disc_slice_end": None,
        }
    if has_disc_i != has_disc_u:
        raise ExcelManifestError(
            f'Incomplete disc slice range in {workbook_path} row {row_index}: '
            f'both "{COL_DISC_I}" and "{COL_DISC_U}" must be populated together.'
        )
    try:
        disc_i = _coerce_integer(raw_disc_i, COL_DISC_I)
    except ExcelManifestError as exc:
        raise ExcelManifestError(
            f'Invalid "{COL_DISC_I}" value in {workbook_path} row {row_index}: {raw_disc_i!r}'
        ) from exc
    try:
        disc_u = _coerce_integer(raw_disc_u, COL_DISC_U)
    except ExcelManifestError as exc:
        raise ExcelManifestError(
            f'Invalid "{COL_DISC_U}" value in {workbook_path} row {row_index}: {raw_disc_u!r}'
        ) from exc
    return {
        "disc_i": disc_i,
        "disc_u": disc_u,
        "disc_slice_start": min(disc_i, disc_u),
        "disc_slice_end": max(disc_i, disc_u),
    }


def _extract_sheet_rows(workbook_path: Path) -> list[dict]:
    workbook = load_workbook(workbook_path, data_only=True, read_only=True)
    rows = []
    try:
        for worksheet in workbook.worksheets:
            header_row_index, header_map = _find_header_row(worksheet)
            forward_fill_state = {column: None for column in FORWARD_FILL_COLUMNS}
            for row_index, row in enumerate(
                worksheet.iter_rows(min_row=header_row_index + 1, values_only=True),
                start=header_row_index + 1,
            ):
                raw_row = {header: row[column_index] for column_index, header in header_map.items()}
                if not any(value not in (None, "") for value in raw_row.values()):
                    continue
                for column_name in FORWARD_FILL_COLUMNS:
                    value = _coerce_text(raw_row.get(column_name))
                    if value is not None:
                        forward_fill_state[column_name] = value
                    elif forward_fill_state[column_name] is not None:
                        raw_row[column_name] = forward_fill_state[column_name]
                normalized_laterality = _normalize_laterality(raw_row.get(COL_LATERALITY))
                patient_name = _coerce_text(raw_row.get(COL_PATIENT_NAME))
                if patient_name is None:
                    raise ExcelManifestError(
                        f"Excel row is missing required patient name after forward-fill: {workbook_path} row {row_index}"
                    )
                diagnosis, stage, group_key, basename = parse_excel_group(workbook_path)
                disc_range = _parse_disc_slice_range(raw_row, workbook_path, row_index)
                manifest_row = {
                    "patient_name": patient_name,
                    "patient_id": patient_name,
                    "case_id": build_case_id(basename, patient_name, normalized_laterality),
                    "laterality": normalized_laterality,
                    "sex_code": _coerce_number(raw_row.get(COL_SEX_CODE), COL_SEX_CODE, allow_float=False),
                    "age": _coerce_number(raw_row.get(COL_AGE), COL_AGE),
                    "cct": _coerce_number(raw_row.get("cct"), "cct"),
                    "signal_strength": _coerce_number(raw_row.get(COL_SIGNAL_STRENGTH), COL_SIGNAL_STRENGTH),
                    "ad": _coerce_number(raw_row.get(COL_AD), COL_AD),
                    "axial_length": _coerce_number(raw_row.get(COL_AXIAL_LENGTH), COL_AXIAL_LENGTH),
                    "md": _coerce_number(raw_row.get("md"), "md"),
                    "psd": _coerce_number(raw_row.get("psd"), "psd"),
                    "vfi": _coerce_number(raw_row.get("VFI%"), "VFI%"),
                    "group_key": group_key,
                    "diagnosis": diagnosis,
                    "stage": stage,
                    "source_excel": str(workbook_path),
                    "source_excel_basename": basename,
                    "source_row_index": row_index,
                    **disc_range,
                }
                rows.append(manifest_row)
    finally:
        workbook.close()
    return rows


def load_excel_manifest(excel_files=None, excel_dir=None) -> list[ManifestCase]:
    excel_paths = _discover_excel_paths(excel_files=excel_files, excel_dir=excel_dir)
    manifest_rows = []
    case_ids = set()
    for workbook_path in excel_paths:
        for payload in _extract_sheet_rows(workbook_path):
            if payload["case_id"] in case_ids:
                raise ExcelManifestError(f'Duplicate case_id generated from Excel manifest: {payload["case_id"]}')
            case_ids.add(payload["case_id"])
            manifest_rows.append(ManifestCase(**payload))
    if not manifest_rows:
        raise ExcelManifestError("No manifest rows discovered in Excel input.")
    return manifest_rows


def parse_group_directory_map(value) -> dict | None:
    if value in (None, ""):
        return None
    if isinstance(value, dict):
        return {str(key): str(item) for key, item in value.items()}
    text = str(value).strip()
    if not text:
        return None
    candidate_path = Path(text).expanduser()
    if candidate_path.exists():
        payload = json.loads(candidate_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ExcelManifestError(f"group_directory_map file must contain a JSON object: {candidate_path}")
        return {str(key): str(item) for key, item in payload.items()}
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ExcelManifestError("group_directory_map JSON must decode to an object.")
    return {str(key): str(item) for key, item in payload.items()}


def resolve_excel_inputs(cli_excel_files, cli_excel_dir, config: dict) -> tuple[list[str] | None, str | None]:
    excel_files = None
    if cli_excel_files:
        excel_files = cli_excel_files
    elif config.get("excel_files"):
        excel_files = list(config["excel_files"])
    elif os.environ.get("OCT_ONH_EXCEL_FILES"):
        excel_files = [item for item in os.environ["OCT_ONH_EXCEL_FILES"].split(os.pathsep) if item]

    excel_dir = None
    if cli_excel_dir is not None:
        excel_dir = cli_excel_dir
    elif config.get("excel_dir") is not None:
        excel_dir = config.get("excel_dir")
    elif os.environ.get("OCT_ONH_EXCEL_DIR") is not None:
        excel_dir = os.environ.get("OCT_ONH_EXCEL_DIR")
    return excel_files, excel_dir
