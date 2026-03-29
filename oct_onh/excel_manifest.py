import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from openpyxl import load_workbook


MEANINGFUL_COLUMNS = {
    '姓名': 'patient_name',
    '眼别': 'laterality',
    '男0/女1': 'sex_code',
    '年龄': 'age',
    'cct': 'cct',
    '图像信号强度': 'signal_strength',
    '中央前房深度（AD）': 'ad',
    '眼轴': 'axial_length',
    'md': 'md',
    'psd': 'psd',
    'VFI%': 'vfi',
}

FORWARD_FILL_COLUMNS = ('姓名', '男0/女1', '年龄')
CASE_ID_UNSAFE_PATTERN = re.compile(r'[<>:"/\\\\|?*\\x00-\\x1f]')
LATERALITY_MAP = {
    'od': 'R',
    'os': 'L',
}
GROUP_KEY_MAP = {
    ('PACG', 'early'): 'PACG_early',
    ('PACG', 'middle'): 'PACG_middle',
    ('PACG', 'late'): 'PACG_late',
    ('POAG', 'early'): 'POAG_early',
    ('POAG', 'middle'): 'POAG_middle',
    ('POAG', 'late'): 'POAG_late',
    ('normal', 'control'): 'normal_control',
}
DISEASE_PATTERN = re.compile(r'^(PACG|POAG)\s*[（(]\s*(早|中|晚)\s*[)）]\s*$')
CONTROL_PATTERN = re.compile(r'^正常组\s*$')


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
    diagnosis: str
    stage: str
    source_excel: str
    source_excel_basename: str
    source_row_index: int

    @property
    def group_key(self) -> str:
        return GROUP_KEY_MAP[(self.diagnosis, self.stage)]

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
    if value in (None, ''):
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


def _normalize_laterality(value) -> str:
    text = _coerce_text(value)
    if text is None:
        raise ExcelManifestError('Excel row missing required "眼别" value.')
    normalized = LATERALITY_MAP.get(text.lower())
    if normalized is None:
        raise ExcelManifestError(f'Unsupported "眼别" value: {value!r}. Expected od/os.')
    return normalized


def sanitize_case_id_component(value: str) -> str:
    sanitized = CASE_ID_UNSAFE_PATTERN.sub('_', value)
    sanitized = sanitized.replace('\r', '_').replace('\n', '_')
    return sanitized.strip() or '_'


def build_case_id(source_excel_basename: str, patient_name: str, laterality: str) -> str:
    return '__'.join(
        sanitize_case_id_component(component)
        for component in (source_excel_basename, patient_name, laterality)
    )


def parse_excel_basename(excel_path: str | Path) -> tuple[str, str, str]:
    path = Path(excel_path)
    basename = path.stem.strip()
    disease_match = DISEASE_PATTERN.match(basename)
    if disease_match is not None:
        diagnosis = disease_match.group(1)
        severity = disease_match.group(2)
        stage = {'早': 'early', '中': 'middle', '晚': 'late'}[severity]
        return diagnosis, stage, basename
    if CONTROL_PATTERN.match(basename):
        return 'normal', 'control', basename
    raise ExcelManifestError(
        f'Excel basename does not match allowed diagnosis/stage patterns: {basename!r} from {path}'
    )


def _discover_excel_paths(excel_files=None, excel_dir=None) -> list[Path]:
    discovered = []
    if excel_files:
        for item in excel_files:
            path = Path(item).expanduser().resolve()
            if path.suffix.lower() != '.xlsx':
                raise ExcelManifestError(f'Only .xlsx files are supported: {path}')
            if not path.exists():
                raise FileNotFoundError(f'Excel file does not exist: {path}')
            discovered.append(path)
    if excel_dir:
        root = Path(excel_dir).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f'Excel directory does not exist: {root}')
        discovered.extend(sorted(path.resolve() for path in root.glob('*.xlsx')))
    if not discovered:
        raise ExcelManifestError('No Excel files provided. Use --excel-file and/or --excel-dir.')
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
        if '姓名' in header_map.values() and '眼别' in header_map.values():
            return row_index, header_map
    raise ExcelManifestError(f'Worksheet "{worksheet.title}" is missing a recognizable header row.')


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
                if not any(value not in (None, '') for value in raw_row.values()):
                    continue
                for column_name in FORWARD_FILL_COLUMNS:
                    value = _coerce_text(raw_row.get(column_name))
                    if value is not None:
                        forward_fill_state[column_name] = value
                    elif forward_fill_state[column_name] is not None:
                        raw_row[column_name] = forward_fill_state[column_name]
                normalized_laterality = _normalize_laterality(raw_row.get('眼别'))
                patient_name = _coerce_text(raw_row.get('姓名'))
                if patient_name is None:
                    raise ExcelManifestError(
                        f'Excel row is missing required patient name after forward-fill: '
                        f'{workbook_path} row {row_index}'
                    )
                diagnosis, stage, basename = parse_excel_basename(workbook_path)
                sex_code_value = _coerce_number(raw_row.get('男0/女1'), '男0/女1', allow_float=False)
                age_value = _coerce_number(raw_row.get('年龄'), '年龄')
                manifest_row = {
                    'patient_name': patient_name,
                    'patient_id': patient_name,
                    'case_id': build_case_id(basename, patient_name, normalized_laterality),
                    'laterality': normalized_laterality,
                    'sex_code': sex_code_value,
                    'age': age_value,
                    'cct': _coerce_number(raw_row.get('cct'), 'cct'),
                    'signal_strength': _coerce_number(raw_row.get('图像信号强度'), '图像信号强度'),
                    'ad': _coerce_number(raw_row.get('中央前房深度（AD）'), '中央前房深度（AD）'),
                    'axial_length': _coerce_number(raw_row.get('眼轴'), '眼轴'),
                    'md': _coerce_number(raw_row.get('md'), 'md'),
                    'psd': _coerce_number(raw_row.get('psd'), 'psd'),
                    'vfi': _coerce_number(raw_row.get('VFI%'), 'VFI%'),
                    'diagnosis': diagnosis,
                    'stage': stage,
                    'source_excel': str(workbook_path),
                    'source_excel_basename': basename,
                    'source_row_index': row_index,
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
            if payload['case_id'] in case_ids:
                raise ExcelManifestError(f'Duplicate case_id generated from Excel manifest: {payload["case_id"]}')
            case_ids.add(payload['case_id'])
            manifest_rows.append(ManifestCase(**payload))
    if not manifest_rows:
        raise ExcelManifestError('No manifest rows discovered in Excel input.')
    return manifest_rows


def parse_group_directory_map(value) -> dict | None:
    if value in (None, ''):
        return None
    if isinstance(value, dict):
        return {str(key): str(item) for key, item in value.items()}
    text = str(value).strip()
    if not text:
        return None
    candidate_path = Path(text).expanduser()
    if candidate_path.exists():
        payload = json.loads(candidate_path.read_text(encoding='utf-8'))
        if not isinstance(payload, dict):
            raise ExcelManifestError(f'group_directory_map file must contain a JSON object: {candidate_path}')
        return {str(key): str(item) for key, item in payload.items()}
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ExcelManifestError('group_directory_map JSON must decode to an object.')
    return {str(key): str(item) for key, item in payload.items()}


def resolve_excel_inputs(cli_excel_files, cli_excel_dir, config: dict) -> tuple[list[str] | None, str | None]:
    excel_files = None
    if cli_excel_files:
        excel_files = cli_excel_files
    elif config.get('excel_files'):
        excel_files = list(config['excel_files'])
    elif os.environ.get('OCT_ONH_EXCEL_FILES'):
        excel_files = [item for item in os.environ['OCT_ONH_EXCEL_FILES'].split(os.pathsep) if item]

    excel_dir = None
    if cli_excel_dir is not None:
        excel_dir = cli_excel_dir
    elif config.get('excel_dir') is not None:
        excel_dir = config.get('excel_dir')
    elif os.environ.get('OCT_ONH_EXCEL_DIR') is not None:
        excel_dir = os.environ.get('OCT_ONH_EXCEL_DIR')
    return excel_files, excel_dir
