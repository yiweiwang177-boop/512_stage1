# Workflow Config Notes

Primary entry points:

- `run_stage1.py`
- `run_stage1_batch.py`

Resolution priority:

1. CLI arguments
2. `--config` JSON
3. environment variables
4. repo defaults

Recommended environment variables:

- `OCT_DATA_ROOT`
- `OCT_WEIGHTS_ROOT`
- `OCT_OUTPUT_ROOT`

Current 512-only workflow contract:

- Excel arrives through `--excel-file` or `--excel-dir`
- Excel basenames must map to a supported group key such as `PACG_early`
- Each manifest row must include both `disc_I` and `disc_U`
- Each case resolves to one DICOM volume under `${OCT_DATA_ROOT}/<group_key>`
- `--max-cases` truncates manifest rows before processing starts

Current outputs:

- `${OCT_OUTPUT_ROOT}/stage1/{case_id}` with `stage1_results.json`, `volume_geometry_ready.json`, `volume_geometry_aligned.json`, and three QC PNGs
- `${OCT_OUTPUT_ROOT}/stage1_batch_manifest.json`
