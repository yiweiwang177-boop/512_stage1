# Workflow Config Notes

Primary entry points:

- `run_stage1.py`
- `run_stage1_batch.py`
- `scripts/setup_stage12_env.sh`
- `scripts/run_stage1_512.sh`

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

- `${OCT_OUTPUT_ROOT}/stage1/{case_id}` with `stage1_results.json`, `volume_geometry_ready.json`, `volume_geometry_aligned.json`, `onh3d_case.json`, and three QC PNGs
- `${OCT_OUTPUT_ROOT}/stage1_batch_manifest.json`

Canonical handoff contract:

- Stage3 should read `${OCT_OUTPUT_ROOT}/stage1/{case_id}/onh3d_case.json`
- `volume_geometry_ready.json` is the Stage1/2 pre-fit source artifact
- `volume_geometry_aligned.json` is the Stage1/2 post-fit alignment artifact
- QC PNGs are diagnostic only and are not Stage3 inputs
- `stage1_results.json` and the batch manifest are indexing/summary artifacts that help locate the canonical handoff file

Recommended example config:

- `configs/stage1_512.example.json`

Example cloud flow:

```bash
bash scripts/setup_stage12_env.sh
bash scripts/run_stage1_512.sh --config configs/stage1_512.example.json --excel-dir /path/to/excels
```

Batch manifest fields relevant to Stage3 handoff:

- `onh3d_case_path`
- `onh3d_case_export_status`
- `preferred_stage3_input_path`
- `status_path`
- `failure_path`
