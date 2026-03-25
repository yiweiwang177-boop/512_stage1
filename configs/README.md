# Workflow Config Notes

`run_stage1.py`, `run_stage2.py`, `run_stage1_batch.py`, and `run_stage2_batch.py`
work without a required config file today.

Resolution priority is:

1. explicit CLI args
2. JSON config file via `--config`
3. environment variables
4. code defaults

Expected manual inputs for real runs:

- Stage1 input root with `originals/` and `weicai/`
- Optional `metadata/`
- nnUNet weights under `weights/model/nnUNet_plans/`
- Optional future per-environment notes or wrapper scripts

Naming/pairing rules:

- `originals/` and `weicai/` must match by exact full filename
- `scan_index` is derived only from trailing `_OCT图_<number>`
- each case must contain exactly 12 slices with scan indices `1..12`

This directory is reserved for cloud/local config templates.
