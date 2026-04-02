# OCT-ONH 512 Volume Pipeline

This worktree is dedicated to a single workflow:

Excel manifest with `disc_I` / `disc_U`
-> resolve one 512-slice DICOM volume per case
-> crop the requested disc-range B-scans
-> run nnUNet inference
-> retain only BMO + ILM geometry
-> write `volume_geometry_ready.json`
-> derive `volume_geometry_aligned.json`
-> export `onh3d_case.json`
-> write three QC views (`top`, `oblique`, `side`)
-> stop

The repository no longer exposes the legacy 12-radial runtime path, manual review bundle generation, Labelme review flow, or Stage2 propagation path.

## Main entry points

- `run_stage1.py`
- `run_stage1_batch.py`
- `scripts/setup_stage12_env.sh`
- `scripts/run_stage1_512.sh`

## Required inputs

- Excel workbooks with supported group basenames such as `PACG_early.xlsx`
- `disc_I` and `disc_U` columns populated for every manifest row you intend to process
- A group directory under `OCT_DATA_ROOT` containing one matching `.dcm` volume per manifest case
- nnUNet weights under `OCT_WEIGHTS_ROOT/model/nnUNet_plans`

## Main outputs

- `runs/stage1/{case_id}/stage1_results.json`
- `runs/stage1/{case_id}/volume_geometry_ready.json`
- `runs/stage1/{case_id}/volume_geometry_aligned.json`
- `runs/stage1/{case_id}/onh3d_case.json`
- `runs/stage1/{case_id}/volume_geometry_qc_top.png`
- `runs/stage1/{case_id}/volume_geometry_qc_oblique.png`
- `runs/stage1/{case_id}/volume_geometry_qc_side.png`
- `runs/stage1_batch_manifest.json`

## Stage3 Handoff

`onh3d_case.json` is the preferred Stage3 input and the canonical Stage1/2 to Stage3 handoff artifact.

Use the other files as follows:

- `volume_geometry_ready.json`: pre-fit geometry source artifact used inside Stage1/2
- `volume_geometry_aligned.json`: post-fit alignment artifact used to derive canonical geometry and QC
- `onh3d_case.json`: canonical geometry artifact that Stage3 should read directly
- `volume_geometry_qc_*.png`: diagnostic QC views only
- `stage1_results.json`: run summary and artifact index, not the canonical geometry payload

`onh3d_case.json` export status semantics:

- `complete`: verified physical spacing was available and canonical millimeter geometry was emitted
- `unavailable_unverified_physical_spacing`: Stage1/2 did not have verified physical spacing, so canonical millimeter geometry was not emitted

## Cloud Setup

Minimal cloud setup:

```bash
git clone <repo>
cd OCT-ONH-main
bash scripts/setup_stage12_env.sh
```

This creates or reuses `.venv`, installs the Stage1/2 runtime dependencies, and runs `pip install -e .`.

## Cloud Run

Preferred one-click run:

```bash
bash scripts/run_stage1_512.sh --config configs/stage1_512.example.json --excel-dir /path/to/excels
```

You can also override roots with environment variables before running:

```bash
export OCT_DATA_ROOT=/path/to/data
export OCT_WEIGHTS_ROOT=/path/to/weights
export OCT_OUTPUT_ROOT=/path/to/runs
bash scripts/run_stage1_512.sh --config configs/stage1_512.example.json --excel-file /path/to/PACG_early.xlsx
```

Per-case canonical output can then be found at:

```text
${OCT_OUTPUT_ROOT}/stage1/{case_id}/onh3d_case.json
```

## Copyright notice

EyeNED OCT-ONH segmentation and feature extraction
Copyright (C) 2024 Erasmus MC
