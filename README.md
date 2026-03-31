# OCT-ONH 512 Volume Pipeline

This worktree is dedicated to a single workflow:

Excel manifest with `disc_I` / `disc_U`
-> resolve one 512-slice DICOM volume per case
-> crop the requested disc-range B-scans
-> run nnUNet inference
-> retain only BMO + ILM geometry
-> write `volume_geometry_ready.json`
-> derive `volume_geometry_aligned.json`
-> write three QC views (`top`, `oblique`, `side`)
-> stop

The repository no longer exposes the legacy 12-radial runtime path, manual review bundle generation, Labelme review flow, or Stage2 propagation path.

## Main entry points

- `run_stage1.py`
- `run_stage1_batch.py`

## Required inputs

- Excel workbooks with supported group basenames such as `PACG_early.xlsx`
- `disc_I` and `disc_U` columns populated for every manifest row you intend to process
- A group directory under `OCT_DATA_ROOT` containing one matching `.dcm` volume per manifest case
- nnUNet weights under `OCT_WEIGHTS_ROOT/model/nnUNet_plans`

## Main outputs

- `runs/stage1/{case_id}/stage1_results.json`
- `runs/stage1/{case_id}/volume_geometry_ready.json`
- `runs/stage1/{case_id}/volume_geometry_aligned.json`
- `runs/stage1/{case_id}/volume_geometry_qc_top.png`
- `runs/stage1/{case_id}/volume_geometry_qc_oblique.png`
- `runs/stage1/{case_id}/volume_geometry_qc_side.png`
- `runs/stage1_batch_manifest.json`

## Copyright notice

EyeNED OCT-ONH segmentation and feature extraction
Copyright (C) 2024 Erasmus MC
