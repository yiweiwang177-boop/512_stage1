# Example Case Skeleton

This case is a placeholder skeleton for the refactored Stage1/Stage2 workflow.

You still need to manually add:

- `input/originals/*.png`: raw original B-scan images used for Stage1 inference
- `input/weicai/*.png`: review bundle images copied into Labelme review package
- `input/metadata/*.json`: optional per-scan metadata files with BMO candidate information
- `../../weights/model/nnUNet_plans/...`: nnUNet model checkpoints and plans

Pairing and ordering rules:

- `originals/` and `weicai/` must match by exact full filename
- every slice filename must end with `_OCT图_<number>.png`
- valid slice numbers are exactly `1..12`

Expected workflow:

1. Put real inputs into `input/`
2. Run `python run_stage1.py --input-root cases/example_case/input --stage1-root cases/example_case/artifacts/stage1 --nnunet-results-root weights`
3. Edit `cases/example_case/artifacts/stage1/review_bundle/*.json` in Labelme
4. Run `python run_stage2.py --stage1-root cases/example_case/artifacts/stage1 --stage2-root cases/example_case/artifacts/stage2 --review-complete`
5. For many cases, use `python run_stage1_batch.py --cases-root cases --nnunet-results-root weights`
6. Then use `python run_stage2_batch.py --cases-root cases`
