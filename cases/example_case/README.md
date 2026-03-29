# Example Case Skeleton

这个目录只是占位骨架，不再代表当前主链的默认启动方式。

当前主链建议：

- Excel 驱动 Stage1
- `OCT_DATA_ROOT` 指向真实数据根目录
- `OCT_WEIGHTS_ROOT` 指向权重根目录
- `OCT_OUTPUT_ROOT` 指向输出根目录

当前输入约定：

- `originals/*.jpg` 或 `originals/*.jpeg`
- `weicai/*.png`
- `metadata/*.json` 可选

组目录规则已经内置：

- `PACG_late -> ${OCT_DATA_ROOT}/PACG_late`
- `PACG_early -> ${OCT_DATA_ROOT}/PACG_early`
- `PACG_middle -> ${OCT_DATA_ROOT}/PACG_middle`
- `POAG_late -> ${OCT_DATA_ROOT}/POAG_late`
- `POAG_early -> ${OCT_DATA_ROOT}/POAG_early`
- `POAG_middle -> ${OCT_DATA_ROOT}/POAG_middle`
- `normal_control -> ${OCT_DATA_ROOT}/normal_control`

当前主要脚本：

- `scripts/bootstrap_cloud.sh`
- `scripts/run_stage1_cloud.sh`
- `scripts/run_stage2_cloud.sh`

推荐最小流程：

1. 设置 `OCT_DATA_ROOT`、`OCT_WEIGHTS_ROOT`、`OCT_OUTPUT_ROOT`
2. 运行 `scripts/bootstrap_cloud.sh`
3. 运行 `scripts/run_stage1_cloud.sh --excel-file <your.xlsx>`
4. 在 `${OCT_OUTPUT_ROOT}/stage1/<case_id>/review_bundle/` 里完成 Labelme 复核
5. 运行 `scripts/run_stage2_cloud.sh --case-root ${OCT_OUTPUT_ROOT}/stage1/<case_id>`
