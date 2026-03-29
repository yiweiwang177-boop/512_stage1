# Workflow Config Notes

主链入口：

- `run_stage1.py`
- `run_stage2.py`
- `run_stage1_batch.py`
- `run_stage2_batch.py`

路径解析优先级：

1. CLI 参数
2. `--config` JSON
3. 环境变量
4. repo 内安全默认值

推荐云端环境变量：

- `OCT_DATA_ROOT`
- `OCT_WEIGHTS_ROOT`
- `OCT_OUTPUT_ROOT`

推荐目录约定：

- 输入数据根目录：`OCT_DATA_ROOT`
- 权重根目录：`OCT_WEIGHTS_ROOT`
- 输出根目录：`OCT_OUTPUT_ROOT`

Stage1 当前主链是 Excel 驱动：

- Excel 通过 `--excel-file` 或 `--excel-dir`
- 图像通过 `--group-root` 或 `OCT_DATA_ROOT`
- `group_directory_map` 推荐显式提供真实数据目录映射

当前输入约定：

- `originals/` 仅接受 `.jpg/.jpeg`
- `weicai/` 仅接受 `.png`
- `metadata/` 可选
- 同一目标眼必须恰好 12 张
- `scan_index` 仅来自尾部 `_OCT图_<number>`

当前输出约定：

- `${OCT_OUTPUT_ROOT}/stage1/{case_id}`，默认回落到 `runs/stage1/{case_id}`
- `${OCT_OUTPUT_ROOT}/stage2/{case_id}`，默认回落到 `runs/stage2/{case_id}`
- batch manifest 默认写到 `${OCT_OUTPUT_ROOT}`，默认回落到 `runs/`

本目录中的 `workflow.config.example.json` 展示的是云端/本地都可用的最小配置模板。
