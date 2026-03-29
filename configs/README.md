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

推荐环境变量：

- `OCT_DATA_ROOT`
- `OCT_WEIGHTS_ROOT`
- `OCT_OUTPUT_ROOT`

当前云端主链约定：

- Excel 通过 `--excel-file` 或 `--excel-dir`
- 组目录规则内置，不再需要 `group_directory_map.json`
- Excel basename 只允许：
  - `PACG_late`
  - `PACG_early`
  - `PACG_middle`
  - `POAG_late`
  - `POAG_early`
  - `POAG_middle`
  - `normal_control`
- 每个 group 直接映射到 `${OCT_DATA_ROOT}/<group_key>`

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

`OCT_WEIGHTS_ROOT` 是用户侧“权重根目录”变量，在 nnUNet 运行时对应 `nnUNet_results` 根目录语义。
