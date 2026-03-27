# 运行时间记录说明

本目录专门整理全量 baseline 的运行时间信息，来源于:

- `outputs/baseline_full_20260326_195429`

## 文件说明

- `time_details.csv`
  - 每一次实验运行的时间明细
  - 共 120 行
  - 包含数据集、seed、实验方法、总耗时 `time_total_sec`、阶段耗时 `stage_times`

- `time_summary.csv`
  - 按 `数据集 + 实验方法` 聚合后的时间汇总
  - 共 40 行
  - 包含平均耗时 `time_mean`、耗时标准差 `time_std`
  - 同时保留 `best_mean`、`best_std` 便于一起看“速度-质量”关系

## 当前项目已经记录运行时间

- 单次运行总时间: `time_total_sec`
- 单次运行阶段时间: `stage_times`
- 聚合平均时间: `time_mean`
- 聚合时间波动: `time_std`

## 推荐后续用途

- 如果只是交 baseline: 直接使用 `time_summary.csv`
- 如果后续要和并行版做对比: 保留 `time_details.csv`，便于按 seed 精确比较 speedup
