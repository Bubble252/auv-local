# Goal196：水下 PPO 精度与更新性能诊断

**日期**：2026-12-04<br>
**状态**：`PROTOCOL_LOCKED`<br>
**仓库**：`settled_局部规划器_反应式`

```yaml
goal_id: Goal196
repo: settled_局部规划器_反应式
status: PROTOCOL_LOCKED
phase: PRECISION_PROFILE
created: 2026-12-04
updated: 2026-12-11
parents: []
result_doc: results/goal196_phase1_result_revalidated_20261211.md
matrix: configs/goal196/precision_profile_matrix.json
legacy: false
```

## Research Contract

```yaml
autoresearch:
  required: true
  triggers:
    - gate_fail_twice
    - no_metric_movement_after_3_fixes
    - heldout_collapse
    - seed_noise_ambiguous
  ledger: research/LEDGER.jsonl
  blockers_dir: research/blockers/
  reading_dir: research/paper_reading/
  max_outer_loops: 3
  check_command: python3 /home/bubble/水下机器人/scripts/check_research_ledger.py --goal Goal196 --goal-doc doc/goals/goal196_ppo_precision_profile_20261204.md --strict
```

## 目标和边界

诊断 Goal182 PPO 学习阶段约 33 秒的原因，并评估 TF32、BF16、FP16 与 activation
checkpoint 的速度、显存和数值风险。现有代码、配置、checkpoint、artifacts 和正式实验
只读。

## 参照资产

```text
base commit: f9be1259d94387a9a0ee71569a30dbe9671c7c71
checkpoint: /data/yhx/underwater-robotics/runs/auv-local/goal182/
  20261116-ppo-c186c74/ppo/finetune_5d_m_fixednorm_lr1e5_c3_s86201_600it/final.pt
checkpoint sha256: 2aead4c87d11e1afed42bec442b2913ba4cc35fcf905470eb08e5440647cbe77
```

## 已定夺

- [x] D1 功能基线修正为 `f9be125`。原记录 `c186c74` 无法加载实际 checkpoint；
  `f9be125` 是训练时未提交功能首次正式提交的快照。
- [x] D2 四种精度模式全部运行。
- [x] D3 Phase 1 硬门通过后进入 Phase 2。
- [x] D4 数值硬门只要求无 NaN/Inf、无梯度溢出；差异记录后人工判断。
- [x] D5 Phase 1 单次更新和 Phase 2 `learn_time` 至少下降 20%，reserved 不增加。
- [x] D6 checkpoint A/B 只测试最佳精度模式。
- [x] D7 性能门槛通过后自动运行 100-iteration 稳定性测试。
- [x] D8 基准保留诊断，最佳方案做诊断开关 A/B。
- [x] D9 允许共享少量进程；任一张 GPU 有 ≥20,000 MiB 空闲时，四模式在该卡顺序运行
  （2026-12-05 修订）。
- [x] D10 只提交并 push `experiment/goal196-precision-profile-v2`；旧 `-v1` 分支保留。

## Phase 1 文件

- `src/auv_lowlevel/batch/precision_profile.py`
- `scripts/profile_pc_ppo_precision.py`
- `scripts/run_pc_ppo_precision_matrix.py`
- `configs/goal196/precision_profile_matrix.json`
- `tests/test_precision_profile_contract.py`
- `tests/test_precision_profile_benchmark.py`
- `tests/test_precision_profile_cli.py`
- `tests/test_precision_profile_matrix.py`

## Gate

| check | threshold | failure |
|---|---|---|
| finite | 无 NaN/Inf、无梯度溢出 | `INVALID_NUMERIC` |
| speed | 单次更新中位耗时下降至少 20% | `NO_PERF_GAIN` |
| memory | GPU reserved 不增加 | `MEMORY_REGRESSION` |
| artifacts | summary/environment/command 完整 | `INVALID_ARTIFACT` |

## 非目标

- 不修改现有训练配置、算法、奖励、课程或评价协议。
- 不修改 `main`。
- 不启动正式训练或 held-out 评价。
- 不把微基准写成训练性能结论。
