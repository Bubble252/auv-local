# Goal196：水下 PPO 精度与更新性能诊断设计

**日期**：2026-12-04<br>
**状态**：`APPROVED`<br>
**范围**：性能与数值稳定性诊断

## 1. 目的

水下 Goal182 的 600-iteration 运行显示：

```text
平均采集时间：3.26 s/iteration
平均学习时间：33.06 s/iteration
平均总时间：36.32 s/iteration
GPU allocated 峰值：约 19.1 GB
GPU reserved 峰值：约 21.2 GB
```

同一 iteration 配置下，DreamWaQ 的学习阶段约 0.32 秒。当前需要确定水下 PPO 更新为何
如此昂贵，并在不改变 PPO 数学定义和既有正式实验的前提下，评估低风险性能优化空间。

本设计只回答：

1. TF32 是否已开启，开启后收益多大；
2. BF16 autocast 是否能在保持数值稳定的前提下降低学习时间和显存；
3. FP16 + GradScaler 是否值得作为最后的备选；
4. activation checkpoint 和每轮诊断各占多少时间；
5. 哪个优化组合值得进入后续 100-iteration 稳定性 screen。

## 2. 目标与非目标

### 2.1 目标

- 从固定 clean commit 建立完全独立的工作区；
- 复用 Goal182 已冻结点和训练配置，保证比较对象一致；
- 先做模型级和单 iteration 级微基准；
- 分别记录 TF32、BF16 和条件性 FP16 的速度、显存、NaN/Inf 和数值差异；
- 单独测量 activation checkpoint 开关的影响；
- 输出可审计的 summary、运行命令、版本、hash 和推荐。

### 2.2 非目标

- 不修改当前水下 `main` 或任何已有 Goal 的 worktree；
- 不修改已有正式配置、checkpoint、artifact、课程、奖励或评价协议；
- 不改变 PPO 的 epochs、mini-batches、网络结构、观测、动作或成功定义；
- 不把 3–5 iteration 性能微基准写成训练效果结论；
- 不直接进行 FP16 formal 或长训练；
- 不为了节省时间跳过数值稳定性检查；
- 不操作 DreamWaQ 正式训练。

## 3. 不可破坏约束

- 现有代码、配置、checkpoint 和 artifacts 只读；
- 所有新增代码只存在于新 worktree；
- 所有输出写入 Goal196 新 run root；
- 服务器使用空闲 GPU，不使用已占用卡；
- 原始 Goal182 checkpoint 不移动、不覆盖、不改写；
- 每个模式记录完整运行时精度开关；
- 不同 precision mode 使用不同 run_id，不共享输出目录；
- 默认不 push，commit/push 需用户明确批准。

## 4. 方案选择

### A. 独立 profiling harness，只读复用现有模块（选中）

新 worktree 中增加独立的实验脚本和测试。它导入现有 `PCActorCritic`、配置解析和
checkpoint 读取逻辑，但不修改共享训练入口。

优点：

- 当前正式代码和行为不变；
- 可以单独控制 TF32、BF16、FP16、autocast、GradScaler 和 checkpoint；
- 输出容易隔离；
- 发现问题时删除或放弃新分支即可。

缺点：

- 需要单独维护少量 benchmark 装配代码；
- 模型级微基准不能完全代表完整训练主循环，因此还需要一次短端到端对照。

### B. 给现有训练入口增加可选精度参数

默认值保持 FP32，仅新参数启用低精度。

风险：

- 会触碰所有训练共用的入口；
- 改变 import、RNG 或 runner 行为的概率更高；
- 与已有正式结果的代码可追溯性变差。

未选中。

### C. 直接修改现有训练与模型代码

风险最高，不满足“不要影响已有代码或实验”的要求。

未选中。

## 5. 固定运行身份

```yaml
goal_id: Goal196
branch: experiment/goal196-precision-profile-v2
base_commit: f9be1259d94387a9a0ee71569a30dbe9671c7c71
base_subject: "fix(goal175): keep A1 pressure configs from curriculum override"
local_worktree: /home/bubble/水下机器人/settled_局部规划器_反应式/.worktrees/goal196-precision-profile-f9be-20261205
remote_worktree: /data/yhx/underwater-robotics/worktrees/auv-local/goal196/20261204-goal196-precision-profile-<short-sha>
remote_runs: /data/yhx/underwater-robotics/runs/auv-local/goal196/20261204-goal196-precision-profile-<short-sha>
```

原记录 `c186c74` 不支持 checkpoint 中的 `critic_path_*` 和实际配置字段，已被证明是旧快照。
功能基线修正为首次正式提交实际 Goal182 功能的 `f9be125`。

## 6. 参考资产

只读参考：

```text
training manifest:
  /data/yhx/underwater-robotics/runs/auv-local/goal182/20261116-ppo-c186c74/
    ppo/finetune_5d_m_fixednorm_lr1e5_c3_s86201_600it/training_manifest.json

checkpoint:
  /data/yhx/underwater-robotics/runs/auv-local/goal182/20261116-ppo-c186c74/
    ppo/finetune_5d_m_fixednorm_lr1e5_c3_s86201_600it/final.pt

iteration records:
  /data/yhx/underwater-robotics/runs/auv-local/goal182/20261116-ppo-c186c74/
    ppo/finetune_5d_m_fixednorm_lr1e5_c3_s86201_600it/iteration_records.json
```

启动前重新核对 checkpoint SHA-256：

```text
2aead4c87d11e1afed42bec442b2913ba4cc35fcf905470eb08e5440647cbe77
```

## 7. 实验设计

### Phase 0：环境与运行事实

在任何更新开始前记录：

```python
torch.backends.cuda.matmul.allow_tf32
torch.backends.cudnn.allow_tf32
torch.get_float32_matmul_precision()
torch.__version__
torch.version.cuda
GPU name
```

同时记录 `_HISTORY_ENCODER_CHECKPOINT_MIN_TOKENS` 和
`_POLICY_CHECKPOINT_MIN_BATCH` 的有效值。

该阶段不训练、不写共享目录。

### Phase 1：模型级微基准

加载 Goal182 的 policy checkpoint，使用固定 seed 生成与配置完全匹配的合成 batch：

```text
actor observation: [49152, 1217]
critic observation: [49152, 1126]
```

分别执行：

1. actor forward；
2. critic forward；
3. actor loss backward；
4. critic loss backward；
5. 同 batch 的 actor + critic 前向和反向；
6. 一次 optimizer step；
7. activation checkpoint 开/关；
8. `torch.profiler` CPU/CUDA timeline。

模式：

| mode | 精度策略 |
|---|---|
| `fp32_baseline` | 当前默认行为，不改任何全局开关 |
| `tf32` | 显式开启 matmul/cuDNN TF32 |
| `bf16_autocast` | 前向使用 BF16 autocast，参数和优化器保持 FP32 |
| `fp16_autocast_scaled` | FP16 autocast + GradScaler，仅在 BF16 结果不足时运行 |

所有模式使用相同 checkpoint、相同输入、相同 seed 和设备。

每次至少 warm up 1 次，重复 5 次；报告 median、p95 和峰值显存。该阶段不使用训练环境，
因此不产生步态或成功率结论。

### Phase 2：单 iteration 集成基准

仅当 Phase 1 显示候选模式有收益且无 NaN/Inf 时，才进入完整更新链路。

优先实现的隔离方式：

- 新脚本导入现有训练入口可复用的构造逻辑；
- 通过新包装层控制 autocast、TF32 和 profile；
- 不修改原 `train_batch_lowlevel_ppo.py`；
- 如果现有训练入口无法在不修改原文件的情况下装配，停止并回到设计评审，不擅自重构共享入口。

每个模式运行 5 iterations：

```text
num_envs = 4096
num_steps_per_env = 48
num_learning_epochs = 5
num_mini_batches = 4
seed = 86201
task = Goal182 C3 fixed-normalization reference
```

输出至少包含：

- collection time；
- learn time；
- iteration time；
- GPU allocated/reserved；
- KL、clip fraction、entropy、value loss；
- loss/gradient 是否有限；
- 实际 TF32 状态和 autocast dtype。

### Phase 3：数值稳定性 screen

性能门槛通过后，自动对性能胜出的单一方案运行 100 iterations：

- 相同 seed；
- 相同配置；
- 不改变模型结构；
- 不改变 PPO 语义；
- 主要检查 NaN/Inf、KL 爆升、梯度范数和训练曲线偏离；
- 100 iterations 仍不是正式性能结论。

### Phase 4：activation checkpoint A/B

在 BF16 或性能最佳模式下：

```text
A：checkpoint 开启（当前行为）
B：checkpoint 关闭
```

先在单 mini-batch 微基准中测，不直接跑正式训练。只有 B 不 OOM 且速度收益明确时，才允许
尝试 5-iteration 集成测试。

### Phase 5：每轮诊断开销

在微基准和 5-iteration 集成测试中比较：

```text
post-update policy metrics: on
record_step_timings: on
write_iteration_records: on
```

与：

```text
诊断频率降低或内容缩减
```

该比较只用于估算固定开销，不改变正式实验记录规范。

## 8. 通过门槛

### Phase 1 进入 Phase 2

- 无 NaN/Inf；
- 无梯度溢出；
- 单次更新至少快 20%；
- GPU reserved 不增加；
- actor/critic 输出和参数更新差异已完整记录，但本轮不设硬数值阈值。

### Phase 2 进入 Phase 3

- 5-iteration `learn_time` 至少下降 20%；
- 无 OOM；
- 无 NaN/Inf；
- KL、clip fraction、entropy 和 value loss 没有系统性异常；
- 现有输出 schema 和 run manifest 不受影响。

### 数值判定

本轮工程硬门只要求：

- 所有输出、loss 和梯度有限；
- 无梯度溢出；
- FP16 的 GradScaler 不持续降低 scale。

actor mean、critic value、参数更新方向和 loss 的相对差异必须记录并展示，但不预设
通过/失败阈值，由用户在看到 Phase 1–2 结果后判断。

## 9. 结果判定

- `PERF_GAIN_VALID`：速度和显存有收益，无非有限值或梯度溢出；
- `PERF_GAIN_NUMERIC_RISK`：速度有收益，但数值差异经用户判读后存在风险；
- `NO_PERF_GAIN`：性能收益不足 20%；
- `OOM`：精度降低仍无法满足显存或 checkpoint 关闭；
- `INVALID`：配置、checkpoint、环境和 manifest 不完整。

不把上述状态写成正式训练 PASS/FAIL。

## 10. 计划新增文件

实现阶段才创建，当前设计阶段不创建：

```text
src/auv_lowlevel/batch/precision_profile.py
scripts/profile_pc_ppo_precision.py
configs/goal196/precision_profile_matrix.json
configs/goal196/precision_profile_contract.json
tests/test_precision_profile_contract.py
doc/goals/goal196_ppo_precision_profile_20261204.md
research/...
```

`precision_profile.py` 只负责：

- 构造固定 batch；
- 配置精度模式；
- 运行微基准；
- 统计耗时、显存和数值差异。

`scripts/profile_pc_ppo_precision.py` 只负责 CLI、路径解析、manifest 和输出调度。

## 11. 复用与接口

优先复用：

- `PCActorCritic`；
- 现有 PC 配置解析；
- checkpoint metadata；
- `PCPolicyLayout`；
- TensorBoard/JSON summary 风格。

不复制：

- 训练主循环；
- 课程控制器；
- 评估矩阵；
- 已有 checkpoint 或正式 config。

## 12. 运行与隔离

本地：

```text
/home/bubble/水下机器人/settled_局部规划器_反应式/
  .worktrees/goal196-precision-profile-f9be-20261205/
```

服务器：

```text
/data/yhx/underwater-robotics/worktrees/auv-local/goal196/
  20261204-goal196-precision-profile-<short-sha>/
```

运行输出：

```text
/data/yhx/underwater-robotics/runs/auv-local/goal196/
  20261204-goal196-precision-profile-<short-sha>/
```

每个 precision mode 使用单独子目录：

```text
fp32_baseline/
tf32/
bf16_autocast/
fp16_autocast_scaled/
checkpoint_off/
```

四个初始精度模式在任意一张最先满足显存门槛的 GPU 上顺序运行。2026-12-05 用户允许
同卡已有少量进程，因此等待队列使用 `allow_shared=true`，门槛为 20,000 MiB 空闲显存。
每个 run manifest 必须记录：

- GPU 编号与型号；
- 运行时同卡是否已有其他 compute process；
- 启动和结束时的显存占用；
- GPU 时钟、利用率和温度；
- 并行运行开始/结束时间。

结果必须注明：卡间差异和并发负载可能影响速度比较，因此速度收益需要结合重复测量和
GPU 状态解释。

## 13. 验证计划

实现后先运行：

```bash
pytest -q tests/test_precision_profile_contract.py
ruff check src/auv_lowlevel/batch/precision_profile.py \
  scripts/profile_pc_ppo_precision.py \
  tests/test_precision_profile_contract.py
git diff --check
```

然后：

1. 在本地或服务器验证 checkpoint 加载和合成 batch shape；
2. 在任何 GPU 长时间运行前做 CPU shape test；
3. Phase 1 只选空闲 GPU；
4. 每个 run 记录 commit、config hash、checkpoint hash、GPU 和精度状态；
5. 任一模式出现 OOM/NaN/Inf 立即停止该模式，保留日志。

## 14. 风险

| 风险 | 处理 |
|---|---|
| BF16/FP16 改变数值分布 | 同 batch 对比 + 100-it 稳定性 screen |
| checkpoint 关闭 OOM | 先在微基准测，不直接训练 |
| 新 harness 与原训练不一致 | 只读复用构造逻辑，先做 parity smoke |
| 训练入口不可复用 | 停止并重新设计，不复制整份训练主循环 |
| 低精度造成 KL 爆炸 | 立即停止该模式，不调大阈值掩盖 |
| 影响现有实验 | 新 worktree、新 run root、只读 checkpoint |

## 15. 当前决定

- 已选择方案 A：独立 profiling harness；
- base commit 固定为 `f9be125`；
- 新 worktree 已创建，状态干净；
- 当前阶段只写设计，不实现、不启动实验；
- 下一步是用户批准本设计，之后才写执行计划并实现最小微基准。

## 16. 逐项决策记录

- [x] D1 功能基线修正：`f9be1259d94387a9a0ee71569a30dbe9671c7c71`。
  原 `c186c74` 不能加载真实 checkpoint；用户批准保留旧 worktree，并在 `f9be125`
  新 worktree 继续。
- [x] D2 精度对照范围：FP32、TF32、BF16、FP16 四模式全部运行。
  用户于 2026-12-04 确认选择 B。FP16 必须使用 autocast + GradScaler，并单独判定数值稳定性。
- [x] D3 Phase 1 微基准是否自动进入 Phase 2：满足硬门后自动进入。
  用户于 2026-12-04 确认选择 A。硬门包括无 NaN/Inf、无 OOM、配置/checkpoint hash 正确且至少一个有效性能指标。
- [x] D4 数值容差：仅要求无 NaN/Inf、无梯度溢出。
  用户于 2026-12-04 确认选择 C。actor/critic 输出和参数更新差异仍必须记录，但不预设硬阈值，
  在看到结果后判断。
- [x] D5 性能收益门槛：Phase 1 单次更新中位耗时至少下降 20%；Phase 2 `learn_time`
  至少下降 20%；两种情况下 GPU reserved 均不得增加。
  用户于 2026-12-04 确认选择 A，20% 门槛同时适用于 Phase 1 和 Phase 2 的对应计时口径。
- [x] D6 activation checkpoint A/B 时点：先选出最佳精度模式，再只对该模式测试。
  用户于 2026-12-04 确认选择 A。
- [x] D7 100-iteration 稳定性 screen 授权方式：性能门槛通过后自动运行最佳方案。
  用户于 2026-12-04 确认选择 B。
- [x] D8 每轮诊断开关范围：基准保留全部诊断，最佳方案再做诊断开启/简化 A/B。
  用户于 2026-12-04 确认选择 A。
- [x] D9 服务器 GPU 与并发规则：允许共享已有少量进程；任一张 GPU 有至少 20,000 MiB
  空闲时，四个精度模式在该卡顺序运行。用户于 2026-12-05 再次修订。每个 run 仍必须记录
  GPU、同卡其他进程、时钟和负载。
- [x] D10 commit / push 权限：只提交并 push 新分支，不改、不 push `main`。
  用户于 2026-12-04 确认选择 B。允许的新分支为
  `experiment/goal196-precision-profile-v2`；旧 `-v1` 分支保留，服务器只接收同名新分支。
