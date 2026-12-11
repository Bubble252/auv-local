# Goal196 Phase 1 精度与数值门复核

**日期**：2026-12-11
**状态**：`PHASE1_REVALIDATED / BF16_CANDIDATE / FP16_INVALID_NUMERIC / TF32_NO_PERF_GAIN`
**代码 commit**：`d9f05f7da7c8ed7f2569c979e1bf30a94989745e`
**运行目录**：`/data/yhx/underwater-robotics/runs/auv-local/goal196/20261211-goal196-precision-profile-d9f05f7/phase1_batch32768`

## 运行条件

- Goal182 配置 SHA-256：`0eb778369f12209ad47438df0b590acb6db9bd8a6209fdfa700eafce5af5abcb`
- Goal182 checkpoint SHA-256：`2aead4c87d11e1afed42bec442b2913ba4cc35fcf905470eb08e5440647cbe77`
- PyTorch `2.7.0+cu128`，CUDA `12.8`，NVIDIA GeForce RTX 4090。
- 四种模式使用同一张 `cuda:1`，batch 32768、warmup 1、repeats 5、activation checkpoint 开启。
- 启动时 GPU 1 空闲 20,619 MiB，允许共享已有进程，符合 Goal196 已定的 20,000 MiB 门槛。
- 进程初始精度开关：matmul TF32=false、cuDNN TF32=true、float32 matmul precision=`highest`。FP32 保持此默认状态；TF32 模式运行中记录为 true/true/`high`。

## 结果

| 模式 | median ms | 相对 FP32 加速 | reserved MiB | 输出/loss/梯度/参数 | scaler 跳过 | 更新方向 cosine vs FP32 |
|---|---:|---:|---:|---|---:|---:|
| FP32 baseline | 904.34 | — | 19,634 | 全部有限 | 0 | 0.999552（FP32 与独立 FP32 参考） |
| TF32 | 828.16 | 8.42% | 19,634 | 全部有限 | 0 | 0.999372 |
| BF16 autocast | 572.75 | 36.67% | 15,102 | 全部有限 | 0 | 0.997277 |
| FP16 autocast + GradScaler | 572.47 | 36.70% | 15,094 | 梯度非有限 | 6 | 未定义 |

BF16 相对 FP32 的差异：actor 输出 max abs `0.13606`，critic value max abs `0.73833`，actor loss 差 `0.000230`，critic loss 差 `1.94189`。Goal196 没有给这些差异设自动阈值，需人工查看后判断。

FP16 的六次更新（1 次 warmup + 5 次计时）均被 GradScaler 跳过，scale 从 65536 依次降到 1024；因此 FP16 标记为 `INVALID_NUMERIC`。它的时间不能作为通过性能 Gate 的候选。

TF32 数值检查通过，但 8.42% 加速没有达到 20% 门槛，结论为 `NO_PERF_GAIN`。BF16 满足无非有限值、无 scaler 跳过、至少 20% 加速且 reserved 不增加的硬门；其更新方向和输出差异已记录，但没有替用户设定数值差异阈值。

矩阵队列完成状态为 `COMPLETED`，模式返回码：FP32 0、TF32 0、BF16 0、FP16 1。FP16 的非零退出码来自精度工具在写完 summary 后按 `finite=false` 返回失败。

## 判定与下一步

BF16 是本轮唯一满足硬 Gate 的低精度候选。Phase 1 的数值证据可审计，但 BF16 与 FP32 的差异没有预设阈值；按 Goal196 D4，由用户查看上述差异后判断数值风险。确认后再按已批准的 Phase 2 方案做 5-iteration 集成基准。

本轮没有运行训练、5-iteration screen、100-iteration screen 或正式评价。此次单步模型基准不构成训练收敛或完整 PPO iteration 的结论。
