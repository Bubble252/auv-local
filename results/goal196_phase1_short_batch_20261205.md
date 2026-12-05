# Goal196 Phase 1 兼容性 Batch 结果

**日期**：2026-12-05<br>
**状态**：`PHASE1_PASS / SHARED_GPU`

## 结论

完整 49,152 batch 在共享 GPU 上四次 OOM。降低到 32,768 batch 后，四个模式全部完成：

- `fp32_baseline`：963.64 ms，reserved 19,644 MiB
- `tf32`：904.39 ms，reserved 19,644 MiB
- `bf16_autocast`：663.92 ms，reserved 15,096 MiB
- `fp16_autocast_scaled`：714.04 ms，reserved 15,090 MiB

BF16 相对 FP32：

```text
更新耗时下降 31.1%
reserved 显存下降 23.1%
allocated 显存下降 24.1%
```

BF16 比 FP16 快约 7.0%，且数值同样有限。性能 Gate 通过。

## 运行条件

```text
GPU: cuda:6
共享状态: 同卡存在其他 compute process
batch size: 32768
warmup: 1
repeats: 5
activation checkpoint: on
```

卡间和共享负载会影响绝对时间，因此本结果是同卡同条件相对比较，不直接作为完整训练
iteration 的绝对基准。

## 各模式

| mode | median ms | p95 ms | allocated MiB | reserved MiB | finite |
|---|---:|---:|---:|---:|---|
| fp32_baseline | 963.64 | 998.42 | 17,804.4 | 19,644 | true |
| tf32 | 904.39 | 934.84 | 17,804.4 | 19,644 | true |
| bf16_autocast | 663.92 | 670.22 | 13,511.4 | 15,096 | true |
| fp16_autocast_scaled | 714.04 | 783.63 | 13,511.4 | 15,090 | true |

所有模式的 `update_cosine` 均为 `1.0`，无 NaN/Inf。

## 下一步

1. 对 BF16 做 activation checkpoint 开/关 A/B；
2. 在同一数据/权重条件下核对参数更新差异；
3. 在独立 GPU 上补一次 49,152 batch 的 BF16 验证；
4. 实现并运行 BF16 的 5-iteration 真实训练接线；
5. 通过后再运行 100-iteration 稳定性测试。
