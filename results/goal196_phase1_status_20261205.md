# Goal196 Phase 1 实施状态

**日期**：2026-12-05<br>
**状态**：`IMPLEMENTED_WAITING_GPU`

## 已完成

- functional baseline：`f9be1259d94387a9a0ee71569a30dbe9671c7c71`
- worktree branch：`experiment/goal196-precision-profile-v2`
- 14 个单元测试通过；
- ruff check 与 format 通过；
- AUV refactor preflight 通过；
- 真实 Goal182 checkpoint 在 CPU、batch 16 下成功加载并执行一次更新；
- checkpoint SHA-256 与冻结值一致；
- CPU smoke 所有输出和 loss 有限，参数更新 cosine 已限制为 `1.0`。

CPU smoke：

```text
mode: fp32_baseline
device: cpu
batch_size: 16
median_ms: 254.00
actor_loss: 8.1308
critic_loss: 1295.9851
finite: true
```

## 当前阻塞

Phase 1 修订为：任意一张 GPU 完全空闲后，四个精度模式在该 GPU 顺序运行。检查时没有
`memory.free >= 22 GB` 且无其他 compute process 的 GPU。

因此没有启动全量 batch 49,152 的四卡矩阵，避免：

- 抢占其他实验显存；
- 因共享负载造成性能计时失真；
- 在资源不足时产生伪 OOM 结论。

## 等待队列

已部署后台等待队列：

```text
server PID: 3162340
status: /data/yhx/underwater-robotics/runs/auv-local/goal196/
  20261205-goal196-precision-profile-6fcb17e/phase1_wait_queue/queue_status.json
log: /data/yhx/underwater-robotics/runs/auv-local/goal196/
  20261205-goal196-precision-profile-6fcb17e/phase1_wait_queue/queue_console.log
```

队列每 60 秒检查一次，选择最先满足“无 compute process 且空闲显存至少 22 GB”的一张 GPU。
满足条件后在同卡顺序运行四个模式；最长等待 24 小时。

## 下一步

待至少四张 GPU 空闲后启动：

```bash
export PYTHONPATH=<goal196-server-worktree>/src
<underwater-python> scripts/run_pc_ppo_precision_matrix.py \
  --training-config <goal182-run-config> \
  --checkpoint <goal182-final.pt> \
  --matrix configs/goal196/precision_profile_matrix.json \
  --gpu-ids <gpu0,gpu1,gpu2,gpu3> \
  --batch-size 49152 \
  --warmup 1 \
  --repeats 5 \
  --output-root <goal196-run-root>/phase1_matrix
```
