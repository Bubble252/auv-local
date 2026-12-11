# Goal196 Phase 1 精度与更新性能诊断实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在独立 worktree 中建立可复现的模型级精度与更新微基准，比较 FP32、TF32、BF16、FP16，并确认 activation checkpoint 的时间与显存代价。

**Architecture:** 新增一个单一职责的 `precision_profile` 模块，负责精度模式契约、固定 batch、checkpoint policy 加载和 benchmark；CLI 与并行矩阵启动器只负责参数解析、GPU 分配和产物写出。现有训练入口只读复用，不修改。

**Tech Stack:** Python 3.10、PyTorch 2.7、CUDA、pytest、ruff。

**Spec:** `doc/superpowers/specs/2026-12-04-goal196-ppo-precision-profile-design.md`

**Plan Scope:** 本计划只交付设计中的 Phase 0–1 和真实 checkpoint 验证。Phase 2 的实现依赖
Phase 1 哪些模式通过硬门；Phase 1 完成后按冻结规则自动编写并执行 Phase 2 计划。

## Global Constraints

- 功能基准 commit 固定为 `f9be1259d94387a9a0ee71569a30dbe9671c7c71`。
- 四种模式全部运行：`fp32_baseline`、`tf32`、`bf16_autocast`、`fp16_autocast_scaled`。
- 任意一张 GPU 有至少 20,000 MiB 空闲后，四个模式在该 GPU 顺序运行；允许同卡已有少量进程。
- Phase 1 硬门：无 NaN/Inf、无梯度溢出、单次更新至少快 20%、GPU reserved 不增加。
- 数值差异全部记录，本轮不设硬数值阈值。
- checkpoint 开关只对最佳精度模式测试。
- 不修改已有正式配置、checkpoint、artifacts 或 `main`。
- 只提交并 push `experiment/goal196-precision-profile-v2` 新分支。
- 不做 Phase 2 端到端训练、100-iteration screen 或正式实验。

## Review Focus

- **相同 batch 必须可复现：** 不同模式使用完全相同的输入，测试随机 seed 和 tensor 相等性。
- **全局精度开关必须恢复：** TF32 运行结束后不能污染后续模式，测试前后状态一致。
- **checkpoint 阈值必须恢复：** 临时关闭 activation checkpoint 后，必须恢复模块常量。
- **checkpoint/配置不匹配必须拒绝：** 测试 SHA 或维度不匹配会失败。
- **GPU 不可重复分配：** 并行启动器必须拒绝重复 GPU 编号。

---

### Task 1: 冻结 Goal 文档、矩阵契约与模式顺序

**Files:**
- Create: `doc/goals/goal196_ppo_precision_profile_20261204.md`
- Create: `configs/goal196/precision_profile_matrix.json`
- Create: `tests/test_precision_profile_contract.py`

**Interfaces:**
- Consumes: 已批准设计与十项决策。
- Produces: `PROFILE_MODES: tuple[str, ...]` in matrix JSON and expected order validation.

- [ ] **Step 1: 写失败测试**

```python
import json
from pathlib import Path


def test_precision_matrix_has_frozen_mode_order():
    payload = json.loads(
        Path("configs/goal196/precision_profile_matrix.json").read_text(encoding="utf-8")
    )
    assert payload["modes"] == [
        "fp32_baseline",
        "tf32",
        "bf16_autocast",
        "fp16_autocast_scaled",
    ]
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest tests/test_precision_profile_contract.py::test_precision_matrix_has_frozen_mode_order -v`

Expected: FAIL because the matrix file does not exist.

- [ ] **Step 3: 创建 Goal 文档和矩阵文件**

Goal 文档必须包含 Research Contract、十项决策、checkpoint/config 路径和“四模式并行、仅新分支 push”。

矩阵中每个 mode 写：

```json
{"name": "fp32_baseline", "gpu": null, "activation_checkpoint": true}
```

`gpu` 在运行时由启动器填入，默认必须为 `null`。

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_precision_profile_contract.py::test_precision_matrix_has_frozen_mode_order -v`

Expected: PASS.

- [ ] **Step 5: 提交**

```bash
git add doc/goals/goal196_ppo_precision_profile_20261204.md \
  configs/goal196/precision_profile_matrix.json \
  tests/test_precision_profile_contract.py
git diff --cached --check
git commit -m "docs(goal196): freeze precision profile matrix"
```

### Task 2: 精度模式契约

**Files:**
- Create: `src/auv_lowlevel/batch/precision_profile.py`
- Modify: `tests/test_precision_profile_contract.py`

**Interfaces:**
- Consumes: mode names from Task 1.
- Produces:

```python
class PrecisionMode(str, Enum):
    FP32 = "fp32_baseline"
    TF32 = "tf32"
    BF16 = "bf16_autocast"
    FP16 = "fp16_autocast_scaled"


@dataclass(frozen=True)
class PrecisionModeSpec:
    mode: PrecisionMode
    enable_tf32: bool
    autocast_dtype: torch.dtype | None
    use_grad_scaler: bool


def precision_mode_spec(mode: PrecisionMode | str) -> PrecisionModeSpec: ...
```

- [ ] **Step 1: 写失败测试**

断言：

```python
assert precision_mode_spec("tf32").enable_tf32 is True
assert precision_mode_spec("bf16_autocast").autocast_dtype == torch.bfloat16
assert precision_mode_spec("bf16_autocast").use_grad_scaler is False
assert precision_mode_spec("fp16_autocast_scaled").autocast_dtype == torch.float16
assert precision_mode_spec("fp16_autocast_scaled").use_grad_scaler is True
with pytest.raises(ValueError):
    precision_mode_spec("fp8")
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest tests/test_precision_profile_contract.py -k mode_spec -v`

Expected: FAIL because the module/functions do not exist.

- [ ] **Step 3: 实现模式契约**

`fp32_baseline` 不主动修改全局精度开关。`tf32` 开启 matmul/cuDNN TF32。
BF16 和 FP16 都使用 autocast；只有 FP16 启用 GradScaler。

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_precision_profile_contract.py -k mode_spec -v`

Expected: PASS.

- [ ] **Step 5: 提交**

```bash
git add src/auv_lowlevel/batch/precision_profile.py tests/test_precision_profile_contract.py
git commit -m "feat(goal196): define precision benchmark modes"
```

### Task 3: 固定 batch 与策略维度推导

**Files:**
- Modify: `src/auv_lowlevel/batch/precision_profile.py`
- Modify: `tests/test_precision_profile_contract.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class PrecisionBatch:
    actor_obs: Tensor
    critic_obs: Tensor
    actor_target: Tensor
    critic_target: Tensor


def make_precision_batch(
    *,
    actor_obs_dim: int,
    critic_obs_dim: int,
    action_dim: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> PrecisionBatch: ...


def infer_pc_policy_dims(training_config_path: Path) -> tuple[int, int, int]: ...
```

- [ ] **Step 1: 写失败测试**

使用 seed 86201、batch size 16，断言：

- 两个相同 seed 的 batch 完全相等；
- actor shape 为 `(16, actor_obs_dim)`；
- critic shape 为 `(16, critic_obs_dim)`；
- target shape 合法；
- 所有 tensor finite；
- 不同 seed 不相等；
- 用仓库内 Goal182 训练配置推导出 `(1217, 1126, 3)`。

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest tests/test_precision_profile_contract.py -k "batch or policy_dims" -v`

Expected: FAIL because functions do not exist.

- [ ] **Step 3: 实现固定 batch 与维度推导**

使用独立的 `torch.Generator(device)`，不得调用全局 `torch.manual_seed`。
策略维度使用现有 `PCPolicyLayout`，不得手写近似公式。

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_precision_profile_contract.py -k "batch or policy_dims" -v`

Expected: PASS.

- [ ] **Step 5: 提交**

```bash
git add src/auv_lowlevel/batch/precision_profile.py tests/test_precision_profile_contract.py
git commit -m "feat(goal196): add deterministic precision batch"
```

### Task 4: 只读 checkpoint policy 加载

**Files:**
- Modify: `src/auv_lowlevel/batch/precision_profile.py`
- Modify: `tests/test_precision_profile_contract.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class LoadedPrecisionPolicy:
    policy: PCActorCritic
    metadata: dict
    actor_obs_dim: int
    critic_obs_dim: int
    action_dim: int
    checkpoint_sha256: str


def load_precision_policy(
    *,
    training_config_path: Path,
    checkpoint_path: Path,
    device: torch.device,
) -> LoadedPrecisionPolicy: ...
```

- [ ] **Step 1: 写失败测试**

测试：

- 缺失 checkpoint 抛出 `FileNotFoundError`；
- actor/critic 维度与 checkpoint metadata 不一致时抛出 `ValueError`；
- config SHA 不一致时抛出 `ValueError`。

测试不加载服务器真实 checkpoint。

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest tests/test_precision_profile_contract.py -k load_precision_policy -v`

Expected: FAIL.

- [ ] **Step 3: 实现加载器**

复用：

- `load_training_config`；
- `validate_pc_checkpoint_metadata`；
- `sha256_file`；
- `PCActorCritic`；
- `precise` checkpoint hash 校验。

加载后调用 `policy.eval()`，不得写回 checkpoint。

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_precision_profile_contract.py -k load_precision_policy -v`

Expected: PASS.

- [ ] **Step 5: 提交**

```bash
git add src/auv_lowlevel/batch/precision_profile.py tests/test_precision_profile_contract.py
git commit -m "feat(goal196): load frozen pc policy safely"
```

### Task 5: 精度与 checkpoint 上下文

**Files:**
- Modify: `src/auv_lowlevel/batch/precision_profile.py`
- Modify: `tests/test_precision_profile_contract.py`

**Interfaces:**

```python
@contextmanager
def precision_context(spec: PrecisionModeSpec, device: torch.device): ...

@contextmanager
def activation_checkpoint_context(enabled: bool): ...
```

- [ ] **Step 1: 写失败测试**

断言：

- 进入/退出 `precision_context("tf32")` 后，原始 TF32 和 matmul precision 状态一致；
- BF16/FP16 context 在 CUDA 上返回正确 autocast dtype；
- `activation_checkpoint_context(False)` 执行期间两个阈值常量为无穷大；
- 退出后两个常量恢复原值；
- 异常路径也恢复。

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest tests/test_precision_profile_contract.py -k context -v`

Expected: FAIL.

- [ ] **Step 3: 实现上下文**

TF32 开关必须保存/恢复：

```python
torch.backends.cuda.matmul.allow_tf32
torch.backends.cudnn.allow_tf32
torch.get_float32_matmul_precision()
```

checkpoint 上下文临时修改 `auv_lowlevel.batch.pc_policy` 中两个阈值常量，不修改源文件。

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_precision_profile_contract.py -k context -v`

Expected: PASS.

- [ ] **Step 5: 提交**

```bash
git add src/auv_lowlevel/batch/precision_profile.py tests/test_precision_profile_contract.py
git commit -m "feat(goal196): isolate precision and checkpoint settings"
```

### Task 6: 单次 policy 更新 benchmark

**Files:**
- Modify: `src/auv_lowlevel/batch/precision_profile.py`
- Create: `tests/test_precision_profile_benchmark.py`

**Interfaces:**

```python
def run_precision_benchmark(
    *,
    policy: PCActorCritic,
    batch: PrecisionBatch,
    spec: PrecisionModeSpec,
    device: torch.device,
    warmup: int,
    repeats: int,
    activation_checkpoint: bool,
) -> dict[str, Any]: ...
```

- [ ] **Step 1: 写失败测试**

用一个小型 dummy policy 测试 CPU 路径：

- 返回 mode、median_ms、p95_ms、peak_allocated_mib、peak_reserved_mib；
- `finite=true`；
- actor/critic loss 和 update cosine 字段存在；
- warmup/repeats 非正数时 ValueError；
- 输出 JSON-serializable。

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest tests/test_precision_profile_benchmark.py -v`

Expected: FAIL.

- [ ] **Step 3: 实现 benchmark**

每次 repeat 重置到同一初始 state dict；使用固定 batch：

```text
actor_loss = MSE(policy.act_inference(actor_obs), actor_target)
critic_loss = MSE(policy.evaluate(critic_obs), critic_target)
loss = actor_loss + critic_loss
```

FP16 只在 CUDA 使用 GradScaler。计时前后调用 `torch.cuda.synchronize()`。
异常或非有限值只标记当前模式 FAIL，不吞掉 traceback。

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_precision_profile_benchmark.py -v`

Expected: PASS.

- [ ] **Step 5: 提交**

```bash
git add src/auv_lowlevel/batch/precision_profile.py tests/test_precision_profile_benchmark.py
git commit -m "feat(goal196): benchmark precision update paths"
```

### Task 7: 单模式 CLI

**Files:**

- Create: `scripts/profile_pc_ppo_precision.py`
- Create: `tests/test_precision_profile_cli.py`

**Interfaces:**

CLI 参数：

```text
--training-config PATH
--checkpoint PATH
--mode {fp32_baseline,tf32,bf16_autocast,fp16_autocast_scaled}
--device cuda:N
--batch-size INT
--warmup INT
--repeats INT
--activation-checkpoint / --no-activation-checkpoint
--profile
--output DIR
```

- [ ] **Step 1: 写失败测试**

断言：

- 非法 mode 被 argparse 拒绝；
- 默认 warmup=1、repeats=5；
- 默认 activation checkpoint 开启；
- `--profile` 被接受，默认关闭；
- `--help` 退出码为 0。

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest tests/test_precision_profile_cli.py -v`

Expected: FAIL.

- [ ] **Step 3: 实现薄 CLI**

输出到指定目录：

```text
summary.json
environment.json
command.txt
profiler_trace.json  # 仅 --profile
```

`environment.json` 必须包含：

```text
torch version
CUDA version
GPU name
TF32 flags
float32 matmul precision
checkpoint/config hashes
```

`--profile` 启用时使用 `torch.profiler.profile` 记录 CPU/CUDA activity，并 export Chrome trace。

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_precision_profile_cli.py -v`

Expected: PASS.

- [ ] **Step 5: 提交**

```bash
git add scripts/profile_pc_ppo_precision.py tests/test_precision_profile_cli.py
git commit -m "feat(goal196): add precision profile cli"
```

### Task 8: 四 GPU 并行矩阵启动器

**Files:**
- Create: `scripts/run_pc_ppo_precision_matrix.py`
- Modify: `configs/goal196/precision_profile_matrix.json`
- Create: `tests/test_precision_profile_matrix.py`

**Interfaces:**

```python
def assign_matrix_gpus(mode_count: int, gpu_ids: list[int]) -> list[int]: ...
def build_profile_command(...) -> list[str]: ...
```

- [ ] **Step 1: 写失败测试**

断言：

- 四个模式分配四个不同 GPU；
- GPU 数量不足时报错；
- 重复 GPU ID 报错；
- 每个子进程都接收一个 mode 和一个 GPU；
- matrix run_id 包含日期和短 commit。

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest tests/test_precision_profile_matrix.py -v`

Expected: FAIL.

- [ ] **Step 3: 实现启动器**

启动前通过 `nvidia-smi` 记录：

- GPU 编号、型号；
- 是否已有 compute process；
- 显存、利用率、温度和时钟。

为每个模式运行独立子进程，输出目录为：

```text
<run-root>/<mode>/
```

任一模态非零退出时，保留其他结果和失败日志。

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_precision_profile_matrix.py -v`

Expected: PASS.

- [ ] **Step 5: 提交**

```bash
git add scripts/run_pc_ppo_precision_matrix.py \
  configs/goal196/precision_profile_matrix.json \
  tests/test_precision_profile_matrix.py
git commit -m "feat(goal196): run precision matrix across gpus"
```

### Task 9: 完整静态验证

**Files:**
- Verify only.

**Interfaces:**
- Consumes: Tasks 1–8.
- Produces: clean test/lint evidence.

- [ ] **Step 1: 运行目标测试**

Run:

```bash
pytest -q \
  tests/test_precision_profile_contract.py \
  tests/test_precision_profile_benchmark.py \
  tests/test_precision_profile_cli.py \
  tests/test_precision_profile_matrix.py
```

Expected: PASS.

- [ ] **Step 2: 运行 ruff**

Run:

```bash
ruff check \
  src/auv_lowlevel/batch/precision_profile.py \
  scripts/profile_pc_ppo_precision.py \
  scripts/run_pc_ppo_precision_matrix.py \
  tests/test_precision_profile_contract.py \
  tests/test_precision_profile_benchmark.py \
  tests/test_precision_profile_cli.py \
  tests/test_precision_profile_matrix.py
```

Expected: PASS.

- [ ] **Step 3: 运行差异检查**

Run: `git diff --check`

Expected: no output.

- [ ] **Step 4: 检查工作区**

Run: `git status --porcelain`

Expected: only Goal196 files are untracked/modified.

### Task 10: 真实 checkpoint 冒烟与 Phase 1 启动

**Files:**
- Read: Goal182 `final.pt`
- Create: Goal196 server run artifacts

**Interfaces:**
- Consumes: all Task 1–9 deliverables.
- Produces: per-mode `summary.json` and matrix manifest.

- [ ] **Step 1: 验证真实 checkpoint hash**

```bash
sha256sum /data/yhx/underwater-robotics/runs/auv-local/goal182/\
20261116-ppo-c186c74/ppo/finetune_5d_m_fixednorm_lr1e5_c3_s86201_600it/final.pt
```

Expected:

```text
2aead4c87d11e1afed42bec442b2913ba4cc35fcf905470eb08e5440647cbe77
```

- [ ] **Step 2: 运行单模式小 batch 冒烟**

使用真实 config/checkpoint、batch size 16、warmup 0、repeats 1、单 GPU：

```bash
python scripts/profile_pc_ppo_precision.py \
  --training-config <frozen-training-config> \
  --checkpoint <goal182-final.pt> \
  --mode fp32_baseline \
  --device cuda:<gpu> \
  --batch-size 16 \
  --warmup 0 \
  --repeats 1 \
  --activation-checkpoint \
  --output <goal196-smoke-root>
```

Expected: `summary.json` exists, all finite, no source/config/checkpoint writes.

- [ ] **Step 3: 记录 FP32 profiler timeline**

使用 batch size 16、warmup 0、repeats 1 和 `--profile` 重跑一次 `fp32_baseline`。

Expected: `profiler_trace.json` 存在，CPU/CUDA activity 可被 Chrome profiler 打开。

- [x] **Step 4: 启动四模式 Phase 1**

```bash
python scripts/run_pc_ppo_precision_matrix.py \
  --training-config <frozen-training-config> \
  --checkpoint <goal182-final.pt> \
  --matrix configs/goal196/precision_profile_matrix.json \
  --gpu-ids <four-gpu-ids> \
  --batch-size 49152 \
  --warmup 1 \
  --repeats 5 \
  --output-root <goal196-phase1-root>
```

Expected: exactly four mode directories, each with `summary.json`, `environment.json` and `command.txt`.

2026-12-11 按 2026-12-05 的 D9 修订用 `wait_pc_ppo_precision_gpus.py` 在单张满足 20,000 MiB
门槛的共享 GPU 上顺序运行四模式；运行目录和实际返回码见
`results/goal196_phase1_result_revalidated_20261211.md`。

- [x] **Step 5: 检查 Phase 1 Gate**

对每个模式比较：

- NaN/Inf/梯度溢出；
- `median_ms` 相对 `fp32_baseline`；
- GPU allocated/reserved；
- actor/critic 输出差异；
- 参数更新方向 cosine；
- 实际 TF32 状态。

复核结果：TF32 数值有限但只快 8.42%，未过速度门；BF16 满足数值、速度和显存硬门；FP16
六次更新均因非有限梯度被 GradScaler 跳过，标记 `INVALID_NUMERIC`。BF16 的输出/更新差异
没有自动阈值，按 D4 交给用户看过结果后判断是否接受。没有启动 Phase 2。

- [x] **Step 6: 写 Phase 1 结果**

创建：

```text
results/goal196_phase1_precision_profile_<date>.md
research/LEDGER.jsonl
```

本次复核文件为 `results/goal196_phase1_result_revalidated_20261211.md`，并已在 `LEDGER.jsonl`
记录四模式结果与下一步。

记录每模式状态和下一步。若存在多个合格模式，按 median update time、reserved memory、
数值差异排序，选一个进入 Phase 2。

- [ ] **Step 7: 提交 Phase 1 产物**

```bash
git add results/goal196_phase1_result_revalidated_20261211.md \
  doc/goals/goal196_ppo_precision_profile_20261204.md \
  doc/superpowers/plans/2026-12-04-goal196-precision-profile-phase1.md \
  research/LEDGER.jsonl \
  research/STATE.md
git diff --cached --check
git commit -m "test(goal196): record revalidated phase1 precision profile"
```

- [ ] **Step 8: push 新分支**

```bash
git push origin experiment/goal196-precision-profile-v2
git push server experiment/goal196-precision-profile-v2
```

Expected: `origin` 和 `server` 上的 `experiment/goal196-precision-profile-v2` 均更新到结果记录提交；`main` 不变。

## Phase 1 完成条件

- 目标测试和 ruff 通过；
- 真实 checkpoint 可只读加载；
- 四模式均产生可审计 summary；
- Phase 1 每模式状态明确；
- 不启动 Phase 2、不运行 100-iteration screen；
- 不修改 `main` 或任何已有实验。
