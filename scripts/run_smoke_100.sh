#!/usr/bin/env bash
# Mandatory Stage 4 100-step T4 Smoke Test Gate + Step-50 Kill-and-Resume Check
# Matches PLAN.md Section 8 exit criteria.
set -euo pipefail

PRETRAIN_CONFIG="${PRETRAIN_CONFIG:-configs/pretrain_t4.yaml}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/model_0.5b.yaml}"
DATA_DIR="${DATA_DIR:-data/shards}"
VAL_DIR="${VAL_DIR:-data/val_shards}"
DEVICE="${DEVICE:-cuda}"
WORK_DIR="${WORK_DIR:-artifacts/smoke_100}"
METRICS_SMOKE="${WORK_DIR}/metrics_smoke_100.jsonl"
METRICS_CONT="${WORK_DIR}/metrics_continuous_51.jsonl"
METRICS_RESUME="${WORK_DIR}/metrics_resumed_51.jsonl"

mkdir -p "${WORK_DIR}"
rm -f "${METRICS_SMOKE}" "${METRICS_CONT}" "${METRICS_RESUME}"
rm -rf "${WORK_DIR}/ckpt_smoke" "${WORK_DIR}/ckpt_cont" "${WORK_DIR}/ckpt_resume"

echo "=== [1/4] Checking GPU precision guard & exact parameter count ==="
python3 - <<PY
import torch
from src.config import load_model_config
from src.model import LlamaForCausalLM, count_params
from src.train_pretrain import assert_no_bf16_on_turing, resolve_device

dev = resolve_device("${DEVICE}")
assert_no_bf16_on_turing(dev, use_bf16=False)
if dev.type == "cuda":
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GiB | CC: ({props.major}, {props.minor})")
    if (props.major, props.minor) == (7, 5):
        print("Detected Turing sm_75 (T4): enforcing fp16 + GradScaler (bf16 disabled).")

mcfg = load_model_config("${MODEL_CONFIG}")
model = LlamaForCausalLM(mcfg)
n_params = count_params(model)
print(f"Exact tied parameter count: {n_params:,}")
if "${MODEL_CONFIG}".endswith("model_0.5b.yaml"):
    assert n_params == 490_272_000, f"Expected 490,272,000 params, got {n_params:,}"
del model
PY

echo "=== [2/4] Running 100-step T4 smoke test gate ==="
python3 -m src.train_pretrain \
  --config "${PRETRAIN_CONFIG}" \
  --model-config "${MODEL_CONFIG}" \
  --data-dir "${DATA_DIR}" \
  --val-dir "${VAL_DIR}" \
  --output-dir "${WORK_DIR}/ckpt_smoke" \
  --metrics-path "${METRICS_SMOKE}" \
  --device "${DEVICE}" \
  --smoke-100

echo "=== [3/4] Running step-50 kill-and-resume parity check ==="
# Run 51 steps continuously (checkpointing at step 50)
python3 -m src.train_pretrain \
  --config "${PRETRAIN_CONFIG}" \
  --model-config "${MODEL_CONFIG}" \
  --data-dir "${DATA_DIR}" \
  --val-dir "${VAL_DIR}" \
  --output-dir "${WORK_DIR}/ckpt_cont" \
  --metrics-path "${METRICS_CONT}" \
  --device "${DEVICE}" \
  --smoke-100 \
  --checkpoint-interval 50 \
  --max-steps 51

# Simulate process kill at step 50 and resume in a brand-new Python process for step 51
python3 -m src.train_pretrain \
  --config "${PRETRAIN_CONFIG}" \
  --model-config "${MODEL_CONFIG}" \
  --data-dir "${DATA_DIR}" \
  --val-dir "${VAL_DIR}" \
  --output-dir "${WORK_DIR}/ckpt_cont" \
  --metrics-path "${METRICS_RESUME}" \
  --device "${DEVICE}" \
  --smoke-100 \
  --resume "${WORK_DIR}/ckpt_cont/ckpt_step_000050.pt" \
  --max-steps 51

echo "=== [4/4] Validating all 6 smoke test gate exit criteria ==="
python3 - <<PY
import json, math
from pathlib import Path

def load_steps(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "step" in rec and "event" not in rec:
            rows.append(rec)
    return rows

smoke = load_steps("${METRICS_SMOKE}")
cont = load_steps("${METRICS_CONT}")
resumed = load_steps("${METRICS_RESUME}")

assert len(smoke) == 100, f"Expected 100 smoke steps, got {len(smoke)}"
losses = [r["loss"] for r in smoke if r["loss"] is not None]
assert len(losses) == 100, f"Encountered NaN/Inf loss in smoke run (valid={len(losses)}/100)"
assert all(math.isfinite(x) for x in losses), "Non-finite loss found!"
assert losses[-1] < losses[0], f"Loss did not decrease: start={losses[0]:.4f}, end={losses[-1]:.4f}"

# GradScaler health check
low_scale = [r["scaler_scale"] for r in smoke if r.get("scaler_scale", 1.0) < 1.0]
assert len(low_scale) < 5, f"GradScaler collapsed below 1.0 repeatedly ({len(low_scale)} steps)"

# Peak VRAM gate <= 13.5 GiB
peak_vram = max(r.get("vram_gb", 0.0) for r in smoke)
assert peak_vram <= 13.5, f"Peak VRAM {peak_vram:.3f} GiB exceeded 13.5 GiB gate!"

# Sustained throughput from steps 20..100
steady_tok_s = [r["tok_per_sec"] for r in smoke if 20 <= r["step"] <= 100]
avg_tok_s = sum(steady_tok_s) / len(steady_tok_s)

# Step-50 kill-and-resume parity check at step 51
cont_51 = [r for r in cont if r["step"] == 51][-1]["loss"]
res_51 = [r for r in resumed if r["step"] == 51][-1]["loss"]
diff = abs(cont_51 - res_51)
assert diff < 1e-2, f"Resume parity FAILED: cont_51={cont_51:.6f}, res_51={res_51:.6f}, diff={diff:.6f}"

print("ALL 6 SMOKE GATE CHECKS PASSED!")
print(f"  Loss start -> end    : {losses[0]:.4f} -> {losses[-1]:.4f}")
print(f"  Peak VRAM            : {peak_vram:.3f} GiB (limit: 13.5 GiB)")
print(f"  Sustained tok/s      : {avg_tok_s:,.1f} tok/s (steps 20-100)")
print(f"  Step-51 resume parity: cont={cont_51:.6f}, resumed={res_51:.6f}, diff={diff:.6e}")
PY
