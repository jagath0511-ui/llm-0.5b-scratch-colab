#!/usr/bin/env bash
# Stage 6 GGUF conversion & quantization script via llama.cpp (PLAN.md Section 11).
set -euo pipefail

HF_DIR="${HF_DIR:-exports/hf_fp16}"
OUT_DIR="${OUT_DIR:-exports}"
MODEL_NAME="${MODEL_NAME:-stem-code-0.5b}"
LLAMA_DIR="${LLAMA_DIR:-llama.cpp}"
RUN_SMOKE="${RUN_SMOKE:-1}"

F16_GGUF="${OUT_DIR}/${MODEL_NAME}-f16.gguf"
Q8_GGUF="${OUT_DIR}/${MODEL_NAME}-Q8_0.gguf"
Q4_GGUF="${OUT_DIR}/${MODEL_NAME}-Q4_K_M.gguf"
SMOKE_MODEL="${SMOKE_MODEL:-${Q4_GGUF}}"
N_PREDICT="${N_PREDICT:-160}"

if [[ ! -f "${HF_DIR}/config.json" || ! -f "${HF_DIR}/model.safetensors" ]]; then
  echo "ERROR: Expected HF export at '${HF_DIR}' containing config.json and model.safetensors" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

echo "[1/5] Preparing llama.cpp..."
if [[ ! -d "${LLAMA_DIR}" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

echo "[2/5] Building llama.cpp (Release)..."
cmake -B "${LLAMA_DIR}/build" -S "${LLAMA_DIR}"
cmake --build "${LLAMA_DIR}/build" --config Release -j

QUANT_BIN="${LLAMA_DIR}/build/bin/llama-quantize"
CLI_BIN="${LLAMA_DIR}/build/bin/llama-cli"

if [[ ! -x "${QUANT_BIN}" ]]; then
  echo "ERROR: llama-quantize binary not found at ${QUANT_BIN}" >&2
  exit 1
fi

echo "[3/5] Converting HF fp16 safetensors -> f16 GGUF..."
python3 "${LLAMA_DIR}/convert_hf_to_gguf.py" \
  "${HF_DIR}" \
  --outtype f16 \
  --outfile "${F16_GGUF}"

echo "[4/5] Quantizing f16 GGUF -> Q8_0 and Q4_K_M..."
"${QUANT_BIN}" "${F16_GGUF}" "${Q8_GGUF}" Q8_0
"${QUANT_BIN}" "${F16_GGUF}" "${Q4_GGUF}" Q4_K_M

echo "[5/5] Exact physical artifact sizes:"
ls -lh "${F16_GGUF}" "${Q8_GGUF}" "${Q4_GGUF}"

if [[ "${RUN_SMOKE}" == "1" ]]; then
  if [[ ! -x "${CLI_BIN}" ]]; then
    echo "ERROR: llama-cli binary not found at ${CLI_BIN}" >&2
    exit 1
  fi

  echo "Running llama-cli smoke test across 4 prompts (Python, C++, JS, Calculus) on ${SMOKE_MODEL}..."

  PROMPT_PY="<|system|>You are a precise STEM and programming assistant.<|end_turn|><|user|>Write a Python function is_prime(n) and explain its O(sqrt(n)) complexity.<|end_turn|><|assistant|>"
  PROMPT_CPP="<|system|>You are a precise STEM and programming assistant.<|end_turn|><|user|>Write a warning-free C++17 function that reverses a std::vector<int> in place.<|end_turn|><|assistant|>"
  PROMPT_JS="<|system|>You are a precise STEM and programming assistant.<|end_turn|><|user|>Write a JavaScript ES2022 async function that retries a failing Promise up to 3 times.<|end_turn|><|assistant|>"
  PROMPT_CALC="<|system|>You are a precise STEM and programming assistant.<|end_turn|><|user|>Differentiate f(x) = x^2 * sin(3x) step by step and box the final answer.<|end_turn|><|assistant|>"

  for label_prompt in \
    "Python::${PROMPT_PY}" \
    "C++::${PROMPT_CPP}" \
    "JavaScript::${PROMPT_JS}" \
    "Calculus::${PROMPT_CALC}"; do
    label="${label_prompt%%::*}"
    prompt="${label_prompt#*::}"
    echo ""
    echo "=== Smoke Test: ${label} ==="
    "${CLI_BIN}" \
      -m "${SMOKE_MODEL}" \
      -p "${prompt}" \
      -n "${N_PREDICT}" \
      --temp 0.2 \
      --no-display-prompt \
      -e
  done
fi

echo "Done: GGUF build and smoke checks finished."
