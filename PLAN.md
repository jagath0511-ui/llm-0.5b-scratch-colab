# Engineering Roadmap: ~0.5B STEM & Code Decoder-Only LLM from Scratch

> **Target Hardware:** Single Free Google Colab NVIDIA T4 (16 GB VRAM, Turing `sm_75`, 65 TFLOPS FP16 Tensor Core peak) via `colab-mcp`
> **Budget Hard Limit:** **$0.00** (100% free tier: Colab T4, optional Kaggle 30 hr/week T4 fallback, open-weight datasets, open-source tooling, free Hugging Face Hub account)
> **Workspace Root:** `C:\Users\gjaga\llm-0.5b-scratch`
> **Status:** Planning complete — training has **not** started yet.

---

## 1. Mission & Strict Domain Scope

Build, pretrain, instruction-tune, verify, quantize, and export a **~490M-parameter Llama-style decoder-only Transformer** from scratch that excels at:

1. **Mathematics** — arithmetic, algebra, calculus, linear algebra, probability/statistics, discrete math, differential equations, symbolic/LaTeX derivations, and step-by-step proofs.
2. **Science** — physics, chemistry, biology, computer science theory, engineering derivations, numerical problem solving, and clear conceptual explanations.
3. **Python** — idiomatic Python 3, standard library, algorithms/data structures, numerical/scientific computing, debugging, and line-by-line explanations.
4. **C** — ISO C11/C17, pointers, manual memory management, structs, undefined-behavior awareness, bitwise logic, systems/POSIX primitives, and compiler-clean code (`-Wall -Wextra -Werror`).
5. **C++** — modern C++17/C++20, templates, RAII, move semantics, STL containers/algorithms, smart pointers, OOP/generic design, and compiler-clean code.
6. **JavaScript** — modern ES2022+, async/await, closures, prototypes, array/object transforms, DOM/Node.js runtime fundamentals, algorithms, and debugging.

### Explicit Exclusions (Zero-Tolerance Data Filter)
- **Zero** history, literature, humanities, pop culture, trivia, news, celebrity bios, politics, law, marketing copy, SEO filler, recipes, roleplay, or generic chit-chat.
- Every token allocated during pretraining and SFT goes strictly toward STEM reasoning, code correctness, and clear technical explanation.

---

## 2. Target Repository Layout

```text
C:\Users\gjaga\llm-0.5b-scratch\
├── PLAN.md                       # This roadmap
├── FULL_SETUP_PROMPT.md          # Master prompt for agy swarm + colab-mcp
├── README.md                     # Existing workspace overview
├── configs/
│   ├── model_0.5b.yaml           # Frozen architecture hyperparameters
│   ├── tokenizer.yaml            # 32k BPE spec & special tokens
│   ├── data_mixture.yaml         # Streaming STEM/code datasets & weights
│   ├── pretrain_t4.yaml          # T4-safe pretraining loop config
│   ├── sft_t4.yaml               # SFT & completion-masking config
│   └── eval.yaml                 # Benchmarks & compiler harness config
├── src/
│   ├── __init__.py
│   ├── config.py                 # Typed dataclasses & config loader
│   ├── model.py                  # Llama-style decoder (RMSNorm, RoPE, SwiGLU, GQA)
│   ├── tokenizer.py              # BPE training, encoding, fertility checks
│   ├── data.py                   # Streaming filter, dedup, uint16 shard packer
│   ├── train_pretrain.py         # T4 fp16+GradScaler loop, AdamW8bit, resume
│   ├── train_sft.py              # Chat formatting & completion-only SFT loop
│   ├── verify.py                 # Sandboxed Python/C/C++/JS/SymPy verifier
│   ├── eval.py                   # Perplexity, code pass@1, math accuracy
│   └── export.py                 # HF safetensors + llama.cpp GGUF export & push
├── tests/
│   ├── test_tokenizer.py         # Code indent, C++/JS operators, LaTeX tests
│   ├── test_model.py             # Param count, shapes, causality, grad flow, KV cache
│   ├── test_data.py              # Domain filter, dedup, shard round-trip tests
│   └── test_verify.py            # Sandboxed compiler/runner safety tests
├── notebooks/
│   └── colab_runner.ipynb        # Thin Colab entry point driven via colab-mcp
├── scripts/
│   ├── run_smoke_100.sh          # Mandatory 100-step T4 smoke test gate
│   └── quantize_gguf.sh          # llama.cpp conversion & Q8_0 / Q4_K_M build
├── artifacts/                    # Local manifests/metrics (large weights in Drive/HF)
└── checkpoints/                  # Local staging (gitignored; synced to Drive/HF)
```

---

## 3. Dual-Sided Red Flag Audit (Pre-Flight Checks)

| Check | Status | Details & Mitigation |
| :--- | :--- | :--- |
| **$0 Budget Limit** | PASS | Free Colab T4 + optional Kaggle T4 (30 hr/week free) + free HF datasets/Hub. No paid APIs, no A100/Pro assumptions. |
| **T4 Precision Reality** | FLAG → MITIGATED | Turing `sm_75` has **no native `bf16` Tensor Cores**. Must use `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")`. |
| **Static VRAM Math** | PASS | Checked with exact formula `(P * bits) / 8 * 1.25` below (Section 3.1). `AdamW8bit` + gradient checkpointing keeps peak VRAM ~7.5–9.5 GiB / 15.0 GiB usable. |
| **32-bit AdamW Trap** | BLOCKED | Standard fp32 AdamW needs `7.31 GiB` raw (`9.13 GiB` ×1.25) static alone—leaves almost no room for activations/logits at `seq_len=2048`. Use `bitsandbytes.optim.AdamW8bit`. |
| **Logits Spike Trap** | MITIGATED | `bs=4, T=2048, V=32768` in fp32 logits = `1.00 GiB` (plus gradients = `2.00 GiB`). Use `micro_batch_size=2` and/or chunked cross-entropy loss. |
| **Throughput vs. Chinchilla** | REALISTIC FLAG | Free T4 hits **~3,000–6,000 tok/s**. Full Chinchilla (`20 × P ≈ 9.8B` tokens) is **450–900+ GPU hours**. Plan staged milestones (100M → 500M → 1B+ tokens) across resumable sessions (Section 10). |
| **Subprocess Safety (Stage 5)** | MITIGATED | Executing model-generated Python/C/C++/JS requires strict timeout (`5s`), isolated temp dir, restricted env/ulimits, and no network access. |

### 3.1 Exact VRAM Math (`P = 490,272,000`)

Using the conservative overhead formula `(Parameters × bits) / 8 × 1.25`:

| Component | Bytes/Param | Raw Size (GB) | Raw Size (GiB) | ×1.25 Safety (GiB) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Weights (`fp16` inference/autocast) | 2 | 0.981 | 0.913 | 1.142 | Deployment / KV-cache baseline |
| Master Weights (`fp32`) | 4 | 1.961 | 1.826 | 2.283 | Standard `GradScaler` stability |
| Gradients (`fp32`) | 4 | 1.961 | 1.826 | 2.283 | Safe accumulation before clip |
| Optimizer: `AdamW8bit` (`m` + `v`) | 2 | 0.981 | 0.913 | 1.142 | Block-wise quant scales add ~0.04 GiB |
| **Static Total (`fp32` + `AdamW8bit`)** | **10** | **4.903** | **4.566** | **5.708** | **Recommended T4 Training Config** |
| *Static Total (`fp32` + 32-bit AdamW)* | *16* | *7.844* | *7.306* | *9.132* | *Avoid on T4—high OOM risk* |
| *Static Total (`fp16` + `AdamW8bit`)* | *6* | *2.942* | *2.740* | *3.425* | *Fallback only; small LR underflow risk* |
| Activations (`grad_ckpt=True`, `bs=2, T=2048`) | — | ~1.2–2.0 | ~1.1–1.9 | — | Recomputed per layer during backward |
| Logits + CE (`fp32`, `bs=2, T=2048, V=32768`) | — | 0.537–1.074 | 0.500–1.000 | — | Halve further with chunked CE |
| **Estimated Peak Training VRAM** | — | **~7.5–9.5** | **~7.0–9.0** | — | **Comfortable margin on 15.0 GiB usable T4** |
| **Inference KV Cache (`fp16`, `bs=1, T=2048`)** | — | 0.050 | 0.047 (48 MiB) | — | GQA (`n_kv_heads=4`) keeps cache tiny |

---

## 4. Stage 0: Environment & Colab T4 Readiness

### Goals
Confirm `colab-mcp` connects cleanly from `agy`, verify the T4 runtime stack, mount persistent storage (Google Drive + HF Hub), and lock dependency versions.

### Existing `colab-mcp` Configuration
Configured in `C:\Users\gjaga\.gemini\config\mcp_config.json` (documented in `README.md`):
```json
"colab-mcp": {
  "command": "uvx",
  "args": [
    "--python",
    "3.13",
    "git+https://github.com/googlecolab/colab-mcp"
  ],
  "timeout": 300000
}
```

> **Note on Python Versions:** `colab-mcp` itself runs locally under Python `3.13` via `uvx`. The remote Colab VM ships its own Python runtime (typically 3.11/3.12). Pin remote training dependencies compatibly with the Colab VM's Python and CUDA build without downgrading local `colab-mcp`.

### Tasks
1. **Verify GPU & CUDA** in Colab:
   - Run `nvidia-smi`, confirm `Tesla T4`, total VRAM `15360 MiB`, compute capability `(7, 5)`.
   - Assert `not torch.cuda.is_bf16_supported()` is understood (even if emulated via software, **never** enable `bf16` on `sm_75`; enforce `fp16`).
2. **Install minimal pinned packages** on Colab (all open-source / $0):
   - `torch` (Colab pre-installed CUDA build), `bitsandbytes>=0.43`, `tokenizers>=0.20`, `datasets>=3.0`, `datasketch>=1.6`, `safetensors>=0.4`, `huggingface_hub>=0.25`, `pyyaml`, `tqdm`, `sympy`, `pytest`.
   - Verify `bitsandbytes.optim.AdamW8bit` runs a dummy CUDA step with zero libcuda errors.
   - Confirm SDPA backend availability (`torch.nn.functional.scaled_dot_product_attention` with `mem_efficient` / `math` kernels—note FlashAttention-2 requires Ampere `sm_80+`, so T4 uses PyTorch's Memory-Efficient / CuDNN-less SDPA kernel).
3. **Verify persistent storage**:
   - Mount Google Drive (`/content/drive/MyDrive/llm-0.5b-scratch/`) for checkpoint durability across disconnects.
   - Test a 10 MB write + read + SHA-256 check on Drive.
   - Verify free disk space on Colab local SSD (`df -h /content` — keep hot data shards on local SSD, not slow Drive FUSE).
4. **Verify local compiler/runtime tools** for Stage 5 verification (installable in Colab/Linux via `apt` if missing):
   - `python3`, `gcc` (C11/C17), `g++` (C++17/C++20), `node` (Node.js LTS).
5. **Set reproducibility seeds & telemetry**:
   - Global seed helper (`random`, `numpy`, `torch`, `torch.cuda`).
   - Free local logging via JSONL + CSV (`artifacts/metrics.jsonl`) so no paid W&B tier is required (optional TensorBoard on Drive).

### Exit Criteria
- `colab-mcp` executes a cell returning `Tesla T4`, exact VRAM, PyTorch/CUDA versions, working `AdamW8bit` step, working Drive mount, and available compilers (`gcc`, `g++`, `node`, `python3`).

---

## 5. Stage 1: Domain-Specific BPE Tokenizer (`32,768` Vocab)

### Design Rationale
A general-purpose tokenizer wastes vocabulary capacity on prose words, foreign news terms, and punctuation while splitting Python indentation (`    `), C++ operators (`->`, `::`, `<<=`, `std::`), JS tokens (`===`, `=>`, `?.`), and LaTeX (`\frac`, `\sum`, `\int`, `\partial`, `\sqrt`, `\leq`) into many single-character tokens. A dedicated **32,768-token (`2^15`) byte-level BPE** tokenizer maximizes sequence density inside `seq_len=2048` and keeps the embedding matrix Tensor Core–aligned (`uint16` compatible: max ID `32767 < 65535`).

### Specification (`configs/tokenizer.yaml`, `src/tokenizer.py`)
- **Algorithm:** Hugging Face `tokenizers` library — Byte-Level BPE (`ByteLevel` pre-tokenizer + decoder, `byte_fallback`-equivalent lossless round-trip for every UTF-8 byte).
- **Vocabulary Size:** `32,768` exact (including special tokens).
- **Pre-tokenization Strategy:**
  - **Do NOT** lowercase or strip accents/Unicode (preserves case-sensitive identifiers and Greek math symbols `α β γ Δ θ λ μ π σ Σ Ω`).
  - Split **single digits** (`[0-9]`) so arithmetic, floating-point values, hex literals, and indices generalize cleanly instead of creating arbitrary multi-digit chunks like `482`.
  - Explicitly preserve **runs of 2, 4, 8 spaces and tabs** (`\t`, `  `, `    `, `        `) so Python/JS/C indentation compresses into 1–2 tokens.
  - Explicitly group **multi-character code operators**:
    - C/C++: `->`, `::`, `<<`, `>>`, `<<=`, `>>=`, `<=`, `>=`, `==`, `!=`, `&&`, `||`, `++`, `--`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `/*`, `*/`, `//`, `...`, `##`, `template<`
    - JavaScript: `===`, `!==`, `=>`, `?.`, `??`, `??=`, `**`, `**=`, `>>>`, `>>>=`, `` ` ``, `${`
    - Python: `//`, `//=`, `**`, `**=`, `:=`, `->`, `"""`, `'''`, `!=`, `==`
  - Preserve **common LaTeX commands** (`\frac`, `\sqrt`, `\sum`, `\int`, `\prod`, `\lim`, `\partial`, `\nabla`, `\infty`, `\approx`, `\equiv`, `\neq`, `\leq`, `\geq`, `\in`, `\notin`, `\subset`, `\forall`, `\exists`, `\rightarrow`, `\Rightarrow`, `\iff`, `\cdot`, `\times`, `\pm`, `\begin`, `\end`, `\text`, `\mathbf`, `\mathrm`).
- **Reserved Special Tokens (fixed IDs `0–31`):**
  ```text
  0: <|pad|>          1: <|bos|>          2: <|eos|>          3: <|unk|>
  4: <|system|>       5: <|user|>         6: <|assistant|>    7: <|end_turn|>
  8: <|code_start|>   9: <|code_end|>    10: <|math_start|>  11: <|math_end|>
 12: <|think_start|> 13: <|think_end|>   14: <|lang_py|>     15: <|lang_c|>
 16: <|lang_cpp|>    17: <|lang_js|>     18: <|lang_math|>   19: <|lang_sci|>
 20–31: <|reserved_0|> .. <|reserved_11|>
  ```
- **Training Corpus:** ~300–500 MB balanced slice strictly sampled from Stage 3 filtered sources (20% Python, 15% C, 15% C++, 15% JS, 20% Math/LaTeX, 15% Science derivations & technical explanations).
- **Outputs:** `artifacts/tokenizer/tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, and `fertility_report.json`.

### Tests & Exit Criteria (`tests/test_tokenizer.py`)
1. Exact `len(vocab) == 32768`.
2. **100% lossless round-trip** (`decode(encode(x)) == x`) across Python, C, C++, JS, Unicode Greek/math symbols, and LaTeX snippets.
3. Single-digit integrity (`encode("2027")` splits into individual digits).
4. Indentation compression: 4-space and 8-space Python indents take fewer tokens than raw space count.
5. Operator preservation: `->`, `::`, `===`, `=>`, `?.`, `\frac` remain clean intact tokens or minimal merges.
6. **Fertility check**: Measure tokens/char and tokens/line against `gpt2`/`llama-2` tokenizer on a 200-sample STEM+code validation set; target **≥15–25% better compression** on code/LaTeX than general `gpt2` BPE.

---

## 6. Stage 2: ~0.5B Llama-Style Architecture (`src/config.py`, `src/model.py`)

### Exact Frozen Architecture Spec (`configs/model_0.5b.yaml`)

| Hyperparameter | Primary Spec (`490.27M`) | Optional Deeper Variant (`502.07M`) | Rationale |
| :--- | :---: | :---: | :--- |
| `vocab_size` | `32,768` | `32,768` | Power of 2 (`2^15`), matches Stage 1, `uint16` shards |
| `d_model` (`hidden_size`) | `1,280` | `1,280` | Multiple of 256, strong representational width |
| `n_layers` | `24` | `26` | Balanced depth vs. T4 backward latency |
| `n_heads` (`num_attention_heads`) | `20` | `20` | `head_dim = 1280 / 20 = 64` (power of 2 for SDPA) |
| `n_kv_heads` (`num_key_value_heads`) | `4` | `4` | 5:1 GQA ratio → 5× smaller KV cache |
| `head_dim` | `64` | `64` | Optimal Turing Tensor Core alignment |
| `d_ff` (`intermediate_size`) | `3,840` (`3.0×`) | `3,584` (`2.8×`) | Multiple of 256; SwiGLU capacity for code/math |
| `max_seq_len` | `2,048` | `2,048` | Fits T4 cleanly; RoPE enables later extension |
| `rope_theta` | `50,000.0` | `50,000.0` | Modern RoPE base for smooth long-context decay |
| `norm_type` / `rms_norm_eps` | `RMSNorm` / `1e-5` | `RMSNorm` / `1e-5` | Stable pre-norm in `fp32` internal variance |
| `mlp_act` | `SwiGLU` | `SwiGLU` | `silu(W_gate x) * (W_up x)` → `W_down` |
| `bias` | `False` | `False` | Llama-style bias-free linear layers |
| `tie_word_embeddings` | `True` | `True` | Saves 41.94M params & regularizes small LLM |
| `dropout` | `0.0` (pretrain) | `0.0` (pretrain) | Standard modern pretrain; optional `0.05` in SFT |
| **Exact Tied Parameter Count** | **`490,272,000`** | **`502,073,600`** | **Both strictly inside `480M–520M` target** |

### Exact Parameter Breakdown (Primary `490.27M` Config)

| Component | Formula | Count |
| :--- | :--- | ---: |
| `embed_tokens` (tied with `lm_head`) | `32,768 × 1,280` | `41,943,040` |
| Attention `q_proj` (per layer) | `1,280 × 1,280` | `1,638,400` |
| Attention `k_proj` (per layer) | `1,280 × (4 × 64)` | `327,680` |
| Attention `v_proj` (per layer) | `1,280 × (4 × 64)` | `327,680` |
| Attention `o_proj` (per layer) | `1,280 × 1,280` | `1,638,400` |
| MLP `gate_proj` + `up_proj` + `down_proj` (per layer) | `3 × (1,280 × 3,840)` | `14,745,600` |
| Norms `input_layernorm` + `post_attention_layernorm` | `2 × 1,280` | `2,560` |
| **Single Transformer Layer Subtotal** | — | **`18,680,320`** |
| **All 24 Transformer Layers** | `24 × 18,680,320` | **`448,327,680`** |
| Final `RMSNorm` (`norm.weight`) | `1,280` | `1,280` |
| **Grand Total (Tied Embeddings)** | — | **`490,272,000`** |
| Non-embedding parameters | `Total − embed_tokens` | `448,328,960` |
| *(Warning: Untied would exceed 520M gate)* | `Total + embed_tokens` | *`532,215,040`* |

### Implementation Details (`src/model.py`)
- **HF-Compatible Module Naming** (enables zero-friction `safetensors` → `llama.cpp` GGUF conversion in Stage 6):
  - `model.embed_tokens.weight`, `model.layers.{i}.self_attn.{q,k,v,o}_proj.weight`, `model.layers.{i}.mlp.{gate,up,down}_proj.weight`, `model.layers.{i}.{input_layernorm,post_attention_layernorm}.weight`, `model.norm.weight`, `lm_head.weight` (tied reference to `model.embed_tokens.weight`).
- **Pre-norm RMSNorm:** Cast input to `fp32` inside `RMSNorm`, compute `rsqrt(mean(x^2) + eps)`, multiply by learned `weight`, cast back to input dtype.
- **RoPE:** Precompute `cos`/`sin` cache up to `max_seq_len` in `fp32`; apply rotation to `q` and `k` in `fp32` then cast back to compute dtype. Match standard Hugging Face Llama half-split convention (`rotate_half`) so GGUF conversion is 100% weight-compatible.
- **GQA + SDPA:** Expand K/V heads via `repeat_interleave` or `enable_gqa=True` (when supported by PyTorch version), call `F.scaled_dot_product_attention(..., is_causal=True)`.
- **Gradient Checkpointing:** Configurable `use_gradient_checkpointing` wrapping each decoder block via `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`.
- **Chunked Cross-Entropy Loss Option:** Compute `lm_head` + `cross_entropy` in token chunks (e.g., `chunk_size=1024`) during training to avoid materializing full `[B, T, 32768]` `fp32` logits tensor on T4.
- **KV Cache:** Clean `past_key_values` path for fast Stage 5/6 autoregressive evaluation.
- **Initialization:** Normal `std=0.02`; residual projections (`o_proj`, `down_proj`) scaled by `0.02 / sqrt(2 * n_layers)` (GPT-2/Llama residual scaling); RMSNorm weights initialized to `1.0`.

### Unit Tests & Exit Criteria (`tests/test_model.py`)
1. Exact parameter assertion: `count_params(model) == 490_272_000` (and within `[480_000_000, 520_000_000]`).
2. Weight tying check: `model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()`.
3. **Strict Causality Test:** Changing token at index `t+1` produces `0.0` change in logits at indices `0..t`.
4. Forward/backward smoke test (CPU small config + Colab T4 full config) with `fp16` autocast: zero NaNs, finite gradients on every parameter.
5. **KV Cache Equivalence:** Prefill + incremental decode matches full-sequence logits within tolerance (`atol=1e-3` fp32).
6. Gradient checkpointing equivalence: Output & gradients match non-checkpointed forward/backward.
7. Chunked CE loss equivalence: Matches standard `F.cross_entropy` within `1e-5` (`fp32`).
8. Overfit tiny synthetic batch (16 tokens × 200 steps → loss `< 0.05`).

---

## 7. Stage 3: Curated High-Density STEM & Code Data Pipeline (`src/data.py`)

### Target Domain Mixture (100% Strictly STEM & Code)

| Domain Slice | Share | Primary Focus | Candidate Free/Open HF Datasets (Verify Access/License in Stage 3) |
| :--- | :---: | :--- | :--- |
| **Python Code + Explanations** | **25%** | Algorithms, stdlib, scientific Python, docstrings, tutoring | `HuggingFaceTB/smollm-corpus` (`python-edu`), `codeparrot/github-code-clean` (Python subset), `iamtarun/python_code_instructions_18k_alpaca` |
| **C & C++ Code + Explanations** | **22%** | ISO C11/C17, modern C++17/20, pointers, templates, STL, systems | `bigcode/the-stack-v2` or `bigcode/starcoderdata` (C/C++ subsets — *gated free HF license check*), `codeparrot/github-code-clean` (C/C++) |
| **JavaScript Code + Explanations** | **13%** | ES2022+, async/await, Node.js, algorithms, clean patterns | `bigcode/starcoderdata` (JS subset), `codeparrot/github-code-clean` (JS) |
| **Mathematics & Derivations** | **25%** | LaTeX proofs, textbooks, word problems, CoT solutions | `open-web-math/open-web-math`, `AI-MO/NuminaMath-CoT`, `microsoft/orca-math-word-problems-200k`, `meta-math/MetaMathQA` |
| **Science & CS Theory** | **15%** | Physics, chemistry, biology, algorithms, complexity, explanations | `HuggingFaceTB/finemath` (or `cosmopedia` STEM-only filtered subsets), `camel-ai/physics`, `camel-ai/chemistry`, `camel-ai/biology`, `open-web-math` science/CS slices |
| **History / Humanities / Trivia** | **0%** | **Explicitly forbidden** | Blocked by allowlist + keyword/regex/heuristic rejection filter |

> **Data Ground-Truth Rule:** Before streaming any dataset, `src/data.py` checks availability, gating status, license, and schema live via `datasets`. If a candidate dataset is gated without a free HF token or unavailable, log it and fall back to verified open alternatives—never fabricate dataset counts or silently drop domain balance.

### Filtering, Quality Scoring & Deduplication Pipeline
1. **Language & Syntax Gates (Code):**
   - Keep only `.py`, `.c`, `.h`, `.cpp`, `.hpp`, `.cc`, `.js`, `.mjs` files.
   - **Static syntax check on sample/stream:** Python via `ast.parse()` (reject broken snippets during pretraining clean pass, retain a tiny 1% debugging slice only in SFT). JS/C/C++ brace/delimiter balance and structural token check.
   - Reject minified bundles (`max_line_length > 200`, `avg_line_length > 100`), generated lockfiles, vendored libraries, autogenerated protobufs, license-only headers, and pure comment/stub files.
   - Require alphanumeric ratio `>= 0.25`, length between `100` chars and `100,000` chars, and comment+code quality heuristic (prefer files containing docstrings or explanatory comments!).
2. **STEM Density Gate (Math & Science Text):**
   - Positive signal scoring: require presence of mathematical notation (`$`, `\frac`, `=`, `∑`, `∫`, `theorem`, `proof`, `derivation`, `equation`, `algorithm`, `complexity`, `molecule`, `velocity`, `force`, `probability`, `matrix`, `derivative`, `O(`) above configurable density threshold.
   - **Negative Blocklist Filter:** Reject documents containing high density of disallowed topics (history centuries/wars/dynasties/biographies, pop culture, celebrity/sports news, politics/elections, recipes, novels/fiction, SEO/shopping spam, StackOverflow off-topic chat).
   - Reject boilerplate web garbage (cookie banners, navigation menus, privacy policies, URL/link lists).
3. **Two-Level Deduplication:**
   - **Exact:** SHA-256 hash of normalized text (collapse whitespace, strip trailing spaces) → O(1) drop.
   - **Near-Duplicate:** `datasketch` **MinHash LSH** (5-gram shingles, 128 permutations, Jaccard threshold `0.85`) within rolling shard batches to prevent Colab RAM bloat (stream in bounded chunks, flush state).
4. **Shard Packing Format (`uint16` Binary Shards):**
   - Wrap each document with domain tag token + `<|bos|>` ... `<|eos|>` (e.g., `<|lang_py|>` for Python, `<|lang_cpp|>` for C++, `<|lang_math|>` for Math, `<|lang_sci|>` for Science).
   - Concatenate and pack into contiguous flat `numpy.uint16` arrays (`*.bin`, e.g., `50M` tokens ≈ `100 MB` per shard) for zero-overhead `np.memmap` loading!
   - Write a deterministic `manifest.json` per shard containing: source dataset names, per-domain token counts, raw vs. kept counts, rejection reasons breakdown, SHA-256 checksum, and tokenizer hash.
   - Reserve a **strictly held-out validation shard** (~2M–5M tokens balanced across all 6 domains) never seen during training.

### Exit Criteria (`tests/test_data.py`)
- Sample 50 random kept records and 50 rejected records to `artifacts/data_audit_sample.jsonl` and confirm **0% non-STEM fluff** in kept samples.
- Shard round-trip test confirms `uint16` decoding reconstructs exact text, exact `<|eos|>` boundaries, and valid manifest checksums.
- Deduplication test confirms synthetic exact & 90%-similar near-duplicates are dropped.
- Streaming throughput test verifies Colab RAM stays well under `6 GB` (out of ~12.7 GB free Colab system RAM).

---

## 8. Stage 4: Pretraining (`src/train_pretrain.py`, `configs/pretrain_t4.yaml`)

### T4-Safe, Aggressive Convergence Configuration

| Hyperparameter | Smoke Gate (100 steps) | Phase 1 (Base STEM/Code) | Phase 2 (High-Density Cool-Down) |
| :--- | :---: | :---: | :---: |
| Precision | `fp16` autocast + `GradScaler` | `fp16` autocast + `GradScaler` | `fp16` autocast + `GradScaler` |
| Optimizer | `bitsandbytes.optim.AdamW8bit` | `AdamW8bit` (`β1=0.9, β2=0.95, ε=1e-8`) | `AdamW8bit` (`β1=0.9, β2=0.95, ε=1e-8`) |
| `seq_len` | `1,024` (verify `2,048` too) | `1,024` → `2,048` (curriculum) | `2,048` |
| `micro_batch_size` | `2` | `2` (or `4` if VRAM `<12 GiB`) | `2` |
| `grad_accum_steps` | `8` | `32` (at `T=2048` → `131,072` tok/step) | `32` (`131,072` tok/step) |
| Peak Learning Rate | `6e-4` | **`6e-4`** (aggressive for 0.5B scratch) | `1.5e-4` → `1e-5` |
| Min LR / Schedule | Linear warmup | Cosine decay → **`6e-5`** (10% of peak) | WSD / linear cool-down to `1e-5` |
| Warmup | `10` steps | `3–5%` of total phase steps | `100` steps |
| Weight Decay | `0.1` | `0.1` (excluded: 1D norms, embeddings) | `0.05` |
| Gradient Clip | `1.0` (global norm) | `1.0` | `1.0` |
| Gradient Checkpointing | `True` | `True` | `True` |
| Chunked CE Loss | `chunk_size=1024` | `chunk_size=1024` | `chunk_size=1024` |
| Data Quality Tier | Mixed sample | Full filtered STEM + Code shards | Curated textbooks, derivations & cleanest code |

> **Why "Aggressive" Updates Work Safely at 0.5B:** Smaller decoder models tolerate slightly higher peak LR (`5e-4` to `8e-4`) than 7B+ models when paired with `β2=0.95`, linear warmup, cosine decay, grad norm clipping at `1.0`, and residual output projection scaling (`0.02 / sqrt(2L)`). If loss spikes or `GradScaler` drops scale repeatedly below `1.0`, automatically halve LR to `4e-4` and increase warmup.

### Mandatory 100-Step T4 Smoke Test Gate (`scripts/run_smoke_100.sh`)
**Do NOT launch multi-hour pretraining until ALL 6 checks pass on the live T4:**
1. Exact parameter count printed & verified: `490,272,000` (inside `480M–520M`).
2. Loss decreases cleanly (e.g., starts near `ln(32768) ≈ 10.40`, trends monotonically downward over 100 steps with zero `NaN`/`Inf`).
3. `GradScaler` scale stays healthy (no repeated underflow collapse to `< 1.0`).
4. Peak `torch.cuda.max_memory_allocated()` stays **`<= 13.5 GiB`** (leaving `>= 1.5 GiB` headroom on 15.0 GiB usable T4).
5. Sustained **measured throughput (tokens/sec)** recorded honestly from step 20–100 (excluding warmup compilation).
6. **Checkpoint kill-and-resume test:** Save at step 50, destroy process/objects, reload at step 50, verify step 51 loss matches continuous run within floating-point tolerance (`< 1e-2`).

### Robust Checkpointing & Disconnect-Proof Resume
Free Colab sessions can disconnect unexpectedly at any time. Checkpoint **atomically** (write to `.tmp` → `fsync` → rename) every:
- **`250` optimizer steps** OR **`20 minutes` wall-clock** (whichever fires first).
- Sync latest checkpoint asynchronously/sequentially to **Google Drive** (`/content/drive/MyDrive/llm-0.5b-scratch/checkpoints/`) and optionally push rolling snapshots to a private free **Hugging Face Hub** repo (`<user>/stem-code-0.5b-ckpts`).
- Keep rolling window: `latest.pt`, `best_val.pt`, and last 2 milestone snapshots (prevent filling free 15 GB Google Drive quota! Note: one full `fp32+AdamW8bit` checkpoint = `~4.9 GB`, so keep at most **2 full training checkpoints** on a 15 GB Drive — or store `fp16` milestone weights only `~1.0 GB` alongside 1 resumable full state!).

Each resumable checkpoint stores:
- `model` (`state_dict`), `optimizer` (`AdamW8bit.state_dict()`), `scaler` (`GradScaler.state_dict()`)
- `step`, `tokens_seen`, `best_val_loss`, `lr`
- `data_cursor` (`shard_idx`, `token_offset`, `epoch`, deterministic permutation seed)
- `rng_states` (`python`, `numpy`, `torch`, `torch.cuda`)
- `config.yaml` snapshot + `tokenizer_sha256`

### Monitoring & Auto-Recovery
- Evaluate held-out STEM validation loss every `250` steps (split by domain: `val_py`, `val_c`, `val_cpp`, `val_js`, `val_math`, `val_sci`).
- Log `step`, `tokens_seen`, `loss`, `val_loss_per_domain`, `lr`, `grad_norm`, `scaler_scale`, `tok_per_sec`, `vram_gb`, `elapsed_s` to `metrics.jsonl`.
- Watch for: loss spike `> 3×` moving average (rollback to previous checkpoint + lower LR), `NaN` gradient (skip step / halve scale), or domain imbalance (reweight shard sampler if one domain plateaus early).

---

## 9. Stage 5: Post-Training / SFT + Automated Verification (`src/train_sft.py`, `src/verify.py`)

### SFT Objective
Convert the pretrained base model into a clear, disciplined STEM tutor and accurate coder that **explains step-by-step reasoning** and emits **compilable, runnable code** in Python, C, C++, and JavaScript.

### Chat Template (Using Stage 1 Special Tokens)
```text
<|system|>
You are a precise STEM and programming assistant specializing in Mathematics, Science, Python, C, C++, and JavaScript. Explain reasoning step by step and write clean, correct, runnable code.<|end_turn|>
<|user|>
{instruction}<|end_turn|>
<|assistant|>
<|think_start|>
{step_by_step_derivation_or_plan}
<|think_end|>
{explanation_and_fenced_code_block}<|end_turn|><|eos|>
```
- **Completion-Only Loss Masking:** Set labels to `-100` for `<|system|>`, `<|user|>`, and prompt tokens. Compute cross-entropy loss **strictly** on `<|assistant|> ... <|eos|>`.

### SFT Data Sources (Free/Open, Strictly STEM + Code)
- **Math Explanations & CoT:** `AI-MO/NuminaMath-CoT`, `microsoft/orca-math-word-problems-200k`, `meta-math/MetaMathQA` (filtered for clear step-by-step derivations + boxed final answers).
- **Python / C / C++ / JS Instructions:** Open code-instruction datasets filtered strictly to the 4 target languages (`iamtarun/python_code_instructions_18k_alpaca`, `HuggingFaceH4/CodeAlpaca_20K` filtered to Py/C/C++/JS, `glaiveai/glaive-code-assistant-v3` filtered strictly to Py/C/C++/JS, `OpenCoder-LLM` open SFT slices if ungated).
- **Science Explanations:** `camel-ai/physics`, `camel-ai/chemistry`, `camel-ai/biology` (verified step-by-step solutions).
- **Rejection-Sampled Self-Verified Pairs (Bonus Loop):** Generate `k=4` candidate solutions per prompt from Checkpoint SFT-v1, keep **only** answers passing Stage 5 automated compiler/execution/SymPy verification, and run 1 light epoch of SFT-v2!

### SFT Hyperparameters (T4-Safe)
- Optimizer: `AdamW8bit`, `fp16` + `GradScaler`, gradient checkpointing ON.
- Peak LR: `2e-5` (cosine decay to `2e-6`), warmup `5%`, weight decay `0.01`, optional dropout `0.05`.
- Effective batch size: `32–64` packed or length-bucketed sequences (`seq_len=2048`), `2–3` epochs.
- Expected runtime: **~1–4 hours** on T4 for 20k–50k high-quality instruction examples!

### Automated Verification Harness (`src/verify.py`)
Every code/math sample (and evaluation output) passes through a **sandboxed** local/Colab verifier:

| Domain | Verification Command / Method | Pass Criteria |
| :--- | :--- | :--- |
| **Python** | `python3 -I -S` or isolated temp script (`timeout=5s`) + unit-test assertions | Exit code `0`, zero traceback, exact expected stdout/return values |
| **C** | `gcc -std=c11 -Wall -Wextra -Werror -O2 prog.c -lm -o prog` → run (`timeout=5s`) | Zero compiler warnings/errors + exact test-case outputs |
| **C++** | `g++ -std=c++17 -Wall -Wextra -Werror -O2 prog.cpp -o prog` → run (`timeout=5s`) | Zero compiler warnings/errors + exact test-case outputs |
| **JavaScript** | `node --check prog.js` → run via `node prog.js` (`timeout=5s`) | Zero syntax/runtime errors + exact test-case outputs |
| **Mathematics** | Extract `\boxed{...}` / final expression; compare via `sympy.simplify(pred - ref) == 0` or numeric tolerance (`1e-6`) | Exact symbolic or numeric equivalence |

**Sandboxing Guardrails:**
- Create a fresh `tempfile.TemporaryDirectory()` per test run and delete immediately afterward.
- Enforce wall-clock timeout (`5s`), CPU time limit (`resource.RLIMIT_CPU`), memory cap (`RLIMIT_AS` where compatible), stripped environment variables, and output truncation (`64 KB` max).
- Block dangerous imports/syscalls statically before execution (`os.system`, `subprocess`, `socket`, `urllib`, `requests`, `shutil.rmtree`, `open(..., 'w')` outside temp dir) as defense-in-depth.

### Exit Criteria
- Verified SFT subset achieves high compile/run pass rates on held-out checks.
- SFT loss converges smoothly without catastrophic forgetting (base held-out STEM perplexity checked pre- vs. post-SFT).

---

## 10. Realistic T4 Throughput & Multi-Session Training Plan

> **Honest Hardware Math (Do Not Overpromise):**
> An NVIDIA T4 has `65 TFLOPS` peak FP16 Tensor Core compute. Training a `490.27M` parameter model with gradient checkpointing requires roughly `8 × P ≈ 3.92 × 10^9` FLOPs/token (forward + recompute + backward). At realistic PyTorch eager/SDPA efficiency (`20%–38%` MFU including Python/data overhead), a single free Colab T4 sustains:
>
> **~3,000 – 6,000 tokens/sec** *(exact value measured in Stage 4 smoke test)*.

| Training Milestone | Total Tokens | Ratio (`tokens / P`) | Time @ `3,000 tok/s` | Time @ `4,500 tok/s` | Time @ `6,000 tok/s` | Realistic Free-Tier Strategy |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Smoke Test (`100` steps) | `~13M` | `0.03×` | `1.2h` (or `~4 min` at `bs=2,ga=8`) | `~4 min` | `~3 min` | Single session validation gate |
| Milestone A (Prototype) | `100M` (`0.1B`) | `0.20×` | `9.3 hrs` | `6.2 hrs` | `4.6 hrs` | 1–2 Colab sessions |
| Milestone B (Usable Base) | `500M` (`0.5B`) | `1.02×` | `46.3 hrs` | `30.9 hrs` | `23.1 hrs` | 5–8 sessions (Colab + Kaggle T4) |
| Milestone C (Strong Narrow Base) | `1.0B` | `2.04×` | `92.6 hrs` | `61.7 hrs` | `46.3 hrs` | ~1.5–3 weeks free-tier rotation |
| Milestone D (High-Quality) | `2.0B` | `4.08×` | `185.2 hrs` | `123.5 hrs` | `92.6 hrs` | Multi-week dedicated schedule |
| *Chinchilla Optimal (`20 × P`)* | *`9.8B`* | *`20.0×`* | *`907 hrs`* | *`605 hrs`* | *`454 hrs`* | *Out of reach for a single free T4* |

### Practical Free-Tier Execution Strategy ($0 Budget)
1. **Start at Milestone A (`100M` tokens)** + SFT to validate the entire end-to-end pipeline (tokenizer → pretrain → SFT → compiler verify → GGUF export) early!
2. **Scale to Milestone B (`500M`–`1B` tokens)** with aggressive curriculum quality filtering—a 0.5B model trained on **1B ultra-clean, zero-fluff STEM/code tokens** dramatically outperforms one trained on 1B noisy web tokens.
3. **Optional $0 Acceleration:** Alternate free **Google Colab T4** sessions with **Kaggle free GPU quota (30 hrs/week, T4 ×2 or P100)** by resuming directly from the exact same `latest.pt` checkpoint stored on Hugging Face Hub / Drive!
4. **Never waste compute on unverified restarts:** Always record `step`, `tokens_seen`, `data_cursor`, and `val_loss` before ending any session.

---

## 11. Stage 6: Evaluation, Quantization & Export (`src/eval.py`, `src/export.py`, `scripts/quantize_gguf.sh`)

### Domain-Specific Evaluation Suite (`configs/eval.yaml`)
All scores computed from actual executed runs (zero fabricated metrics):
1. **Held-out Perplexity (PPL):** Separate PPL on held-out `val_py`, `val_c`, `val_cpp`, `val_js`, `val_math`, `val_sci`.
2. **Python Code Generation (`pass@1`):** Subset of `HumanEval` / `MBPP` executed in Stage 5 sandbox.
3. **C, C++, JavaScript Code Generation (`compile_rate`, `pass@1`):** Curated unit-test suite (30–50 tasks per language: pointers, structs, recursion, sorting, STL/templates, async/promises, array ops) compiled with strict `-Wall -Wextra -Werror` and executed via `src/verify.py`.
4. **Mathematics (`exact_match`):** `GSM8K` test subset (e.g., 200 items) + `MATH` level 1–3 subset (100 items) checked with SymPy/numeric equivalence.
5. **Concept Explanation Check:** Fixed rubric prompt pack (12 STEM/code questions requiring clear derivation + working example, manually spot-checked for accuracy and zero fluff).
6. **Zero-Fluff Sanity Check:** Verify model handles out-of-domain trivia gracefully (does not waste capacity hallucinating historical narratives) and stays focused on STEM/code.

### Hugging Face `safetensors` Export (`src/export.py`)
1. Save weights in standard `LlamaForCausalLM` Hugging Face format (`fp16` `model.safetensors`, `config.json` with `architectures: ["LlamaForCausalLM"]`, `tie_word_embeddings: true`, `rope_theta: 50000.0`, `rms_norm_eps: 1e-5`, `vocab_size: 32768`, `hidden_size: 1280`, `num_hidden_layers: 24`, `num_attention_heads: 20`, `num_key_value_heads: 4`, `intermediate_size: 3840`).
2. Copy Stage 1 tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`) and `generation_config.json`.
3. Verify reload parity with `transformers.AutoModelForCausalLM.from_pretrained(...)`: exact logit match (`atol=1e-2` in `fp16`) against custom `src/model.py`.

### GGUF Quantization via `llama.cpp` (`scripts/quantize_gguf.sh`)
Estimated artifact sizes for `490,272,000` parameters (exact size measured after export):

| Format | Formula / Bits per Param | Estimated Size | Purpose |
| :--- | :---: | :---: | :--- |
| `model.safetensors` (`fp16`) | `490.27M × 2 B` | `~981 MB` (`0.91 GiB`) | HF canonical checkpoint / LoRA / further SFT |
| `model-f16.gguf` | `fp16` + GGUF header | `~985 MB` | Intermediate quantization input |
| **`model-Q8_0.gguf`** | `~8.5 bpp` (block-quantized) | **`~521 MB` (`0.49 GiB`)** | Near-lossless local CPU/GPU inference |
| **`model-Q4_K_M.gguf`** | `~4.85–5.5 bpp` (mixed K-quant) | **`~297–340 MB` (`~0.28–0.32 GiB`)** | Fast edge/laptop/phone inference |

Example conversion commands (executed in Colab/Linux during Stage 6):
```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cmake -B llama.cpp/build -S llama.cpp && cmake --build llama.cpp/build --config Release -j
python3 llama.cpp/convert_hf_to_gguf.py exports/hf_fp16 --outtype f16 --outfile exports/stem-code-0.5b-f16.gguf
./llama.cpp/build/bin/llama-quantize exports/stem-code-0.5b-f16.gguf exports/stem-code-0.5b-Q8_0.gguf Q8_0
./llama.cpp/build/bin/llama-quantize exports/stem-code-0.5b-f16.gguf exports/stem-code-0.5b-Q4_K_M.gguf Q4_K_M
```
- **Smoke test quantized inference** with `llama-cli` on 4 prompts (1 Python, 1 C++, 1 JS, 1 Calculus) verifying coherent output, zero garbage tokens, and clean `<|eos|>` stop.

### Hugging Face Hub Push (Free Tier)
- Confirm repo name & visibility (`public` vs `private`) with user **before** uploading.
- Push via `huggingface_hub.HfApi().upload_folder(...)`: `model.safetensors`, `config.json`, tokenizer files, `stem-code-0.5b-Q8_0.gguf`, `stem-code-0.5b-Q4_K_M.gguf`, `eval_report.json`, and an honest `README.md` model card listing exact parameter count, training tokens, data sources, measured benchmarks, known limitations, and license.

---

## 12. Overall Definition of Done

- [ ] Stage 0 verified: `colab-mcp` live on T4, `AdamW8bit` + `fp16` + `GradScaler` + Drive mount + compilers confirmed.
- [ ] Stage 1 verified: 32,768-vocab STEM/code BPE tokenizer passes 100% lossless round-trip & fertility beat vs. `gpt2`.
- [ ] Stage 2 verified: `src/model.py` has exact `490,272,000` tied parameters (within `480M–520M`) and passes all 8 unit tests.
- [ ] Stage 3 verified: Streaming pipeline packs `uint16` shards with 0% non-STEM fluff, dedup active, manifests checksummed.
- [ ] Stage 4 smoke test passed (100 steps, no NaN, VRAM `<= 13.5 GiB`, measured tok/s logged, exact checkpoint resume confirmed) & target milestone checkpointed cleanly.
- [ ] Stage 5 complete: Completion-only SFT + sandboxed Python/C/C++/JS/SymPy verification harness executed cleanly.
- [ ] Stage 6 complete: HF `safetensors` + GGUF `Q8_0` & `Q4_K_M` built, smoke-tested with `llama-cli`, benchmarked honestly, and ready/pushed to HF Hub.
