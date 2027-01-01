"""Stage 2 unit tests for LlamaForCausalLM (PLAN.md Section 6)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import ModelConfig, load_model_config, save_config
from src.model import LlamaForCausalLM, chunked_cross_entropy, count_params


def _make_small_config(**overrides: object) -> ModelConfig:
    params: dict[str, object] = {
        "vocab_size": 256,
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16,
        "d_ff": 128,
        "max_seq_len": 64,
        "rope_theta": 50000.0,
        "rms_norm_eps": 1.0e-5,
        "bias": False,
        "tie_word_embeddings": True,
        "dropout": 0.0,
        "use_gradient_checkpointing": False,
        "chunked_ce_size": 0,
    }
    params.update(overrides)
    return ModelConfig(**params)  # type: ignore[arg-type]


def test_1_exact_parameter_count_meta(tmp_path: Path) -> None:
    """Test 1: Exact parameter count == 490_272_000 on meta device + HF naming."""
    cfg_path = REPO_ROOT / "configs" / "model_0.5b.yaml"
    cfg = load_model_config(cfg_path)

    assert cfg.expected_param_count() == 490_272_000
    assert 480_000_000 <= cfg.expected_param_count() <= 520_000_000

    # Round-trip YAML serialization check
    saved = save_config(cfg, tmp_path / "model_roundtrip.yaml")
    reloaded = load_model_config(saved)
    assert reloaded == cfg

    with torch.device("meta"):
        model = LlamaForCausalLM(cfg)

    n_params = count_params(model, deduplicate_tied=True)
    assert n_params == 490_272_000
    assert 480_000_000 <= n_params <= 520_000_000

    # Verify exact Hugging Face-compatible module naming
    state_keys = set(model.state_dict().keys())
    expected_sample_keys = {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        f"model.layers.{cfg.n_layers - 1}.self_attn.o_proj.weight",
    }
    assert expected_sample_keys.issubset(state_keys)


def test_2_weight_tying_pointer() -> None:
    """Test 2: Tied lm_head shares exact storage pointer with embed_tokens."""
    torch.manual_seed(0)
    tied_model = LlamaForCausalLM(_make_small_config(tie_word_embeddings=True))
    assert (
        tied_model.lm_head.weight.data_ptr()
        == tied_model.model.embed_tokens.weight.data_ptr()
    )

    untied_cfg = _make_small_config(tie_word_embeddings=False)
    untied_model = LlamaForCausalLM(untied_cfg)
    assert (
        untied_model.lm_head.weight.data_ptr()
        != untied_model.model.embed_tokens.weight.data_ptr()
    )
    assert count_params(untied_model) == count_params(tied_model) + (
        untied_cfg.vocab_size * untied_cfg.d_model
    )


def test_3_strict_causality() -> None:
    """Test 3: Mutating token t+1 causes exact 0.0 change in logits 0..t."""
    torch.manual_seed(42)
    cfg = _make_small_config()
    model = LlamaForCausalLM(cfg).eval()

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        base_logits = model(x).logits
    assert base_logits is not None

    for t in (0, 4, 10, 14):
        x_mut = x.clone()
        x_mut[:, t + 1] = (x_mut[:, t + 1] + 7) % cfg.vocab_size
        with torch.no_grad():
            mut_logits = model(x_mut).logits
        assert mut_logits is not None
        max_diff = (mut_logits[:, : t + 1, :] - base_logits[:, : t + 1, :]).abs().max().item()
        assert max_diff == 0.0, f"Causality violated at t={t}: max_diff={max_diff}"


def test_4_forward_backward_smoke() -> None:
    """Test 4: Forward/backward smoke test produces zero NaNs and finite grads."""
    torch.manual_seed(7)
    cfg = _make_small_config()
    model = LlamaForCausalLM(cfg).train()

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(x, labels=x)
    assert out.loss is not None
    assert out.logits is not None
    assert torch.isfinite(out.loss).item()
    assert torch.isfinite(out.logits).all().item()

    out.loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all().item(), f"Non-finite gradient for {name}"


def test_5_kv_cache_equivalence() -> None:
    """Test 5: Prefill + incremental decode matches full-sequence logits (atol=1e-3)."""
    torch.manual_seed(123)
    cfg = _make_small_config()
    model = LlamaForCausalLM(cfg).eval()

    seq_len = 14
    x = torch.randint(0, cfg.vocab_size, (2, seq_len))

    with torch.no_grad():
        full_logits = model(x, use_cache=False).logits
        assert full_logits is not None

        # Prefill first 6 tokens, then decode 1 token at a time
        prefill_len = 6
        prefill_out = model(x[:, :prefill_len], use_cache=True)
        assert prefill_out.logits is not None and prefill_out.past_key_values is not None
        cached_parts = [prefill_out.logits]
        past_kv = prefill_out.past_key_values

        for pos in range(prefill_len, seq_len):
            step_out = model(x[:, pos : pos + 1], past_key_values=past_kv, use_cache=True)
            assert step_out.logits is not None and step_out.past_key_values is not None
            cached_parts.append(step_out.logits)
            past_kv = step_out.past_key_values

        cached_logits = torch.cat(cached_parts, dim=1)
        assert torch.allclose(cached_logits, full_logits, atol=1e-3)

        # Also verify multi-token chunk decode with non-zero past_len
        chunk_out = model(x[:, prefill_len:seq_len], past_key_values=prefill_out.past_key_values, use_cache=True)
        assert chunk_out.logits is not None
        chunk_logits = torch.cat([prefill_out.logits, chunk_out.logits], dim=1)
        assert torch.allclose(chunk_logits, full_logits, atol=1e-3)


def test_6_gradient_checkpointing_equivalence() -> None:
    """Test 6: Checkpointed forward/backward matches non-checkpointed outputs & grads."""
    torch.manual_seed(99)
    cfg_plain = _make_small_config(use_gradient_checkpointing=False, chunked_ce_size=0)
    model_plain = LlamaForCausalLM(cfg_plain).train()

    cfg_ckpt = _make_small_config(use_gradient_checkpointing=True, chunked_ce_size=0)
    model_ckpt = copy.deepcopy(model_plain)
    model_ckpt.cfg = cfg_ckpt
    model_ckpt.model.gradient_checkpointing = True
    model_ckpt.train()

    x = torch.randint(0, cfg_plain.vocab_size, (2, 16))
    out_plain = model_plain(x, labels=x)
    out_ckpt = model_ckpt(x, labels=x)

    assert out_plain.loss is not None and out_ckpt.loss is not None
    assert out_plain.logits is not None and out_ckpt.logits is not None
    assert torch.allclose(out_plain.logits, out_ckpt.logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_plain.loss, out_ckpt.loss, atol=1e-5, rtol=1e-5)

    out_plain.loss.backward()
    out_ckpt.loss.backward()

    for (name_p, param_p), (name_c, param_c) in zip(
        model_plain.named_parameters(), model_ckpt.named_parameters()
    ):
        assert name_p == name_c
        assert param_p.grad is not None and param_c.grad is not None
        assert torch.allclose(param_p.grad, param_c.grad, atol=1e-5, rtol=1e-5), (
            f"Gradient mismatch for {name_p}"
        )


def test_7_chunked_ce_loss_equivalence() -> None:
    """Test 7: Chunked CE matches F.cross_entropy within 1e-5 fp32 (with -100 labels)."""
    torch.manual_seed(2027)
    cfg = _make_small_config(chunked_ce_size=0)
    model_ref = LlamaForCausalLM(cfg).train()
    model_chunk = copy.deepcopy(model_ref).train()

    x = torch.randint(0, cfg.vocab_size, (2, 20))
    labels = x.clone()
    # Mask first 6 tokens (simulating prompt + an entire ignored chunk when chunk_size=5)
    labels[:, :6] = -100
    labels[1, 10:15] = -100

    # Reference via explicit F.cross_entropy
    out_ref = model_ref(x, labels=labels, chunked_ce_size=0)
    assert out_ref.logits is not None and out_ref.loss is not None
    shift_logits = out_ref.logits[:, :-1, :].contiguous().view(-1, cfg.vocab_size)
    shift_labels = labels[:, 1:].contiguous().view(-1)
    manual_ce = F.cross_entropy(shift_logits.float(), shift_labels, ignore_index=-100)
    assert abs(out_ref.loss.item() - manual_ce.item()) < 1e-5

    # Model forward with chunked CE avoids materializing full logits
    out_chunk = model_chunk(x, labels=labels, chunked_ce_size=5)
    assert out_chunk.logits is None
    assert out_chunk.loss is not None
    assert abs(out_chunk.loss.item() - manual_ce.item()) < 1e-5

    out_ref.loss.backward()
    out_chunk.loss.backward()
    for (name_r, param_r), (name_c, param_c) in zip(
        model_ref.named_parameters(), model_chunk.named_parameters()
    ):
        assert name_r == name_c
        assert param_r.grad is not None and param_c.grad is not None
        assert torch.allclose(param_r.grad, param_c.grad, atol=1e-5, rtol=1e-5), (
            f"Chunked CE grad mismatch for {name_r}"
        )

    # Direct helper check with all-ignored labels returns finite 0.0
    hs = torch.randn(1, 6, cfg.d_model, requires_grad=True)
    all_ignored = torch.full((1, 6), -100, dtype=torch.long)
    zero_loss = chunked_cross_entropy(hs, all_ignored, model_ref.lm_head, chunk_size=2)
    assert zero_loss.item() == 0.0
    assert torch.isfinite(zero_loss).item()


def test_model_30m_exact_parameter_count() -> None:
    """Verify configs/model_30m.yaml has exact parameter count == 31,466,880."""
    cfg_path = REPO_ROOT / "configs" / "model_30m.yaml"
    cfg = load_model_config(cfg_path)
    assert cfg.expected_param_count() == 31_466_880

    with torch.device("meta"):
        model = LlamaForCausalLM(cfg)
    assert count_params(model, deduplicate_tied=True) == 31_466_880


def test_8_overfit_tiny_batch() -> None:
    """Test 8: Overfit tiny synthetic batch (16 tokens x 200 steps -> loss < 0.05)."""
    torch.manual_seed(11)
    cfg = _make_small_config(vocab_size=128, chunked_ce_size=0)
    model = LlamaForCausalLM(cfg).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    x = torch.randint(0, cfg.vocab_size, (1, 16))
    final_loss = float("inf")
    for _ in range(200):
        optimizer.zero_grad(set_to_none=True)
        out = model(x, labels=x)
        assert out.loss is not None
        out.loss.backward()
        optimizer.step()
        final_loss = out.loss.item()

    assert final_loss < 0.05, f"Failed to overfit tiny batch: final_loss={final_loss}"
