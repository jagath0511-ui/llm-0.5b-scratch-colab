"""Llama-style decoder-only Transformer with Hugging Face-compatible naming."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.config import ModelConfig

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class CausalLMOutput:
    """Structured output returned by LlamaForCausalLM.forward."""

    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    past_key_values: Optional[KVCache] = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed internally in fp32."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_fp32 * torch.rsqrt(variance + self.eps)
        return (x_norm * self.weight.to(torch.float32)).to(input_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-split rotation matching Hugging Face Llama RoPE convention."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Precomputed fp32 cosine/sine RoPE cache with dynamic extension."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 50000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        self.max_seq_len = max(self.max_seq_len, seq_len)
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        positions = torch.arange(self.max_seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self,
        seq_len: int,
        past_len: int,
        device: torch.device,
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids is not None:
            needed = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 1
        else:
            needed = past_len + seq_len

        if needed > self.cos_cached.shape[0] or self.cos_cached.device != device:
            self._build_cache(max(needed, self.max_seq_len), device=device)

        if position_ids is not None:
            cos = self.cos_cached[position_ids].unsqueeze(1)
            sin = self.sin_cached[position_ids].unsqueeze(1)
        else:
            cos = self.cos_cached[past_len : past_len + seq_len].unsqueeze(0).unsqueeze(0)
            sin = self.sin_cached[past_len : past_len + seq_len].unsqueeze(0).unsqueeze(0)
        return cos, sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply half-split RoPE to query and key tensors in fp32."""
    q_dtype, k_dtype = q.dtype, k.dtype
    cos_fp32 = cos.to(torch.float32)
    sin_fp32 = sin.to(torch.float32)
    q_fp32 = q.to(torch.float32)
    k_fp32 = k.to(torch.float32)
    q_embed = (q_fp32 * cos_fp32) + (rotate_half(q_fp32) * sin_fp32)
    k_embed = (k_fp32 * cos_fp32) + (rotate_half(k_fp32) * sin_fp32)
    return q_embed.to(q_dtype), k_embed.to(k_dtype)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat K/V heads along head dimension for Grouped-Query Attention."""
    if n_rep == 1:
        return x
    batch, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(batch, n_kv_heads * n_rep, seq_len, head_dim)
    )


class LlamaAttention(nn.Module):
    """Grouped-Query Attention using PyTorch SDPA with optional KV caching."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=cfg.bias)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=cfg.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.shape[2]
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present = (k, v) if use_cache else None

        k_attn = repeat_kv(k, self.n_rep)
        v_attn = repeat_kv(v, self.n_rep)
        kv_len = k_attn.shape[2]

        dropout_p = self.dropout if self.training else 0.0

        if attention_mask is None:
            if past_len == 0:
                attn_out = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=None, dropout_p=dropout_p, is_causal=True
                )
            elif q_len == 1:
                attn_out = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=None, dropout_p=dropout_p, is_causal=False
                )
            else:
                q_pos = torch.arange(past_len, past_len + q_len, device=q.device).unsqueeze(1)
                k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
                causal_mask = k_pos <= q_pos
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_attn,
                    v_attn,
                    attn_mask=causal_mask,
                    dropout_p=dropout_p,
                    is_causal=False,
                )
        else:
            if attention_mask.dim() == 2:
                pad_mask = attention_mask.to(dtype=torch.bool).unsqueeze(1).unsqueeze(2)
                q_pos = torch.arange(past_len, past_len + q_len, device=q.device).unsqueeze(1)
                k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
                combined_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0) & pad_mask
            else:
                combined_mask = attention_mask
            attn_out = F.scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                attn_mask=combined_mask,
                dropout_p=dropout_p,
                is_causal=False,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_heads * self.head_dim)
        return self.o_proj(attn_out), present


class LlamaMLP(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(self.dropout(out))


class LlamaDecoderLayer(nn.Module):
    """Pre-norm decoder block matching Hugging Face Llama naming."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.self_attn = LlamaAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = LlamaMLP(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, present = self.self_attn(
            hidden_states,
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states, present


class LlamaModel(nn.Module):
    """Decoder stack (`model.*` namespace matching Hugging Face LlamaModel)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([LlamaDecoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.gradient_checkpointing = cfg.use_gradient_checkpointing

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        _, seq_len = input_ids.shape
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError(
                f"Expected {len(self.layers)} past_key_values entries, got {len(past_key_values)}"
            )

        past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(
            seq_len=seq_len,
            past_len=past_len,
            device=hidden_states.device,
            position_ids=position_ids,
        )

        use_ckpt = (
            self.gradient_checkpointing
            and self.training
            and not use_cache
            and past_key_values is None
            and torch.is_grad_enabled()
        )

        next_cache: Optional[KVCache] = [] if use_cache else None

        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            if use_ckpt:
                def _layer_forward(
                    hs: torch.Tensor,
                    c: torch.Tensor,
                    s: torch.Tensor,
                    mask: Optional[torch.Tensor],
                    _layer: LlamaDecoderLayer = layer,
                ) -> torch.Tensor:
                    out, _ = _layer(
                        hs, cos=c, sin=s, attention_mask=mask, past_key_value=None, use_cache=False
                    )
                    return out

                hidden_states = checkpoint(
                    _layer_forward,
                    hidden_states,
                    cos,
                    sin,
                    attention_mask,
                    use_reentrant=False,
                )
            else:
                hidden_states, present = layer(
                    hidden_states,
                    cos=cos,
                    sin=sin,
                    attention_mask=attention_mask,
                    past_key_value=layer_past,
                    use_cache=use_cache,
                )
                if next_cache is not None and present is not None:
                    next_cache.append(present)

        hidden_states = self.norm(hidden_states)
        return hidden_states, next_cache


def chunked_cross_entropy(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute shifted causal LM cross-entropy in token chunks without materializing [B, T, V]."""
    shift_hidden = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.size(-1))
    shift_labels = labels[:, 1:].contiguous().view(-1)

    n_tokens = shift_labels.numel()
    if n_tokens == 0:
        return hidden_states.sum() * 0.0

    total_valid = (shift_labels != ignore_index).sum()
    if total_valid.item() == 0:
        return shift_hidden.sum() * 0.0

    if chunk_size <= 0 or chunk_size >= n_tokens:
        logits = lm_head(shift_hidden).to(torch.float32)
        return F.cross_entropy(logits, shift_labels, ignore_index=ignore_index, reduction="mean")

    def _chunk_loss_sum(h_chunk: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
        logits_chunk = lm_head(h_chunk).to(torch.float32)
        return F.cross_entropy(
            logits_chunk, y_chunk, ignore_index=ignore_index, reduction="sum"
        )

    total_loss = torch.zeros((), device=shift_hidden.device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and shift_hidden.requires_grad

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        h_chunk = shift_hidden[start:end]
        y_chunk = shift_labels[start:end]
        if use_ckpt:
            chunk_sum = checkpoint(_chunk_loss_sum, h_chunk, y_chunk, use_reentrant=False)
        else:
            chunk_sum = _chunk_loss_sum(h_chunk, y_chunk)
        total_loss = total_loss + chunk_sum

    return total_loss / total_valid.to(torch.float32)


class LlamaForCausalLM(nn.Module):
    """Causal language model matching Hugging Face LlamaForCausalLM layout."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = LlamaModel(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        self._apply_residual_scaling()
        if cfg.tie_word_embeddings:
            self.tie_weights()

    def tie_weights(self) -> None:
        """Tie output projection weight directly to token embedding weight."""
        self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            if module.weight.device.type != "meta":
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                if module.bias.device.type != "meta":
                    nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            if module.weight.device.type != "meta":
                nn.init.ones_(module.weight)

    def _apply_residual_scaling(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for layer in self.model.layers:
            if layer.self_attn.o_proj.weight.device.type != "meta":
                nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=residual_std)
            if layer.mlp.down_proj.weight.device.type != "meta":
                nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        use_cache: bool = False,
        labels: Optional[torch.Tensor] = None,
        chunked_ce_size: Optional[int] = None,
        ignore_index: int = -100,
    ) -> CausalLMOutput:
        hidden_states, next_cache = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        effective_chunk_size = (
            self.cfg.chunked_ce_size if chunked_ce_size is None else chunked_ce_size
        )

        loss: Optional[torch.Tensor] = None
        logits: Optional[torch.Tensor] = None

        if labels is not None and effective_chunk_size > 0:
            loss = chunked_cross_entropy(
                hidden_states=hidden_states,
                labels=labels,
                lm_head=self.lm_head,
                chunk_size=effective_chunk_size,
                ignore_index=ignore_index,
            )
        else:
            logits = self.lm_head(hidden_states)
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous().view(-1, self.cfg.vocab_size)
                shift_labels = labels[:, 1:].contiguous().view(-1)
                loss = F.cross_entropy(
                    shift_logits.to(torch.float32),
                    shift_labels,
                    ignore_index=ignore_index,
                )

        return CausalLMOutput(loss=loss, logits=logits, past_key_values=next_cache)


def count_params(model: nn.Module, deduplicate_tied: bool = True) -> int:
    """Count total parameters, deduplicating tied weights by default."""
    if not deduplicate_tied:
        return sum(p.numel() for p in model.parameters())

    seen_ids: set[int] = set()
    seen_ptrs: set[tuple[str, int]] = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen_ids:
            continue
        if p.device.type != "meta":
            ptr = p.data_ptr()
            if ptr != 0:
                key = (str(p.device), ptr)
                if key in seen_ptrs:
                    seen_ids.add(pid)
                    continue
                seen_ptrs.add(key)
        seen_ids.add(pid)
        total += p.numel()
    return total
