# 0.5B LLM from Scratch

Clean workspace for designing, pretraining, and evaluating a ~0.5B parameter language model from scratch ($0 budget using free Google Colab GPU compute).

## Structure

- `src/` — Model architecture, tokenizer, dataset pipeline, training loop, and evaluation code (not started yet).
- `configs/` — Training, model, and data configuration files (not started yet).

## Google Colab MCP Connection

Antigravity CLI (`agy`) is configured to connect to Google Colab via MCP in:
`C:\Users\gjaga\.gemini\config\mcp_config.json`

Configured server entry (`colab-mcp`):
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

## Notes

- Free Google Colab T4 GPUs provide 16 GB VRAM: use `fp16` with `GradScaler` (T4 lacks native `bf16` tensor cores), gradient accumulation, and gradient checkpointing when running full AdamW training.
