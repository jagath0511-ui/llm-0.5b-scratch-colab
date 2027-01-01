"""Stage 0: Environment, VRAM math, precision policy, and Colab T4 readiness checks."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

DEFAULT_NUM_PARAMS = 490_272_000
T4_USABLE_VRAM_GIB = 15.0
T4_PEAK_BUDGET_GIB = 13.5
DEFAULT_DRIVE_TEST_BYTES = 10 * 1024 * 1024  # 10 MiB

TRACKED_PACKAGES = (
    "torch",
    "bitsandbytes",
    "tokenizers",
    "datasets",
    "datasketch",
    "safetensors",
    "huggingface_hub",
    "pyyaml",
    "tqdm",
    "sympy",
    "pytest",
    "numpy",
)


def set_global_seed(seed: int = 42) -> dict[str, Any]:
    """Set reproducibility seeds across Python random, NumPy, PyTorch, and CUDA.

    Gracefully skips optional libraries (`numpy`, `torch`) if not installed in
    the current environment.
    """
    if not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")

    random.seed(seed)
    status: dict[str, Any] = {
        "seed": seed,
        "random": True,
        "numpy": False,
        "torch": False,
        "cuda": False,
    }

    try:
        import numpy as np  # type: ignore[import-not-found]

        np.random.seed(seed)
        status["numpy"] = True
    except ImportError:
        pass

    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        status["torch"] = True
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            status["cuda"] = True
    except ImportError:
        pass

    return status


def compute_static_vram_gib(
    num_params: int = DEFAULT_NUM_PARAMS,
    bits_per_param: int = 80,
    safety_factor: float = 1.25,
    peak_budget_gib: float = T4_PEAK_BUDGET_GIB,
) -> float:
    """Compute conservative static training VRAM in GiB.

    Implements the exact formula:
        (P * bits) / 8 * safety_factor / 1024**3

    Default `bits_per_param=80` corresponds to:
        - fp32 master weights: 32 bits (4 bytes/param)
        - fp32 gradients:      32 bits (4 bytes/param)
        - AdamW8bit (m + v):   16 bits (2 bytes/param)

    For `num_params=490_272_000`, this yields ~5.708 GiB (raw ~4.566 GiB),
    leaving substantial headroom under the T4 13.5 GiB peak training budget.
    """
    if num_params <= 0:
        raise ValueError(f"num_params must be positive, got {num_params}")
    if bits_per_param <= 0:
        raise ValueError(f"bits_per_param must be positive, got {bits_per_param}")
    if safety_factor <= 0:
        raise ValueError(f"safety_factor must be positive, got {safety_factor}")

    raw_bytes = (num_params * bits_per_param) / 8.0
    static_gib = (raw_bytes * safety_factor) / (1024.0 ** 3)

    if static_gib > peak_budget_gib:
        warnings.warn(
            f"Static VRAM estimate ({static_gib:.3f} GiB) exceeds T4 peak budget "
            f"({peak_budget_gib:.3f} GiB).",
            UserWarning,
            stacklevel=2,
        )

    return static_gib


def build_vram_budget(
    num_params: int = DEFAULT_NUM_PARAMS,
    peak_budget_gib: float = T4_PEAK_BUDGET_GIB,
    usable_vram_gib: float = T4_USABLE_VRAM_GIB,
) -> dict[str, Any]:
    """Build a detailed VRAM breakdown comparing T4 training configurations."""
    fp32_master_gib = compute_static_vram_gib(
        num_params, bits_per_param=32, peak_budget_gib=peak_budget_gib
    )
    fp32_grads_gib = compute_static_vram_gib(
        num_params, bits_per_param=32, peak_budget_gib=peak_budget_gib
    )
    adamw8bit_gib = compute_static_vram_gib(
        num_params, bits_per_param=16, peak_budget_gib=peak_budget_gib
    )
    fp16_weights_gib = compute_static_vram_gib(
        num_params, bits_per_param=16, peak_budget_gib=peak_budget_gib
    )

    static_fp32_adamw8bit_gib = compute_static_vram_gib(
        num_params, bits_per_param=80, peak_budget_gib=peak_budget_gib
    )
    static_fp32_adamw32_gib = compute_static_vram_gib(
        num_params, bits_per_param=128, peak_budget_gib=peak_budget_gib
    )
    static_fp16_adamw8bit_gib = compute_static_vram_gib(
        num_params, bits_per_param=48, peak_budget_gib=peak_budget_gib
    )

    return {
        "num_params": num_params,
        "formula": "(P * bits) / 8 * 1.25 / (1024**3)",
        "safety_factor": 1.25,
        "t4_usable_vram_gib": usable_vram_gib,
        "t4_peak_budget_gib": peak_budget_gib,
        "components_gib_x1_25": {
            "fp16_weights": round(fp16_weights_gib, 3),
            "fp32_master_weights": round(fp32_master_gib, 3),
            "fp32_gradients": round(fp32_grads_gib, 3),
            "adamw8bit_states": round(adamw8bit_gib, 3),
        },
        "static_fp32_adamw8bit_gib": round(static_fp32_adamw8bit_gib, 3),
        "static_fp32_adamw8bit_raw_gib": round(static_fp32_adamw8bit_gib / 1.25, 3),
        "static_fp32_adamw32_gib": round(static_fp32_adamw32_gib, 3),
        "static_fp16_adamw8bit_gib": round(static_fp16_adamw8bit_gib, 3),
        "headroom_below_peak_budget_gib": round(
            peak_budget_gib - static_fp32_adamw8bit_gib, 3
        ),
        "fits_t4_peak_budget": static_fp32_adamw8bit_gib <= peak_budget_gib,
    }


def _get_package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _probe_tool(name: str, version_args: tuple[str, ...] = ("--version",)) -> dict[str, Any]:
    path = shutil.which(name)
    if not path:
        return {"available": False, "path": None, "version": None}

    version_line: str | None = None
    error: str | None = None
    try:
        proc = subprocess.run(
            [path, *version_args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        output = (proc.stdout or proc.stderr or "").strip()
        if output:
            version_line = output.splitlines()[0].strip()
        if proc.returncode != 0 and version_line is None:
            error = f"exit code {proc.returncode}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    info: dict[str, Any] = {
        "available": True,
        "path": path,
        "version": version_line,
    }
    if error:
        info["error"] = error
    return info


def _probe_nvidia_smi() -> dict[str, Any]:
    path = shutil.which("nvidia-smi")
    if not path:
        return {"available": False, "path": None, "output": None}

    try:
        proc = subprocess.run(
            [
                path,
                "--query-gpu=name,memory.total,compute_cap,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return {
            "available": True,
            "path": path,
            "returncode": proc.returncode,
            "output": (proc.stdout or proc.stderr or "").strip(),
        }
    except Exception as exc:
        return {
            "available": True,
            "path": path,
            "returncode": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _probe_torch_and_cuda() -> dict[str, Any]:
    result: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "total_vram_gib": None,
        "compute_capability": None,
        "is_turing_sm75": False,
        "cuda_is_bf16_supported": None,
        "use_bf16": False,
        "precision_policy": "fp16_autocast_with_gradscaler",
        "sdpa_available": False,
        "sdpa_info": None,
        "nvidia_smi": _probe_nvidia_smi(),
    }

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return result

    result["torch_installed"] = True
    result["torch_version"] = torch.__version__
    result["cuda_version"] = torch.version.cuda
    result["cuda_available"] = bool(torch.cuda.is_available())
    result["sdpa_available"] = hasattr(torch.nn.functional, "scaled_dot_product_attention")

    if result["sdpa_available"]:
        sdpa_info: dict[str, Any] = {}
        for attr in (
            "flash_sdp_enabled",
            "mem_efficient_sdp_enabled",
            "math_sdp_enabled",
        ):
            if hasattr(torch.backends.cuda, attr):
                try:
                    sdpa_info[attr] = bool(getattr(torch.backends.cuda, attr)())
                except Exception:
                    sdpa_info[attr] = None
        result["sdpa_info"] = sdpa_info

    if result["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        cc = [int(props.major), int(props.minor)]
        is_sm75 = tuple(cc) == (7, 5)
        result["gpu_name"] = props.name
        result["total_vram_gib"] = round(props.total_memory / (1024.0 ** 3), 3)
        result["compute_capability"] = cc
        result["is_turing_sm75"] = is_sm75
        if hasattr(torch.cuda, "is_bf16_supported"):
            try:
                result["cuda_is_bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            except Exception:
                result["cuda_is_bf16_supported"] = None

        # Hard rule for Turing sm_75: NEVER enable bf16 on T4; enforce fp16.
        use_bf16 = False
        if is_sm75:
            assert use_bf16 is False, "use_bf16 must be False on Turing sm_75 GPUs."
        result["use_bf16"] = use_bf16

    return result


def _probe_bitsandbytes(cuda_available: bool) -> dict[str, Any]:
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "adamw8bit_cuda_step_ok": None,
        "status": "skipped_not_installed",
    }

    try:
        import bitsandbytes as bnb  # type: ignore[import-not-found]
    except ImportError:
        return info

    info["installed"] = True
    info["version"] = getattr(bnb, "__version__", None)

    if not cuda_available:
        info["status"] = "skipped_no_cuda"
        return info

    try:
        import torch  # type: ignore[import-not-found]

        param = torch.nn.Parameter(torch.randn(16, 16, device="cuda", dtype=torch.float32))
        opt = bnb.optim.AdamW8bit([param], lr=1e-3)
        loss = (param ** 2).sum()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        info["adamw8bit_cuda_step_ok"] = True
        info["status"] = "passed"
    except Exception as exc:
        info["adamw8bit_cuda_step_ok"] = False
        info["status"] = f"failed: {type(exc).__name__}: {exc}"

    return info


def _get_disk_usage(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    usage = shutil.disk_usage(target)
    gib = 1024.0 ** 3
    return {
        "path": str(target),
        "total_gib": round(usage.total / gib, 2),
        "used_gib": round(usage.used / gib, 2),
        "free_gib": round(usage.free / gib, 2),
    }


def _test_drive_rw_sha256(
    drive_dir: str,
    test_bytes: int = DEFAULT_DRIVE_TEST_BYTES,
) -> dict[str, Any]:
    target_dir = Path(drive_dir)
    if not target_dir.exists() or not target_dir.is_dir():
        return {
            "tested": False,
            "ok": False,
            "drive_dir": str(target_dir),
            "status": "directory_not_found",
        }

    payload = os.urandom(test_bytes)
    write_sha256 = hashlib.sha256(payload).hexdigest()
    tmp_path: Path | None = None

    try:
        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile(
            prefix=".env_check_",
            suffix=".bin",
            dir=target_dir,
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        write_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        read_back = tmp_path.read_bytes()
        read_s = time.perf_counter() - t1

        read_sha256 = hashlib.sha256(read_back).hexdigest()
        ok = (len(read_back) == test_bytes) and (read_sha256 == write_sha256)
        mb = test_bytes / (1024.0 ** 2)

        return {
            "tested": True,
            "ok": ok,
            "drive_dir": str(target_dir),
            "bytes_tested": test_bytes,
            "sha256_write": write_sha256,
            "sha256_read": read_sha256,
            "write_s": round(write_s, 4),
            "read_s": round(read_s, 4),
            "write_mb_per_s": round(mb / max(write_s, 1e-6), 2),
            "read_mb_per_s": round(mb / max(read_s, 1e-6), 2),
            "status": "passed" if ok else "checksum_mismatch",
        }
    except Exception as exc:
        return {
            "tested": True,
            "ok": False,
            "drive_dir": str(target_dir),
            "status": f"failed: {type(exc).__name__}: {exc}",
        }
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def collect_env_report(drive_dir: str | None = None) -> dict[str, Any]:
    """Collect a factual Stage 0 environment readiness report without fabricating outputs."""
    torch_info = _probe_torch_and_cuda()
    bnb_info = _probe_bitsandbytes(cuda_available=torch_info["cuda_available"])

    compilers = {
        "python3": _probe_tool("python3"),
        "python": _probe_tool("python"),
        "gcc": _probe_tool("gcc"),
        "g++": _probe_tool("g++"),
        "node": _probe_tool("node"),
    }

    disk_info: dict[str, Any] = {
        "cwd": _get_disk_usage(Path.cwd()),
    }
    content_path = Path("/content")
    if content_path.exists() and content_path.is_dir():
        disk_info["colab_content"] = _get_disk_usage(content_path)

    if drive_dir is not None:
        drive_test = _test_drive_rw_sha256(drive_dir)
    else:
        drive_test = {
            "tested": False,
            "ok": None,
            "drive_dir": None,
            "status": "skipped_no_drive_dir",
        }

    return {
        "schema_version": "1.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "python": {
            "version": platform.python_version(),
            "full_version": sys.version,
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "compute": torch_info,
        "bitsandbytes": bnb_info,
        "vram_budget": build_vram_budget(DEFAULT_NUM_PARAMS),
        "compilers": compilers,
        "disk": disk_info,
        "drive_test": drive_test,
        "packages": _get_package_versions(),
        "colab_t4_probe": {
            "available": False,
            "executed": False,
            "status": "colab-mcp not available in this session; local env_check executed only",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Stage 0 environment & T4 readiness checks."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/env_report.json"),
        help="Path to write JSON environment report.",
    )
    parser.add_argument(
        "--drive-dir",
        type=str,
        default=None,
        help="Optional Google Drive directory for 10 MiB write/read/SHA-256 test.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global seed to set before running checks.",
    )
    args = parser.parse_args(argv)

    set_global_seed(args.seed)
    report = collect_env_report(drive_dir=args.drive_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote environment report to {args.out}")
    print(f"Python: {report['python']['version']} ({report['python']['executable']})")
    print(
        f"CUDA available: {report['compute']['cuda_available']} | "
        f"GPU: {report['compute']['gpu_name']} | "
        f"use_bf16: {report['compute']['use_bf16']}"
    )
    print(
        f"Static VRAM (fp32 + AdamW8bit, x1.25): "
        f"{report['vram_budget']['static_fp32_adamw8bit_gib']:.3f} GiB / "
        f"{report['vram_budget']['t4_peak_budget_gib']:.1f} GiB T4 peak budget"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
