"""Unit tests for Stage 0 environment & VRAM checks."""

from __future__ import annotations

import hashlib
import random
import tempfile
import warnings
from pathlib import Path

import pytest

from src.env_check import (
    DEFAULT_NUM_PARAMS,
    T4_PEAK_BUDGET_GIB,
    build_vram_budget,
    collect_env_report,
    compute_static_vram_gib,
    set_global_seed,
)


def test_set_global_seed_reproducibility() -> None:
    status_1 = set_global_seed(123)
    rand_seq_1 = [random.random() for _ in range(5)]

    status_2 = set_global_seed(123)
    rand_seq_2 = [random.random() for _ in range(5)]

    assert status_1["seed"] == 123
    assert status_1["random"] is True
    assert status_1 == status_2
    assert rand_seq_1 == rand_seq_2


def test_set_global_seed_numpy_if_installed() -> None:
    np = pytest.importorskip("numpy")
    status = set_global_seed(77)
    arr1 = np.random.rand(4)
    set_global_seed(77)
    arr2 = np.random.rand(4)

    assert status["numpy"] is True
    assert (arr1 == arr2).all()


def test_compute_static_vram_gib_default() -> None:
    vram_gib = compute_static_vram_gib(490_272_000)
    assert abs(vram_gib - 5.708) < 0.05
    # Verify exact math: (P * 80 / 8 * 1.25) / 1024**3
    expected = (490_272_000 * 80 / 8.0 * 1.25) / (1024.0 ** 3)
    assert vram_gib == pytest.approx(expected, rel=1e-9)
    assert vram_gib <= T4_PEAK_BUDGET_GIB


def test_compute_static_vram_gib_warns_over_t4_budget() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        val = compute_static_vram_gib(2_000_000_000)
    assert val > T4_PEAK_BUDGET_GIB
    assert len(caught) == 1


def test_compute_static_vram_gib_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_static_vram_gib(0)
    with pytest.raises(ValueError):
        compute_static_vram_gib(DEFAULT_NUM_PARAMS, bits_per_param=0)
    with pytest.raises(ValueError):
        compute_static_vram_gib(DEFAULT_NUM_PARAMS, safety_factor=-1.0)


def test_build_vram_budget() -> None:
    budget = build_vram_budget(DEFAULT_NUM_PARAMS)
    assert budget["num_params"] == DEFAULT_NUM_PARAMS
    assert budget["static_fp32_adamw8bit_gib"] == pytest.approx(5.708, abs=0.05)
    assert budget["static_fp32_adamw32_gib"] == pytest.approx(9.132, abs=0.05)
    assert budget["fits_t4_peak_budget"] is True
    assert budget["headroom_below_peak_budget_gib"] > 7.0


def test_collect_env_report_structure_and_bf16_policy() -> None:
    report = collect_env_report()
    for key in (
        "schema_version",
        "timestamp_utc",
        "platform",
        "python",
        "compute",
        "bitsandbytes",
        "vram_budget",
        "compilers",
        "disk",
        "drive_test",
        "packages",
        "colab_t4_probe",
    ):
        assert key in report

    assert report["compute"]["use_bf16"] is False
    assert set(report["compilers"].keys()) == {"python3", "python", "gcc", "g++", "node"}
    assert report["disk"]["cwd"]["free_gib"] > 0
    assert report["drive_test"]["tested"] is False
    assert report["vram_budget"]["fits_t4_peak_budget"] is True


def test_collect_env_report_drive_rw_sha256() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        report = collect_env_report(drive_dir=tmpdir)
        dt = report["drive_test"]
        assert dt["tested"] is True
        assert dt["ok"] is True
        assert dt["bytes_tested"] == 10 * 1024 * 1024
        assert dt["sha256_write"] == dt["sha256_read"]
        assert len(dt["sha256_write"]) == len(hashlib.sha256(b"").hexdigest())
        # Temp file must be cleaned up
        assert list(Path(tmpdir).iterdir()) == []
