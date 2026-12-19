"""Regression checks for the CPU/CUDA derivative verification process."""

import json
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("fail", [False, True])
def test_cuda_check_scopes_autograd_to_calling_thread(monkeypatch, capsys, fail):
    """Exercise the actual contractions on CPU even when CI has no CUDA device."""
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import verify_helmholtz_hvp_devices as check

    original = check._contractions
    devices = []

    def record(factory, state, device):
        devices.append(device)
        assert torch.autograd.is_multithreading_enabled() == (device == "cpu")
        if fail and device == "cuda":
            raise RuntimeError("device failure")
        return original(factory, state, "cpu")

    monkeypatch.setattr(check, "_contractions", record)
    monkeypatch.setattr(check.tf, "configure", lambda **kwargs: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "CPU replay")
    with torch.autograd.set_multithreading_enabled(True):
        if fail:
            with pytest.raises(RuntimeError, match="device failure"):
                check.main()
            assert devices == ["cpu", "cuda"]
            assert not capsys.readouterr().out
        else:
            check.main()
            assert devices == ["cpu", "cuda"] * 2
            rows = json.loads(capsys.readouterr().out)["rows"]
            assert [row["case"] for row in rows] == [32, 72]
            recorded = root / "notebooks/performance/results/helmholtz_hvp/devices.json"
            references = json.loads(recorded.read_text(encoding="utf-8"))["rows"]
            for row, reference in zip(rows, references, strict=True):
                assert row["model"] == reference["model"]
                assert row["cpu"] == row["cuda"]
                torch.testing.assert_close(row["cpu"], reference["cpu"], rtol=5e-12, atol=1e-13)
        assert torch.autograd.is_multithreading_enabled()
