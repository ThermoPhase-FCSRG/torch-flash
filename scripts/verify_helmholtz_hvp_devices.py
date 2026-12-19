"""Cross-check contractions of second through fourth derivatives on CPU and CUDA."""

import json
from pathlib import Path

import torch

import torch_flash as tf


def _contractions(factory, state, device):
    model = factory(tuple(state["components"]), dtype=torch.float64, device=device)
    t, rho, x = [
        torch.tensor(state[key], dtype=torch.float64, device=device, requires_grad=True)
        for key in ("T_K", "rho_mol_m3", "composition")
    ]
    direction = torch.linspace(
        -0.15, 0.21, x.numel(), device=device, dtype=t.dtype, requires_grad=True
    )
    concentrations = rho * x
    product = model.residual_helmholtz_density_hvp(t, concentrations, direction)
    matrix = model.residual_helmholtz_density_hessian(t, concentrations)
    torch.testing.assert_close(product, matrix @ direction, rtol=5e-12, atol=1e-14)

    # F = ||H d||². Use the same fixed tangent in both derivatives of F.
    tangent = (
        0.13 * t.detach(),
        0.11 * rho.detach(),
        x.detach().roll(1),
        direction.detach().roll(1),
    )
    value = product.square().sum()
    values = [value.detach()]
    for order in (1, 2):
        parts = torch.autograd.grad(value, (t, rho, x, direction), create_graph=order == 1)
        value = sum((a * b).sum() for a, b in zip(parts, tangent, strict=True))
        values.append(value.detach())
    return torch.stack(values).cpu()


def main():
    """Record both sets of values, including the small reduction-order differences."""
    tf.configure(dtype=torch.float64, num_threads=1, device="cpu")
    data = Path(__file__).resolve().parents[1] / "notebooks/performance/results/helmholtz_hvp"
    states = json.loads((data / "after.json").read_text(encoding="utf-8"))["checks"]
    rows = []
    for factory, case in ((tf.gerg2008, 32), (tf.eoscg2021, 72)):
        state = states[case]
        cpu = _contractions(factory, state, "cpu")
        # A CUDA autograd worker can still be releasing Python-owned tensors
        # as this short process exits. Run the reverse passes on the caller
        # so cleanup finishes before interpreter shutdown. Kernels stay on
        # CUDA and the final CPU copy waits for the computed values.
        with torch.autograd.set_multithreading_enabled(False):
            cuda = _contractions(factory, state, "cuda")
        torch.testing.assert_close(cpu, cuda, rtol=5e-12, atol=1e-13)
        rows.append(dict(case=case, model=state["model"], cpu=cpu.tolist(), cuda=cuda.tolist()))
    report = dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), rows=rows)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
