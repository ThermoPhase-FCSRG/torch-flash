"""Verify the installed extensions in editable builds and release wheels."""

import argparse
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.machinery import ExtensionFileLoader
from importlib.metadata import version
from statistics import median
from timeit import repeat
from unittest.mock import patch

import torch
from _torch_flash_portable_v1 import _torch_flash_cubic_v1 as cubic
from _torch_flash_portable_v1 import _torch_flash_helmholtz_v1 as portable

import torch_flash as tf
from torch_flash.eos import _helmholtz_cpu
from torch_flash.flash._multicomponent_cubic import numerical_solver
from torch_flash.material_balance import rachford_rice_numpy


@contextmanager
def _require_dispatch(name: str) -> Iterator[None]:
    """Require the public API to use the installed kernel on a regular state."""
    kernel = getattr(cubic, name)

    def checked(*args, **kwargs):
        result = kernel(*args, **kwargs)
        assert result is not None, f"{name} declined a regular CPU state"
        return result

    with patch.object(cubic, name, side_effect=checked) as dispatch:
        yield
        dispatch.assert_called_once()


def _check_material_balance() -> None:
    """Check that a neutral third component preserves the binary vapor fraction."""
    feed = torch.tensor([0.4, 0.6, 0.25], dtype=torch.float64)
    ratios = feed.new_tensor([2.0, 0.5, 1.0])
    for size, name in ((2, "rachford_rice_binary"), (3, "rachford_rice")):
        with _require_dispatch(name):
            split = tf.rachford_rice(feed[:size], ratios[:size])
        assert split.converged and abs(split.vapor_fraction - 0.2) < 1e-14
    with _require_dispatch("rachford_rice_numpy"):
        _, _, _, vapor, liquid = rachford_rice_numpy(feed.numpy(), ratios.numpy())
    assert abs(vapor - 0.2) < 1e-15 and abs(liquid - 0.8) < 1e-15


def _check_helmholtz(label, eos, feed, linked):
    """Check the active autograd nodes and compare with the portable kernel."""
    t = feed.new_tensor(320.0, requires_grad=True)
    density = feed.new_tensor(1000.0)

    def derivatives():
        alpha = eos.alpha_residual(t, density, feed)
        (slope,) = torch.autograd.grad(alpha, t, create_graph=True)
        (curvature,) = torch.autograd.grad(slope, t)
        return alpha, slope, curvature

    result = derivatives()
    expected = eos.alpha_residual_hessian(t.detach(), density, feed)[0, 0]
    torch.testing.assert_close(result[2], expected, rtol=5e-12, atol=1e-18)
    if linked:
        assert "ScalarPullback" in result[0].grad_fn.name()
        assert "HessianPullback" in result[1].grad_fn.name()
        # Diagnostic only. Time a fresh graph per call, without a timing gate.
        native_time = median(repeat(derivatives, number=100, repeat=7))
        with patch.object(_helmholtz_cpu, "Kernel", portable.Kernel):
            reference = derivatives()
            torch.testing.assert_close(result, reference, rtol=5e-12, atol=1e-18)
            portable_time = median(repeat(derivatives, number=100, repeat=7))
        print(
            f"{label} residual alpha and first two temperature derivatives, "
            f"median of 7 x 100 calls, us/call: "
            f"linked={native_time * 1e4:.2f}, portable={portable_time * 1e4:.2f}"
        )


def _check_multifluid_equilibrium() -> None:
    """Exercise the installed Eigen search and its implicit derivative."""
    assert hasattr(_helmholtz_cpu.Kernel, "equilibrium")
    assert hasattr(_helmholtz_cpu.Kernel, "equilibrium_jacobian")
    assert hasattr(_helmholtz_cpu.Kernel, "outer_volumes")
    temperature = torch.tensor(295.0, dtype=torch.float64, requires_grad=True)
    state = tf.ChemicalState(
        temperature, temperature.new_tensor(7.0e6), temperature.new_tensor([0.95, 0.01, 0.04])
    )
    for factory in (tf.gerg2008, tf.eoscg2021):
        model = factory(("carbon_dioxide", "nitrogen", "methane"))
        minimum = tf.tangent_plane_stability(model, state)
        assert minimum.converged and minimum.minimum_tpd < -0.008
        result = tf.two_phase_flash(model, state)
        assert result.diagnostics["solver"] == "multicomponent-multifluid"
        assert result.nphases == 2 and result.converged and result.residual_norm <= 1e-12
        (slope,) = torch.autograd.grad(result.phase_fractions[1], temperature)
        assert 0.16 < slope < 0.18

        binary = factory(("nitrogen", "carbon_dioxide"))
        feed = temperature.new_tensor([0.07, 0.93])
        t, p = temperature.new_tensor(285.0), temperature.new_tensor(6e6)
        split = tf.two_phase_flash(binary, tf.ChemicalState(t, p, feed))
        assert split.converged and split.stable and split.nphases == 2
        assert split.diagnostics["solver"] == "binary-multifluid"
        assert split.diagnostics["density_root_policy"] == "outer-branches"
        for phase in split.phases:
            volume = binary.molar_volume(t, p, phase.composition)
            torch.testing.assert_close(volume, phase.molar_volume, rtol=2e-12, atol=0)

        # A homogeneous Gibbs scan also admits an interior root here.
        cold = tf.ChemicalState(
            temperature.new_tensor(260.0, requires_grad=True),
            temperature.new_tensor(4.0e6),
            temperature.new_tensor([0.94, 0.05, 0.01]),
        )
        model = factory(("carbon_dioxide", "hydrogen", "nitrogen"))
        minimum = tf.tangent_plane_stability(model, cold)
        assert minimum.converged and -0.81 < minimum.minimum_tpd < -0.70
        split = tf.two_phase_flash(model, cold)
        assert split.diagnostics["density_root_policy"] == "outer-branches"
        assert split.converged and split.stable and split.nphases == 2
        assert split.residual_norm <= 1e-12
        for output in (minimum.minimum_tpd, split.phase_fractions[1]):
            (slope,) = torch.autograd.grad(output, cold.temperature, create_graph=True)
            (curvature,) = torch.autograd.grad(slope, cold.temperature)
            assert torch.isfinite(curvature) and curvature != 0


def main() -> None:
    """Require native imports and the expected dispatch, including reverse AD."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-bridge", action="store_true")
    args = parser.parse_args()
    assert tf.__version__ == version("torch-flash")
    assert isinstance(cubic.__loader__, ExtensionFileLoader)
    assert isinstance(portable.__loader__, ExtensionFileLoader)
    assert numerical_solver() is cubic.solve
    assert callable(cubic.saturation) and callable(cubic.refine_grid)
    assert hasattr(portable.Kernel, "density_hvp") and not hasattr(portable.Kernel, "tracked")
    if args.require_bridge:
        from _torch_flash_libtorch_v1 import _torch_flash_helmholtz_v1 as bridge

        assert isinstance(bridge.__loader__, ExtensionFileLoader)
        assert hasattr(bridge.Kernel, "tracked") and hasattr(bridge.Kernel, "density_hvp")
        assert _helmholtz_cpu.Kernel is bridge.Kernel
    else:
        assert _helmholtz_cpu.Kernel is portable.Kernel

    tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
    _check_material_balance()
    _check_multifluid_equilibrium()
    names = ("methane", "ethane", "n_butane")
    model = tf.peng_robinson_1978(tf.component_set(names))
    feed = torch.tensor([0.45, 0.20, 0.35], dtype=torch.float64)
    state = tf.ChemicalState(feed.new_tensor(270.0), feed.new_tensor(3.0e6), feed)
    split = tf.two_phase_flash(model, state)
    assert split.diagnostics["solver"] == "multicomponent-pr78"
    assert split.nphases == 2 and split.converged and split.residual_norm <= 1e-8

    temperatures = feed.new_tensor([260.0, 265.0, 270.0])
    with _require_dispatch("saturation"):
        bubble = tf.saturation_point(model, temperatures[0], feed, "bubble")
    assert bubble.converged and bubble.residual_norm <= 1e-8
    track = tf.phase_envelope(model, temperatures, feed)
    torch.testing.assert_close(track["bubble"][0].pressure, bubble.pressure, rtol=1e-11, atol=0)
    for points in track.values():
        assert len(points) == 3
        assert all(p.converged and p.residual_norm <= 1e-8 for p in points)
        assert all((p.incipient_composition - feed).abs().max() > 0.1 for p in points)

    _check_helmholtz("GERG-2008", tf.gerg2008(names), feed, args.require_bridge)
    _check_helmholtz(
        "EOS-CG-2021",
        tf.eoscg2021(("carbon_dioxide", "hydrogen", "water")),
        feed.new_tensor([0.8, 0.15, 0.05]),
        args.require_bridge,
    )
    if args.require_bridge:
        # Exercise the installed guard before any of our modules have loaded.
        # A different PyTorch build must leave the portable kernel usable.
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "import torch; torch.__version__ = '0.0.0+other'; "
                "from torch_flash.eos import _helmholtz_cpu; "
                "from _torch_flash_portable_v1 import _torch_flash_helmholtz_v1 as p; "
                "assert _helmholtz_cpu.Kernel is p.Kernel",
            ],
            check=True,
        )
    print(f"Verified torch-flash {tf.__version__} on torch {torch.__version__}")


if __name__ == "__main__":
    main()
