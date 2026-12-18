"""Exercise the installed wheel outside the checkout in each cibuildwheel test."""

import argparse
from importlib.machinery import ExtensionFileLoader
from importlib.metadata import version

import torch
from _torch_flash_portable_v1 import _torch_flash_cubic_v1 as cubic
from _torch_flash_portable_v1 import _torch_flash_helmholtz_v1 as portable

import torch_flash as tf
from torch_flash.eos import _helmholtz_cpu
from torch_flash.flash._multicomponent_cubic import numerical_solver


def main() -> None:
    """Require native imports and the expected dispatch, including reverse AD."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-bridge", action="store_true")
    args = parser.parse_args()
    assert tf.__version__ == version("torch-flash")
    assert isinstance(cubic.__loader__, ExtensionFileLoader)
    assert isinstance(portable.__loader__, ExtensionFileLoader)
    assert numerical_solver() is cubic.solve
    assert hasattr(portable.Kernel, "density_hvp") and not hasattr(portable.Kernel, "tracked")
    if args.require_bridge:
        from _torch_flash_libtorch_v1 import _torch_flash_helmholtz_v1 as bridge

        assert isinstance(bridge.__loader__, ExtensionFileLoader)
        assert hasattr(bridge.Kernel, "tracked") and hasattr(bridge.Kernel, "density_hvp")
        assert _helmholtz_cpu.Kernel is bridge.Kernel
    else:
        assert _helmholtz_cpu.Kernel is portable.Kernel

    tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
    names = ("methane", "ethane", "n_butane")
    model = tf.peng_robinson_1978(tf.component_set(names))
    feed = torch.tensor([0.45, 0.20, 0.35], dtype=torch.float64)
    state = tf.ChemicalState(feed.new_tensor(270.0), feed.new_tensor(3.0e6), feed)
    split = tf.two_phase_flash(model, state)
    assert split.diagnostics["solver"] == "multicomponent-pr78"
    assert split.nphases == 2 and split.converged and split.residual_norm <= 1e-8

    eos = tf.gerg2008(names)
    t = feed.new_tensor(320.0, requires_grad=True)
    density = feed.new_tensor(1000.0)
    alpha = eos.alpha_residual(t, density, feed)
    (slope,) = torch.autograd.grad(alpha, t, create_graph=True)
    (curvature,) = torch.autograd.grad(slope, t)
    expected = eos.alpha_residual_hessian(t.detach(), density, feed)[0, 0]
    torch.testing.assert_close(curvature, expected, rtol=5e-12, atol=1e-18)
    print(f"Verified torch-flash {tf.__version__} on torch {torch.__version__}")


if __name__ == "__main__":
    main()
