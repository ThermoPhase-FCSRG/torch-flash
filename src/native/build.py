"""Compile the CPU modules for the main package or a development checkout."""

import sys
from importlib.metadata import distribution
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension
from setuptools import Distribution

kernels = ("cubic", "helmholtz")
if "--helmholtz-only" in sys.argv:
    sys.argv.remove("--helmholtz-only")
    kernels = ("helmholtz",)
eigen = distribution("cmeel-eigen").locate_file("cmeel.prefix/include/eigen3")


def _helmholtz_options():
    # The portable build stays independent of PyTorch. The linked build
    # uses the installed headers and autograd ABI.
    if "--with-torch" not in sys.argv:
        return {"include_dirs": [str(eigen)]}
    sys.argv.remove("--with-torch")
    import torch
    from torch.utils.cpp_extension import include_paths, library_paths

    abi = str(int(torch._C._GLIBCXX_USE_CXX11_ABI))
    # Conda splits torch_python from the LibTorch import libraries. Windows
    # places the latter in Library/lib, while pip keeps them under torch/lib.
    prefix = Path(sys.prefix)
    if sys.platform == "win32":
        prefix /= "Library"
    return dict(
        include_dirs=[str(eigen), *include_paths()],
        library_dirs=[*library_paths(), str(prefix / "lib")],
        libraries=["torch_python", "torch_cpu", "c10"],
        define_macros=[
            ("TORCH_FLASH_AUTOGRAD", f'"{torch.__version__}"'),
            ("TORCH_FLASH_ABI", abi),
            ("_GLIBCXX_USE_CXX11_ABI", abi),
        ],
    )


def main() -> None:
    """Run only the extension compiler, with no separate package metadata."""
    # The LibTorch templates can exceed the COFF section limit on MSVC.
    flags = (
        ["/fp:strict", "/bigobj", "/Zc:__cplusplus"]
        if sys.platform == "win32"
        else ["-ffp-contract=off"]
    )
    extensions = [
        Pybind11Extension(
            f"_torch_flash_{kernel}_v1",
            ["cubic.cpp"] if kernel == "cubic" else ["helmholtz.cpp", "helmholtz_equilibrium.cpp"],
            cxx_std=17,
            depends=sorted(p.name for p in Path(".").glob("*.hpp"))
            if kernel == "helmholtz"
            else ["cubic_grid.hpp", "cubic_saturation.hpp", "equilibrium.hpp", "rachford_rice.hpp"],
            **(dict(include_dirs=[str(eigen)]) if kernel == "cubic" else _helmholtz_options()),
            extra_compile_args=flags.copy(),
        )
        for kernel in kernels
    ]
    distribution = Distribution({"ext_modules": extensions})
    distribution.script_name = sys.argv[0]
    distribution.script_args = sys.argv[1:]
    if distribution.parse_command_line():
        distribution.run_commands()


if __name__ == "__main__":
    main()
