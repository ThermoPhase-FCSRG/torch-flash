"""Build the optional ahead-of-time scalar cubic solver without linking PyTorch."""

import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    name="torch-flash-cubic",
    license="LGPL-2.1-only",
    license_files=["LICENSE", "COPYRIGHT", "PYBIND11-LICENSE"],
    description="Optional double-precision CPU search for torch-flash scalar cubic equilibria",
    install_requires=["numpy>=1.26"],
    version="0.1.0",
    python_requires=">=3.11",
    packages=[],
    ext_modules=[
        Pybind11Extension(
            "_torch_flash_cubic_v1",
            ["cubic.cpp"],
            cxx_std=17,
            extra_compile_args=["/fp:strict"] if sys.platform == "win32" else ["-ffp-contract=off"],
        )
    ],
)
