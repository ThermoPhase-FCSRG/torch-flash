"""Bundle native CPU kernels without requiring a compiler at runtime."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Build the portable extensions and, where available, the matching LibTorch bridge."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Stage binaries outside the checkout and let Hatch select platform tags."""
        mode = os.getenv("TORCH_FLASH_BUILD_NATIVE", "auto")
        if mode not in ("auto", "0", "1"):
            raise ValueError("TORCH_FLASH_BUILD_NATIVE must be auto, 0 or 1")
        require_bridge = os.getenv("TORCH_FLASH_REQUIRE_BRIDGE") == "1"
        if mode == "0" and require_bridge:
            raise ValueError("The LibTorch bridge requires a native build")
        if mode == "0":
            return
        self._stage = TemporaryDirectory()
        stage = Path(self._stage.name)
        destination = "force_include_editable" if version == "editable" else "force_include"
        files = build_data.setdefault(destination, {})

        def compile_modules(directory: Path, *flags: str) -> list[Path]:
            subprocess.run(
                [
                    sys.executable,
                    "build.py",
                    "build_ext",
                    "--force",
                    "--build-lib",
                    str(directory),
                    "--build-temp",
                    str(directory / "obj"),
                    *flags,
                ],
                cwd=Path(self.root) / "src/native",
                check=True,
            )
            return [p for p in directory.iterdir() if p.suffix in (".so", ".pyd")]

        try:
            portable = compile_modules(stage / "portable")
        except subprocess.CalledProcessError:
            if mode == "1" or require_bridge:
                raise
            self.app.display_warning("Native compilation failed. Building the tensor-only wheel.")
            return
        if len(portable) != 2:
            raise RuntimeError("Missing CPU extension after native build")
        build_data.update(infer_tag=True, pure_python=False)
        # Site-packages precedes a checkout added by an editable .pth.
        # Keep the wheel modules distinct from in-tree development builds.
        files.update({str(p): f"_torch_flash_portable_v1/{p.name}" for p in portable})

        # Isolated source installs need no PyTorch build dependency.
        # Release builds can also include a bridge for their installed ABI.
        if importlib.util.find_spec("torch") is None:
            if require_bridge:
                raise RuntimeError("Requested LibTorch build needs torch in the build environment")
            return
        try:
            (bridge,) = compile_modules(stage / "linked", "--with-torch", "--helmholtz-only")
        except subprocess.CalledProcessError:
            if require_bridge:
                raise
            self.app.display_warning("Using the ABI-independent gradient bridge.")
            return
        import torch

        package = "_torch_flash_libtorch_v1"
        # Check before loading the shared object. The portable module also
        # remains available after a PyTorch upgrade or a change of ABI.
        guard = stage / "__init__.py"
        abi = bool(torch._C._GLIBCXX_USE_CXX11_ABI)
        guard.write_text(
            f"import torch\nif (str(torch.__version__), bool(torch._C._GLIBCXX_USE_CXX11_ABI)) "
            f"!= ({str(torch.__version__)!r}, {abi!r}):\n"
            '    raise ImportError("Using the portable Helmholtz extension")\n',
            encoding="utf-8",
        )
        files[str(guard)] = f"{package}/__init__.py"
        files[str(bridge)] = f"{package}/{bridge.name}"

    def finalize(self, version: str, build_data: dict[str, Any], artifact_path: str) -> None:
        """Discard the temporary object files once Hatch has closed the wheel."""
        if hasattr(self, "_stage"):
            self._stage.cleanup()
