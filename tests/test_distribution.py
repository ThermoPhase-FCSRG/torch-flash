"""Package metadata, public exports and distribution archive checks."""

from __future__ import annotations

import io
import tarfile
import zipfile
from importlib.metadata import version
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import torch_flash

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_distribution.py"
check = SimpleNamespace(**run_path(str(_SCRIPT)))
_PREFIX = "torch_flash-0.2.0"
_PYTHON_VERSIONS = ("3.11", "3.12", "3.13", "3.14", "3.15")


def test_package_metadata_and_public_surface():
    assert torch_flash.__version__ == version("torch-flash")
    assert "two_phase_flash" in torch_flash.__all__


def _wheel(path, *members, versions=_PYTHON_VERSIONS):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("torch_flash/__init__.py", "")
        archive.writestr(
            f"{_PREFIX}.dist-info/METADATA",
            "".join(f"Classifier: Programming Language :: Python :: {v}\n" for v in versions),
        )
        for name in check.REQUIRED_LEGAL_FILES:
            archive.writestr(f"{_PREFIX}.dist-info/licenses/{name}", "")
        for name in members:
            archive.writestr(str(name), "")
    return path


def test_release_requires_exactly_one_wheel_per_supported_target(tmp_path):
    paths = [tmp_path / f"{_PREFIX}.tar.gz"]
    for platform in (check.LINUX, "macosx_14_0_arm64", "win_amd64"):
        suffix = ".pyd" if platform.startswith("win") else ".so"
        members = [name + suffix for name in check.PORTABLE_MODULES]
        members.extend((check.BRIDGE + suffix, str(check.GUARD)))
        for tag in ("cp311", "cp312", "cp313", "cp314", "cp315"):
            wheel = _wheel(tmp_path / f"{_PREFIX}-{tag}-{tag}-{platform}.whl", *members)
            assert check.audit_distribution(wheel, release=True) == ()
            paths.append(wheel)
    assert check.audit_release(paths, "0.2.0") == ()
    for wheel in paths[1:]:
        assert check.audit_release([path for path in paths if path != wheel], "0.2.0")
    assert check.audit_release([*paths, paths[-1]], "0.2.0")
    assert check.audit_release(paths, "0.2.1")
    assert check.audit_release(
        [*paths[:-1], Path(f"{_PREFIX}-cp315-cp315t-win_amd64.whl")], "0.2.0"
    )


def test_release_requires_python_classifiers_in_wheel_metadata(tmp_path):
    wheel = _wheel(tmp_path / "local.whl", versions=("3.11", "3.12", "3.13"))
    issues = check.audit_distribution(wheel, release=True)
    for python_version in ("3.14", "3.15"):
        assert f"{wheel}: missing Python {python_version} classifier" in issues


def test_wheel_rejects_bundled_dependencies(tmp_path):
    libraries = [
        "torch_flash.libs/libtorch_cpu-3bc7.so",
        "libc10.so.1",
        "torch_python.dll",
        "libtorch.dylib",
    ]
    portable = [name + ".so" for name in check.PORTABLE_MODULES]
    wheel = _wheel(tmp_path / "local.whl", *portable, *libraries)
    violations = check.audit_distribution(wheel)
    # The audit must enumerate all forbidden dependencies even in one archive.
    for library in libraries:
        assert any(library in violation for violation in violations), library


def test_tensor_only_and_bridge_rules(tmp_path):
    wheel = _wheel(tmp_path / f"{_PREFIX}-py3-none-any.whl")
    assert not check.audit_distribution(wheel)
    assert check.audit_distribution(wheel, release=True)
    for platform, suffix in (
        (check.LINUX, ".so"),
        ("macosx_14_0_arm64", ".so"),
        ("win_amd64", ".pyd"),
    ):
        path = tmp_path / f"{_PREFIX}-cp311-cp311-{platform}.whl"
        portable = [name + suffix for name in check.PORTABLE_MODULES]
        # A source build can be portable. Every release needs both bridges.
        assert not check.audit_distribution(_wheel(path, *portable))
        for incomplete in ([], [check.GUARD], [check.BRIDGE + suffix]):
            wheel = _wheel(path, *portable, *incomplete)
            assert check.audit_distribution(wheel, release=True)
        wrong_suffix = ".so" if suffix == ".pyd" else ".pyd"
        wheel = _wheel(path, *portable, check.GUARD, check.BRIDGE + wrong_suffix)
        assert not check.audit_distribution(wheel)
        assert any(
            "unexpected binary" in error for error in check.audit_distribution(wheel, release=True)
        )


def test_source_requires_native_build_inputs_and_rejects_compiled_objects(tmp_path):
    source = tmp_path / f"{_PREFIX}.tar.gz"
    files = [*check.REQUIRED_LEGAL_FILES, "src/torch_flash/__init__.py"]
    files.extend(f"src/native/{name}" for name in check.NATIVE_SOURCES)

    def audit(names):
        with tarfile.open(source, "w:gz") as archive:
            for name in names:
                archive.addfile(tarfile.TarInfo(f"{_PREFIX}/{name}"), io.BytesIO())
        return check.audit_distribution(source)

    assert not audit(files)
    assert audit(files[:-1])
    assert audit([*files, "src/_torch_flash_cubic_v1.so"])
    assert audit([*files, "tests/sample.csv"])
