"""Audit source and wheel contents, including the native release matrix."""

from __future__ import annotations

import argparse
import re
import tarfile
import tomllib
import zipfile
from collections.abc import Iterable
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from typing import Protocol

PRIVATE_DIRECTORY_NAME = "." + "tmp"
FORBIDDEN_DIRECTORIES = frozenset(
    {"notebooks", "tests", "scripts", ".github", "tmp", PRIVATE_DIRECTORY_NAME}
)
FORBIDDEN_SUFFIXES = frozenset(
    {".csv", ".ipynb", ".jpeg", ".jpg", ".pdf", ".png", ".svg", ".xls", ".xlsx"}
)
TEXT_SUFFIXES = frozenset(
    {".cff", ".cfg", ".cpp", ".hpp", ".ini", ".md", ".py", ".toml", ".txt", ".yaml", ".yml"}
)
PRIVATE_PATH_TOKEN = PRIVATE_DIRECTORY_NAME.encode()
REQUIRED_LEGAL_FILES = (
    "COPYRIGHT",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "docs/licensing.md",
    "src/native/EIGEN-LICENSE",
    "src/native/PYBIND11-LICENSE",
)
NATIVE_SOURCES = (
    "build.py",
    "hatch_build.py",
    "cubic.cpp",
    "cubic_grid.hpp",
    "cubic_saturation.hpp",
    "equilibrium.hpp",
    "helmholtz_equilibrium.cpp",
    "helmholtz_phase.hpp",
    "helmholtz.cpp",
    "critical_terms.hpp",
    "helmholtz.hpp",
    "helmholtz_autograd.hpp",
    "helmholtz_hessian.hpp",
    "helmholtz_response.hpp",
    "jet.hpp",
    "rachford_rice.hpp",
)
PORTABLE_MODULES = {
    "_torch_flash_portable_v1/_torch_flash_cubic_v1",
    "_torch_flash_portable_v1/_torch_flash_helmholtz_v1",
}
BRIDGE = "_torch_flash_libtorch_v1/_torch_flash_helmholtz_v1"
GUARD = PurePosixPath("_torch_flash_libtorch_v1/__init__.py")
LINUX = "manylinux_2_28_x86_64"
PYTHON_VERSIONS = ("3.11", "3.12", "3.13", "3.14", "3.15")


class ArchiveReader(Protocol):
    """Minimal common interface for zip and tar readers."""

    def names(self) -> Iterable[str]:
        """Yield member names."""

    def read(self, name: str) -> bytes:
        """Read one regular-file member."""


class ZipReader:
    """Read a wheel through :mod:`zipfile`."""

    def __init__(self, path: Path) -> None:
        self._archive = zipfile.ZipFile(path)

    def names(self) -> Iterable[str]:
        """Yield regular-file names."""
        return (info.filename for info in self._archive.infolist() if not info.is_dir())

    def read(self, name: str) -> bytes:
        """Read one member."""
        return self._archive.read(name)


class TarReader:
    """Read a source distribution through :mod:`tarfile`."""

    def __init__(self, path: Path) -> None:
        self._archive = tarfile.open(path, mode="r:*")

    def names(self) -> Iterable[str]:
        """Yield regular-file names."""
        return (member.name for member in self._archive.getmembers() if member.isfile())

    def read(self, name: str) -> bytes:
        """Read one member."""
        member = self._archive.getmember(name)
        extracted = self._archive.extractfile(member)
        if extracted is None:
            raise RuntimeError(f"could not read archive member {name!r}")
        return extracted.read()


def _relative_member(name: str, *, source_distribution: bool) -> PurePosixPath:
    """Remove the conventional top-level source-distribution directory."""
    path = PurePosixPath(name)
    if source_distribution and len(path.parts) > 1:
        return PurePosixPath(*path.parts[1:])
    return path


def audit_distribution(path: Path, *, release: bool = False) -> tuple[str, ...]:
    """Return release-boundary violations found in one built artifact."""
    source_distribution = path.name.endswith(".tar.gz")
    if path.suffix == ".whl":
        archive: ArchiveReader = ZipReader(path)
    elif source_distribution:
        archive = TarReader(path)
    else:
        return (f"{path}: unsupported distribution format",)

    violations: list[str] = []
    names = tuple(archive.names())
    if not names:
        return (f"{path}: archive is empty",)
    relatives = tuple(
        _relative_member(name, source_distribution=source_distribution) for name in names
    )
    if release:
        pattern = "PKG-INFO" if source_distribution else "*.dist-info/METADATA"
        metadata = [
            name for name, relative in zip(names, relatives, strict=True) if relative.match(pattern)
        ]
        if len(metadata) != 1:
            violations.append(f"{path}: expected exactly one {pattern}")
        else:
            headers = BytesHeaderParser().parsebytes(archive.read(metadata[0]))
            classifiers = headers.get_all("Classifier", [])
            for version in PYTHON_VERSIONS:
                if f"Programming Language :: Python :: {version}" not in classifiers:
                    violations.append(f"{path}: missing Python {version} classifier")

    extension = ".pyd" if path.name.endswith("win_amd64.whl") else ".so"
    modules: set[str] = set()
    for name, relative in zip(names, relatives, strict=True):
        if FORBIDDEN_DIRECTORIES.intersection(relative.parts):
            violations.append(f"{path}: forbidden directory in {relative}")
        if relative.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(f"{path}: forbidden research artifact {relative}")
        if relative.suffix.lower() in TEXT_SUFFIXES:
            if PRIVATE_PATH_TOKEN in archive.read(name):
                violations.append(f"{path}: private-path token in {relative}")
        # Reject copied dependencies, including auditwheel-renamed libtorch
        # libraries and versioned SONAMEs. Only our own extensions may ship.
        suffix = relative.suffix.lower()
        if suffix in {".so", ".pyd", ".dll", ".dylib", ".lib", ".a"} or ".so." in relative.name:
            module = (relative.parent / relative.name.split(".", 1)[0]).as_posix()
            if (
                source_distribution
                or suffix not in {".so", ".pyd"}
                or (release and suffix != extension)
                or module not in PORTABLE_MODULES | {BRIDGE}
                or module in modules
            ):
                violations.append(f"{path}: unexpected binary {relative}")
            modules.add(module)

    if source_distribution:
        for filename in NATIVE_SOURCES:
            if PurePosixPath("src/native", filename) not in relatives:
                violations.append(f"{path}: missing native source {filename}")
    else:
        if release or modules:
            for missing in sorted(PORTABLE_MODULES - modules):
                violations.append(f"{path}: missing portable extension {missing}")
        if (BRIDGE in modules) != (GUARD in relatives):
            violations.append(f"{path}: incomplete LibTorch extension and ABI guard")
        if release and BRIDGE not in modules:
            violations.append(f"{path}: missing LibTorch bridge")

    package_prefix = (
        PurePosixPath("src/torch_flash") if source_distribution else PurePosixPath("torch_flash")
    )
    if not any(
        relative == package_prefix or package_prefix in relative.parents for relative in relatives
    ):
        violations.append(f"{path}: torch_flash package source is missing")
    for required in REQUIRED_LEGAL_FILES:
        if source_distribution:
            present = PurePosixPath(required) in relatives
        else:
            suffix = f".dist-info/licenses/{required}"
            present = any(relative.as_posix().endswith(suffix) for relative in relatives)
        if not present:
            violations.append(f"{path}: required legal file is missing: {required}")
    return tuple(violations)


def audit_release(paths: Iterable[Path], version: str) -> tuple[str, ...]:
    """Require exactly one source archive and one wheel per supported target."""
    missing = {"sdist"} | {
        f"cp{version_tag.replace('.', '')}-{platform}"
        for version_tag in PYTHON_VERSIONS
        for platform in (LINUX, "macosx_arm64", "win_amd64")
    }
    prefix = f"torch_flash-{version}"
    violations = []
    for path in paths:
        if path.name == f"{prefix}.tar.gz":
            target = "sdist"
        else:
            fields = path.stem.split("-")
            if path.suffix != ".whl" or len(fields) != 5 or "-".join(fields[:2]) != prefix:
                violations.append(f"{path}: unexpected distribution name or version")
                continue
            _, _, python, abi, platform = fields
            if re.fullmatch(r"macosx_\d+_\d+_arm64", platform):
                platform = "macosx_arm64"
            elif LINUX in platform.split("."):
                platform = LINUX
            target = f"{python}-{platform}" if python == abi else "unsupported ABI"
        if target not in missing:
            violations.append(f"{path}: duplicate or unexpected target {target}")
        missing.discard(target)
    violations.extend(f"Missing release target: {target}" for target in sorted(missing))
    return tuple(violations)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="Require the full native release")
    parser.add_argument("distributions", nargs="+", type=Path)
    return parser


def main() -> int:
    """Audit all requested artifacts and return a shell status."""
    args = _parser().parse_args()
    violations = tuple(
        violation
        for distribution in args.distributions
        for violation in audit_distribution(distribution, release=args.release)
    )
    if args.release:
        metadata = Path(__file__).resolve().parents[1] / "pyproject.toml"
        version = tomllib.loads(metadata.read_text(encoding="utf-8"))["project"]["version"]
        violations += audit_release(args.distributions, version)
    if violations:
        for violation in violations:
            print(violation)
        return 1
    print(f"distribution audit passed for {len(args.distributions)} artifact(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
