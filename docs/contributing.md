# Contributing

The complete repository contribution policy is available in
[CONTRIBUTING.md](https://github.com/ThermoPhase-FCSRG/torch-flash/blob/main/CONTRIBUTING.md).

Scientific additions need primary-source provenance, explicit SI conversion,
model/parameter identity, independent numerical validation, and stated
limitations. Pull requests must retain the 99% branch-aware coverage gate.

## Development environments

Install the default environment for source, lint, typing, and tests. Install
the benchmark environment only when working with notebooks or external
comparison packages:

```bash
pixi install
pixi install -e benchmarks
```

The common quality gates are:

```bash
pixi run lint
pixi run format-check
pixi run typecheck
pixi run test-cov
pixi run sync-deps-check
pixi run api-docs-check
pixi run -e docs docs-check
```

## Organizing tests

Start with the module that owns the behavior. Keep its unit tests, numerical
regressions and routine integration tests together in `tests/test_<module>.py`.
For example, changes to `material_balance/rachford_rice.py` belong in
`tests/test_rachford_rice.py`. Drop a leading underscore from a private module
name. Add the domain when a short name would be ambiguous, as in
`tests/test_mixing_rules.py` for `mixing/rules.py`. Keep regression snapshots
beside the test file in the directory with the same stem.

Reserve a separate `test_*.py` file for a particularly long or important
integration test or an end-to-end study. Name it after the problem and group
related checks there. For example, `test_whitson_contest.py` exercises an
entire reference corpus. Before starting a new file, check whether the module
or an existing study already covers the problem.

### Choosing cases

Use the smallest set of tests that covers the required behavior. Identify
the failure each case would catch. For example, two feeds may follow the same
code path while only one exposes a loss of precision near a phase boundary.
Keep both when they test distinct numerical risks.

- Extend an existing test when the same inputs and solve already produce the
  result you need. One converged flash can support checks of phase count,
  material balance and fugacity equality. Compute reference values separately
  from the implementation under test.
- Parameterize distinct inputs that exercise the same behavior. Use readable
  case IDs so a failure identifies the model or state. Keep separate tests for
  different failure modes or incompatible setup.
- Before removing a case, compare inputs, assertions, tolerances, references
  and markers. Retain difficult states, derivative orders and failure
  diagnostics. Move existing snapshots with their tests and verify that their
  contents are unchanged.

### Sharing test setup

Use `@pytest.fixture` for setup that several tests repeat. Define it beside
the tests that use it. Move it to `tests/conftest.py` when multiple modules
need the same setup. The default function scope gives each test a fresh
model, trainable tensors and autograd graph. Reserve module or session scope
for data and solutions that all consumers treat as read-only. Each xdist
worker creates its own fixtures.

When several checks use the same setup or solution, the `subtests` fixture
in pytest 9 can identify each failing check and continue with the others.
For example, `with subtests.test(method=method):` identifies which derivative
method failed. Keep cases that need independent selection, markers or
isolation as separate tests or parameters. When comparing suites, report
subtests separately from collected items and check how many model builds or
solves the change actually saves.

### Running and comparing suites

`pixi run test-parallel` runs ordinary cases with `pytest-xdist`, stops the
workers and then runs cases marked `@pytest.mark.serial` in a separate session
with `-n 0`. Mark individual cases that change process-wide state or would
oversubscribe resources. Both kinds can live in the same file.

The runner requests small batches of tests from xdist (`--maxschedchunk=1`).
This helps distribute expensive cases from the same module across workers.
The subprocesses default to one thread each for OpenMP, MKL and OpenBLAS.
Explicit thread settings take precedence. Set `PYTEST_XDIST_AUTO_NUM_WORKERS`
to use the same worker count across runs.

To investigate slow runs, use `pixi run test-cov --durations=20` and time
the whole command. Inspect both phases separately. Test durations overlap
across workers, so their sum overestimates elapsed time. Compare with
`pixi run test-parallel --durations=20` to measure the cost of coverage.

Run `pixi run test-cov` before and after consolidation with the same data,
backends and environment. Compare collected and skipped cases by marker and
executed lines and branches by module. The combined branch-aware
coverage must stay at or above 99%. Investigate any lost coverage even when
the total still passes.

The Whitson contest is a required check for Rachford-Rice changes and suite
reorganizations. Set `TORCH_FLASH_WHITSON_DATA` to the contest checkout pinned
in the Linux CI workflow and run `pixi run test-whitson`. All 10,008 cases
must pass. The dedicated command fails if the data are missing. The ordinary
suite can skip this external corpus when no location is configured and no
local copy is available. A skip does not satisfy the required check.

## Public API documentation

The [API Reference](api.md) is generated from the signatures, type
annotations, and NumPy-style docstrings under `src/torch_flash`; do not copy
signatures into Markdown by hand. A public addition is not complete until its
source docstring states:

- parameter meaning, SI units, tensor shape, dtype/device behavior, and
  batching where applicable;
- return fields and their ordering;
- raised exceptions and emitted warnings;
- convergence criteria and residual meaning for iterative calculations; and
- scientific scope or conditioning limitations that affect interpretation.

Run `pixi run api-docs-check` to verify that every callable exported by the
documented modules has a docstring and the required API sections.

Add a domain page under `docs/api/` only when introducing a new public module,
then include it in the API table and `mkdocs.yml` navigation. The strict docs
build fails on unresolved API objects, malformed NumPy docstring sections,
and broken internal links.

## Dependency and release metadata

`pixi.toml` is the source of truth for dependency constraints. After editing
it, regenerate and verify the pip-facing metadata:

```bash
pixi run sync-deps
pixi run sync-deps-check
pixi lock --check
```

The `core` feature becomes the dependency set installed by
`pip install torch-flash`. The public pip extras are limited to:

| Capability | Pip installation | Pixi environment |
| --- | --- | --- |
| Default runtime | `pip install torch-flash` | `default` |
| Group identification | `pip install "torch-flash[groups]"` | `groups` |
| Intel sparse solver | `pip install "torch-flash[intel]"` | `intel` |
| GPU linear algebra | `pip install "torch-flash[gpu]"` | `gpu` |

The released default capability is also available from Conda-Forge:

```bash
conda install -c conda-forge torch-flash
```

`default` is the ordinary installation, not a pip extra. Test, development,
notebook, documentation, external-comparison, and benchmark dependencies stay
in Pixi. The `intel` and `gpu` extras currently apply to Linux and Windows, and
GPU execution requires a compatible CUDA runtime and device. Conda-only
interpreter, runtime, and accelerator selectors are filtered from pip
metadata; `scripts/sync_deps.py` records the intentional package-name,
version, and platform-marker translations.

Synchronize a release version with:

```bash
pixi run bump-version 0.1.3 --dry-run
pixi run bump-version 0.1.3
pixi lock
```

This updates the package metadata in `pyproject.toml`, the Pixi workspace,
`torch_flash.__version__`, and `CITATION.cff` together. The task stops if their
current versions differ, preventing a new bump from concealing an existing
metadata mismatch.

Before tagging `v<version>`, verify:

```bash
pixi run sync-deps-check
pixi lock --check
pixi run lint
pixi run format-check
pixi run typecheck
pixi run test-cov
pixi run build
pixi run -e default twine check dist/*
pixi run check-dist
```

The distribution checks enforce the public package boundary: notebooks,
tests, scripts, research datasets, and rendered research artifacts are not
included in wheels or source distributions.
