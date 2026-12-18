"""Measure the temporary heap inside the scalar C++ curvature kernel.

Run this independent check from the project root with PYTHONPATH=src.
It creates a temporary C++17 program with the model's real coefficient
tables and fills the same structures as the native adapter. An allocation
counter measures the maximum live payload requested from operator new,
including the return vector, after state construction. The test excludes
headers, allocator padding, stack, Python, shared tables and Torch tensors.
The dense test ends after the full Hessian has been built.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import torch

import torch_flash as tf

HARNESS = r"""
#include "helmholtz_hessian.hpp"
#include <cstdio>
#include <cstddef>
#include <new>
#include <cstdlib>
#include <cstdint>
using namespace helmholtz;

static bool measuring = false;
static size_t live = 0, peak = 0, largest = 0;
struct alignas(std::max_align_t) Header {size_t bytes;};
void* operator new(std::size_t n) {
    if (n > SIZE_MAX - sizeof(Header)) throw std::bad_alloc();
    auto h = static_cast<Header*>(std::malloc(n + sizeof(Header)));
    if (!h) throw std::bad_alloc();
    h->bytes = measuring ? n : 0;
    live += h->bytes;
    peak = std::max(peak, live);
    largest = std::max(largest, h->bytes);
    return h + 1;
}
void operator delete(void* p) noexcept {
    if (p) {
        auto h=static_cast<Header*>(p)-1;
        live -= h->bytes;
        std::free(h);
    }
}
void operator delete(void* p, std::size_t) noexcept {::operator delete(p);}

void report(int state, const char* model, HelmholtzTables& m, double T, double total, Vector x,
            const Vector& v, const Vector& reference) {
    const auto n=x.size();
    const std::string operation="psir_hessian";
    for(bool direct: {true, false}) {
        if (live != 0) std::abort();
        peak=largest=0;
        measuring=true;
        const auto result=m.curvature(operation,T,1.,x,total,true,direct ? &v : nullptr);
        measuring=false;
        if (live != result.size()*sizeof(double)) std::abort();
        if (direct && (largest > (n+2)*sizeof(double) || result.size()!=n)) std::abort();
        for(size_t i=0; i<n; ++i) {
            double value=direct ? result[i] :
                std::inner_product(result.begin()+i*n,result.begin()+(i+1)*n,v.begin()+2,0.);
            if (!(std::abs(value-reference[i])<=5e-14+2e-12*std::abs(reference[i]))) std::abort();
        }
        std::printf("%d,%s,%zu,%s,%zu,%zu,%zu\n",state,model,n,direct?"product":"matrix",peak,largest,live);
    }
}
int main(){
    std::puts("case,model,species,operation,peak_live_bytes,largest_request_bytes,returned_bytes");
"""


def _array(data):
    return "{" + ",".join(map(str, data)) + "}"


def _fixture(state):
    names = tuple(state["components"])
    factory = tf.gerg2008 if state["model"] == "GERG-2008" else tf.eoscg2021
    model = factory(names, dtype=torch.float64, device="cpu")
    lines = ["{", "HelmholtzTables m{};"]
    fields = dict(
        gas="gas_constant",
        tc="critical_temperature",
        rhoc="critical_density",
        tc_pair="_critical_temperature_pair",
        volume_pair="_inverse_density_pair",
        bt="beta_temperature",
        gt="gamma_temperature",
        bv="beta_volume",
        gv="gamma_volume",
        **{"residual.scale": "departure_scale"},
    )

    def table(key):
        column = model._buffers[key].flatten().tolist()
        lines.append(f"static const double {key}[]={_array(column)};")
        return key

    for attr, key in fields.items():
        lines.append(f"m.{attr}={table(key)};")
    regular = "n d t decay eta epsilon beta gamma linear_density linear_shift"
    for attr, prefix, columns, include in [
        ("pure", "pure_", regular, True),
        ("departure", "departure_", regular, True),
        (
            "critical",
            "pure_nonanalytic_",
            "n capital_a capital_b capital_c capital_d a b beta",
            model._has_nonanalytic_terms,
        ),
        ("gao", "pure_gaob_", "n d t eta epsilon beta gamma b", model._has_gaob_terms),
    ]:
        if include:
            keys = [table(prefix + col) for col in columns.split()]
            width = model._buffers[prefix + "n"].shape[-1]
            lines.append("m.residual." + attr + "={" + ",".join(keys) + "," + str(width) + "};")
    seed = _array([0, 0] + state["direction"])
    reference = _array(state["teqp"]["psir_hvp"])
    lines.append(
        f'report({state["case"]}, "{state["model"]}", m, {state["T_K"]}, '
        f"{state['rho_mol_m3']}, {_array(state['composition'])}, {seed}, {reference});"
    )
    lines.append("}")
    return "\n".join(lines)


def main():
    """Compile eight fixed input states and print one allocation profile per route."""
    states = json.loads(Path("notebooks/performance/results/helmholtz_hvp/after.json").read_text())[
        "checks"
    ]
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "measurement.cpp"
        target = source.with_suffix("")
        source.write_text(HARNESS + "\n".join(_fixture(s) for s in states[1::10]) + "\n}\n")
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                # Count requested storage without compiler allocation elision.
                "-O0",
                "-ffp-contract=off",
                "-Isrc/native",
                str(source),
                "-o",
                str(target),
            ],
            check=True,
        )
        subprocess.run([str(target)], check=True)


if __name__ == "__main__":
    main()
