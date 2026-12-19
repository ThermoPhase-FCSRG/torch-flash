// Shared by the portable and LibTorch modules. No tensor or graph ownership.
#include "equilibrium.hpp"
#include "helmholtz_phase.hpp"

namespace helmholtz {
struct EquilibriumModel : IsothermalMixture {
    using IsothermalMixture::IsothermalMixture;

    int columns() const { return 2 * n + 3; }

    // The final column holds a phase fraction or the trial distance.
    void write(equilibrium::Array& rows, int row, const Vector& x, const Phase& phase,
               double amount) const {
        auto out = rows.mutable_unchecked<2>();
        for (int i = 0; i < n; ++i) {
            out(row, i) = x[i];
            out(row, n + i) = phase.log_phi[i];
        }
        out(row, 2 * n) = phase.z;
        out(row, 2 * n + 1) = phase.reduced_enthalpy;
        out(row, 2 * n + 2) = amount;
    }
};

py::tuple equilibrium_search(const HelmholtzTables& tables, const Ideal& ideal, double t, double p,
                             const Vector& feed, Vector wilson, const std::string& mode,
                             double tolerance, int limit) {
    equilibrium::require(t > 0 && p > 0 && std::isfinite(t) && std::isfinite(p));
    EquilibriumModel model(tables, ideal, t, p, std::move(wilson));
    return equilibrium::solve(model, feed, mode, tolerance, limit);
}
} // namespace helmholtz
