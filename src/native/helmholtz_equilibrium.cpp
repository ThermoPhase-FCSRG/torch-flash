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

// One packed row per homogeneous state: T, P and normalized mole fractions.
// The same isotherm serves stability, phase splits and homogeneous properties.
// No Wilson estimates or composition gradients are needed for volume alone.
equilibrium::Array outer_volumes(const HelmholtzTables& b, const Ideal& ideal, size_t n,
                                 const equilibrium::Array& states, const std::string& phase) {
    using Root = equilibrium::Root;
    equilibrium::require(states.ndim() == 2 && states.shape(1) == static_cast<py::ssize_t>(n + 2));
    equilibrium::require(phase == "stable" || phase == "vapor" || phase == "liquid");
    const auto branch = phase == "stable" ? Root::stable :
                        phase == "vapor" ? Root::vapor : Root::liquid;
    const auto inputs = states.unchecked<2>();
    equilibrium::Array output(states.shape(0));
    auto volumes = output.mutable_unchecked<1>();
    Vector x(n);
    for (py::ssize_t row = 0; row < states.shape(0); ++row) {
        const double t = inputs(row, 0), p = inputs(row, 1);
        equilibrium::require(t > 0 && p > 0 && std::isfinite(t) && std::isfinite(p));
        double ideal_curvature = 0.;
        for (size_t i = 0; i < n; ++i) {
            x[i] = inputs(row, i + 2);
            equilibrium::require(x[i] >= 0 && std::isfinite(x[i]));
            ideal_curvature += x[i] *
                ideal.thermal<IdealRequest::CurvatureOnly>(i, b.tc[i] / t).curvature;
        }
        const Reduction tr(x, b.tc, b.tc_pair, b.bt, b.gt, false, false);
        const Reduction vr(x, b.rhoc, b.volume_pair, b.bv, b.gv, true, false);
        IsothermalMixture::Isotherm curve{b.residual, x, tr.value / t, p * vr.value / (*b.gas * t),
                                          ideal_curvature};
        try {
            volumes(row) = vr.value / curve.select(branch, true);
        } catch (const py::value_error&) {
            // Retry only this row in the independent tensor search.
            volumes(row) = std::numeric_limits<double>::quiet_NaN();
        }
    }
    return output;
}

py::tuple equilibrium_search(const HelmholtzTables& tables, const Ideal& ideal, double t, double p,
                             const Vector& feed, Vector wilson, const std::string& mode,
                             double tolerance, int limit) {
    equilibrium::require(t > 0 && p > 0 && std::isfinite(t) && std::isfinite(p));
    EquilibriumModel model(tables, ideal, t, p, std::move(wilson));
    return equilibrium::solve(model, feed, mode, tolerance, limit);
}

// Jacobian of the converged equations, with solution columns followed by
// (T, P, feed). Both the adjoint and the tangent use this same matrix.
equilibrium::Array equilibrium_jacobian(const HelmholtzTables& tables, int n,
                                        const equilibrium::Array& rows,
                                        const equilibrium::Array& state, bool split) {
    const int width = 2 * n + 3;
    if (n < 2 || rows.ndim() != 2 || rows.shape(0) != 2 || rows.shape(1) != width ||
        state.ndim() != 1 || state.shape(0) != n + 2)
        throw py::value_error("Inconsistent equilibrium dimensions");
    const auto solution = rows.unchecked<2>();
    const auto inputs = state.unchecked<1>();
    const double t = inputs(0), p = inputs(1);
    equilibrium::require(t > 0 && p > 0 && std::isfinite(t) && std::isfinite(p));

    using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const int size = 2 * width, conditions = 4 + 2 * n;
    equilibrium::Array result({size, size + n + 2});
    Eigen::Map<RowMatrix> jac(result.mutable_data(), size, size + n + 2);
    jac.setZero();

    for (int phase = 0; phase < 2; ++phase) {
        const int x_col = phase * width, phi_col = x_col + n;
        const int z_col = phi_col + n, amount_col = z_col + 2;
        const double z = solution(phase, 2 * n);
        equilibrium::require(z > 0 && std::isfinite(z));
        const double volume = z * *tables.gas * t / p;
        Vector x(n), gradient;
        for (int i = 0; i < n; ++i) {
            x[i] = solution(phase, i);
            equilibrium::require(x[i] > 0 && std::isfinite(x[i]));
        }
        // Use the actual mole total to match the extensive tensor equations
        // even when Rachford-Rice leaves a few ulps in the two unit sums.
        const double total = mole_total(x);
        for (double& value : x)
            value /= total;
        const auto h = tables.curvature("extensive", t, volume, x, total, true, nullptr,
                                        nullptr, &gradient);
        const Eigen::Map<const RowMatrix> hessian(h.data(), n + 2, n + 2);

        // Kunz & Wagner (2012), Eq. (18), Tables B1 and B3. For A = A^r/(RT)
        // the three residuals are Z - 1 + V A_V, h - Z + 1 + T A_T and
        // log(phi_i) + log(Z) - A_ni. Here V = ZRT/P, h = H^r/(RT).
        auto partial = [&](int row, int axis, double factor, double d_t, double d_v) {
            const double dv = factor * hessian(axis, 1) + d_v;
            jac(row, size) = factor * hessian(axis, 0) + d_t + dv * volume / t;
            jac(row, size + 1) = -dv * volume / p;
            jac(row, z_col) = dv * volume / z;
            jac.block(row, x_col, 1, n) = factor * hessian.block(axis, 2, 1, n);
        };
        partial(phase, 1, volume, 0., gradient[1]);
        jac(phase, z_col) += 1.;
        partial(2 + phase, 0, t, gradient[0], 0.);
        jac(2 + phase, z_col) -= 1.;
        jac(2 + phase, z_col + 1) = 1.;
        for (int i = 0; i < n; ++i) {
            const int row = 4 + phase * n + i;
            partial(row, 2 + i, -1., 0., 0.);
            jac(row, z_col) += 1. / z;
            jac(row, phi_col + i) = 1.;

            // Michelsen (1982), Part I, Eqs. (11)-(12), Part II, Eq. (5).
            // d(mu_i/RT) = dx_i/x_i + dlog(phi_i) up to common terms.
            const int chemical = conditions + (split ? 0 : n) + i;
            const double sign = phase == 0 ? -1. : 1.;
            jac(chemical, x_col + i) = sign / solution(phase, i);
            jac(chemical, phi_col + i) = sign;
            if (split) {
                const int balance = conditions + n + i;
                jac(balance, x_col + i) = solution(phase, width - 1);
                jac(balance, amount_col) = solution(phase, i);
                jac(balance, size + 2 + i) = -1.;
                jac(size - 2 + phase, x_col + i) = 1.;
            } else if (phase == 1) {
                // The first row holds the feed. The trial's last field is
                // the common tangent-plane distance at stationarity.
                jac(conditions + i, i) = 1.;
                jac(conditions + i, size + 2 + i) = -1.;
                jac(chemical, amount_col) = -1.;
                jac(size - 2, x_col + i) = 1.;
                jac(size - 1, width - 1) = 1.;
            }
        }
    }
    equilibrium::require(jac.allFinite());
    return result;
}
} // namespace helmholtz
