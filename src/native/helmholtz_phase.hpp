#pragma once

#include "equilibrium.hpp"
#include "helmholtz_hessian.hpp"

namespace helmholtz {

// A single T,P solve can visit many compositions. The table views belong to
// the active Helmholtz kernel and are never retained beyond the solve.
struct IsothermalMixture {
    using Root = equilibrium::Root;

    struct Phase {
        double z, volume, reduced_enthalpy;
        Vector log_phi;
    };

    const int n;
    Vector wilson;
    const HelmholtzTables& tables;
    const double temperature, ideal_density, max_density;
    Vector ideal_curvature;

    IsothermalMixture(const HelmholtzTables& tables, const Ideal& ideal, double temperature,
                      double pressure, Vector wilson)
        : n(static_cast<int>(wilson.size())), wilson(std::move(wilson)), tables(tables),
          temperature(temperature), ideal_density(pressure / (*tables.gas * temperature)),
          max_density(std::max(10 * ideal_density,
                               100 * *std::max_element(tables.rhoc, tables.rhoc + n))),
          ideal_curvature(n) {
        // Kunz & Wagner (2012), Eqs. (12)-(13). The ideal contribution
        // to Cv is independent of density and linear in mole fractions.
        for (int i = 0; i < n; ++i) {
            ideal_curvature[i] =
                ideal.thermal<IdealRequest::CurvatureOnly>(i, tables.tc[i] / temperature).curvature;
        }
    }

    // Pressure roots use the same log-density bounds, branch seeds and
    // admissibility checks as MultiparameterEOS.molar_volume.
    struct Isotherm {
        const Residual& residual;
        const Vector& x;
        const double vr, tau, ideal_density, density_scale, max_density, ideal_curvature;

        double error(double log_density) const {
            // Kunz & Wagner (2012), Eq. (18), Neumann et al. (2023), Eq. (11).
            const double rho = 1. / std::exp(-log_density);
            const double delta = rho * vr;
            const auto a = residual.evaluate<1>(x, delta, tau);
            return rho * (1 + delta * a.delta) / ideal_density - 1;
        }

        double seeded_root(Root branch, bool above_reducing_temperature) const {
            const double seed = branch == Root::liquid ? std::max(ideal_density, 3 * density_scale)
                                                      : ideal_density;
            double current = std::log(seed), value = error(current);
            double slope = (error(current + 1e-4) - error(current - 1e-4)) / 2e-4;
            for (int step = 0; step < 20; ++step) {
                if (std::abs(value) <= 1e-10) {
                    const double rho = std::exp(current);
                    const bool consistent = branch == Root::liquid ? rho >= density_scale
                                                                    : rho <= density_scale;
                    if (!above_reducing_temperature && !consistent)
                        break;
                    // Keep the selected root even when pressure roundoff
                    // exceeds the polishing target. A fresh scan can land
                    // on another branch of a stiff isotherm.
                    const double correction = value / slope;
                    if (std::abs(value) > 1e-13 && std::abs(correction) < 1e-8 &&
                        std::abs(error(current - correction)) < std::abs(value))
                        current -= correction;
                    return 1. / std::exp(-current);
                }
                const double next = current + std::clamp(-value / slope, -.5, .5);
                if (!std::isfinite(next) || next == current)
                    break;
                const double trial = error(next);
                slope = (trial - value) / (next - current);
                if (!std::isfinite(slope) || std::abs(slope) <= std::numeric_limits<double>::min())
                    slope = (error(next + 1e-4) - error(next - 1e-4)) / 2e-4;
                current = next;
                value = trial;
            }
            return 0.;
        }

        // Keep a sign bracket around every secant update. A discontinuity
        // that does not close the pressure equation is not a root.
        double refine(double left, double right, double low, double high) const {
            double previous = left, current = right, previous_value = low, value = high;
            for (int step = 0; step < 12 + 80 && std::abs(value) > 1e-13; ++step) {
                double candidate = .5 * (left + right);
                if (candidate == left || candidate == right)
                    break;
                if (step < 12 && value != previous_value) {
                    const double secant =
                        current - value * (current - previous) / (value - previous_value);
                    if (secant >= left && secant <= right && secant != current)
                        candidate = secant;
                }
                previous = current;
                previous_value = value;
                current = candidate;
                value = error(current);
                if (std::signbit(low) != std::signbit(value)) {
                    right = current;
                } else {
                    left = current;
                    low = value;
                }
            }
            if (std::abs(value) > 1e-13) {
                current = .5 * (left + right);
                value = error(current);
            }
            return std::abs(value) <= 1e-8 ? 1. / std::exp(-current) : 0.;
        }

        double scan(Root branch, int intervals) const {
            const double first = std::log(std::min(ideal_density * 1e-4, density_scale * 1e-8));
            const double step = (std::log(max_density) - first) / intervals;
            double left = first, low = error(left);
            double selected = 0., best = std::numeric_limits<double>::infinity();
            for (int i = 1; i <= intervals; ++i) {
                const double right = first + i * step;
                const double high = error(right);
                double rho = 0.;
                if (std::isfinite(low) && std::isfinite(high) &&
                    (low == 0 || high == 0 || std::signbit(low) != std::signbit(high)))
                    rho = refine(left, right, low, high);
                left = right;
                low = high;
                if (rho == 0 || std::abs(rho - selected) <= 1e-8 * selected)
                    continue;
                if (branch == Root::vapor)
                    return rho;
                if (branch == Root::liquid) {
                    selected = rho;
                    continue;
                }
                // Neumann et al. (2023), Eqs. (11)-(12). Exclude negative
                // isothermal stiffness and nonpositive total Cv before
                // comparing Gibbs energies, including interior crossings.
                const double delta = rho * vr;
                const auto a = residual.evaluate<2>(x, delta, tau);
                const double stiffness = 1 + 2 * delta * a.delta + delta * delta * a.dd;
                const double cv_over_r = -(tau * tau * a.tt + ideal_curvature);
                if (!(std::isfinite(stiffness) && stiffness > 0 &&
                      std::isfinite(cv_over_r) && cv_over_r > 0))
                    continue;
                // Kunz & Wagner (2012), Table B1, residual G/(RT) at fixed T,P.
                const double z = ideal_density / rho;
                const double gibbs = a.value + z - 1 - std::log(z);
                equilibrium::require(std::isfinite(gibbs) && std::abs(gibbs - best) > 1e-12);
                if (gibbs < best) {
                    best = gibbs;
                    selected = rho;
                }
            }
            return selected;
        }

        double density(Root branch, bool above_reducing_temperature) const {
            if (branch != Root::stable) {
                const double rho = seeded_root(branch, above_reducing_temperature);
                if (rho > 0)
                    return rho;
            }
            // Halve the spacing if a close pair shared one interval.
            const double rho = scan(branch, 95);
            return rho > 0 ? rho : scan(branch, 190);
        }
    };

    Phase phase(Vector x, Root branch) const {
        // A Rachford–Rice composition may sum to one only up to its residual.
        equilibrium::normalize(x);
        const auto& b = tables;
        const Reduction tr(x, b.tc, b.tc_pair, b.bt, b.gt, false, true);
        const Reduction vr(x, b.rhoc, b.volume_pair, b.bv, b.gv, true, true);
        const double tau = tr.value / temperature;
        const double scale = std::inner_product(x.begin(), x.end(), b.rhoc, 0.);
        const Isotherm isotherm{tables.residual, x, vr.value, tau, ideal_density, scale,
                                max_density, equilibrium::dot(x, ideal_curvature)};
        const double rho = isotherm.density(branch, temperature >= tr.value);
        const double delta = rho * vr.value;
        equilibrium::require(rho > 0 && std::isfinite(rho) && !(delta == 1 && tau == 1));
        Vector gradient(n);
        const auto a = b.residual.evaluate<1>(x, delta, tau, &gradient);
        const double z = ideal_density / rho;
        // Kunz & Wagner (2012), Table B3. Include both reducing functions
        // before projecting the gradient into residual chemical potentials.
        for (int i = 0; i < n; ++i)
            gradient[i] += a.delta * rho * vr.dx[i] + a.tau * tr.dx[i] / temperature;
        const double mean = equilibrium::dot(x, gradient);
        const double log_z = std::log(z);
        for (double& entry : gradient) {
            entry = a.value + delta * a.delta + (entry - mean) - log_z;
            equilibrium::require(std::isfinite(entry));
        }
        // Kunz & Wagner (2012), Table B1. Residual h/(RT) at the selected root.
        const double reduced_enthalpy = z - 1 + tau * a.tau;
        equilibrium::require(std::isfinite(reduced_enthalpy));
        return {z, 1. / rho, reduced_enthalpy, std::move(gradient)};
    }

    Eigen::MatrixXd curvature(Vector x, const Phase& phase) const {
        equilibrium::normalize(x);
        // Michelsen (1982), Part I, Eqs. (11)-(12). G = A + PV, A_V = -P.
        // At fixed T,P eliminate V from the Hessian of A/(RT) on a one-mole
        // basis. The ideal terms add 1/V² to A_VV and 1/x_i to A_ii.
        // Each ideal A_iV is -1/V, which cancels along e_i - e_last.
        const double volume = phase.volume;
        const auto h = tables.curvature("extensive", temperature, volume, x, 1., true);
        const auto entry = [&](size_t i, size_t j) { return h[i * (n + 2) + j]; };
        const double stiffness = entry(1, 1) + 1. / (volume * volume);
        equilibrium::require(stiffness > 0 && std::isfinite(stiffness));
        const int last = n - 1, ref = last + 2;
        Eigen::MatrixXd projected(last, last);
        for (int j = 0; j < last; ++j) {
            const double dv = -(entry(1, j + 2) - entry(1, ref)) / stiffness;
            for (int i = 0; i <= j; ++i) {
                const double residual = (entry(i + 2, j + 2) - entry(i + 2, ref)) -
                                        (entry(ref, j + 2) - entry(ref, ref));
                const double ideal = 1 / x[last] + (i == j ? 1 / x[i] : 0.);
                projected(i, j) = projected(j, i) =
                    residual + ideal + (entry(i + 2, 1) - entry(ref, 1)) * dv;
            }
        }
        equilibrium::require(projected.allFinite());
        return projected;
    }
};
} // namespace helmholtz
