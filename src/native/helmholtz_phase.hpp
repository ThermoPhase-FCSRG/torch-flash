#pragma once

#include "equilibrium.hpp"
#include "helmholtz_hessian.hpp"
#include <optional>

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
    const double temperature, ideal_density;
    Vector ideal_curvature;

    IsothermalMixture(const HelmholtzTables& tables, const Ideal& ideal, double temperature,
                      double pressure, Vector wilson)
        : n(static_cast<int>(wilson.size())), wilson(std::move(wilson)), tables(tables),
          temperature(temperature), ideal_density(pressure / (*tables.gas * temperature)),
          ideal_curvature(n) {
        // Kunz & Wagner (2012), Eqs. (12)-(13). The ideal contribution
        // to Cv is independent of density and linear in mole fractions.
        for (int i = 0; i < n; ++i) {
            ideal_curvature[i] =
                ideal.thermal<IdealRequest::CurvatureOnly>(i, tables.tc[i] / temperature).curvature;
        }
    }

    // Gernert, Jäger & Span (2014), section 5, doi:10.1016/j.fluid.2014.05.012.
    // Work in reduced density d = rho/rho_r and pressure P/(rho_r R T).
    struct Isotherm {
        const Residual& residual;
        const Vector& x;
        const double tau, target, ideal_curvature;
        static constexpr int intervals_per_unit = 12;
        ReducedPowers powers{0., tau};

        struct Point {
            double d, error, slope, curvature, cv, alpha;

            bool admissible(double target) const {
                return slope > 0 && cv > 0 && std::isfinite(cv) &&
                       std::abs(error) <= 1e-10 * target;
            }
        };

        Point at(double d) {
            // Kunz & Wagner (2012), Eq. (18) and Table B2. The first
            // two density derivatives have the signs of P_rho and P_rhorho.
            powers.set_density(d);
            // Only the density derivatives and Cv enter the branch tests.
            const auto a = residual.evaluate<3, true>(x, powers);
            const double error = d * (1 + d * a.delta) - target;
            const double slope = 1 + 2 * d * a.delta + d * d * a.dd;
            const double curvature = 2 * a.delta + 4 * d * a.dd + d * d * a.ddd;
            equilibrium::require(std::isfinite(error) && std::isfinite(slope) &&
                                 std::isfinite(curvature));
            return {d, error, slope, curvature, -(tau * tau * a.tt + ideal_curvature), a.value};
        }

        // Safeguard Newton with the enclosing sign bracket. For a stationary
        // point of the slope only the bracket and a secant step are needed.
        Point refine(Point a, Point b, double Point::*field) {
            if (a.d > b.d)
                std::swap(a, b);
            equilibrium::require(a.*field == 0 || b.*field == 0 ||
                                 std::signbit(a.*field) != std::signbit(b.*field));
            const double tolerance = field == &Point::error ? target * 5e-14 : 1e-14;
            for (int step = 0; step < 80; ++step) {
                const Point& best = std::abs(a.*field) < std::abs(b.*field) ? a : b;
                const double value = best.*field;
                if (std::abs(value) <= tolerance)
                    return best;
                const double mid = .5 * (a.d + b.d);
                if (mid == a.d || mid == b.d)
                    break;
                double derivative;
                if (field == &Point::error)
                    derivative = best.slope;
                else if (field == &Point::slope)
                    derivative = best.curvature;
                else
                    derivative = (b.curvature - a.curvature) / (b.d - a.d);
                const double next = derivative != 0 ? best.d - value / derivative : mid;
                const Point trial = at(step < 12 && a.d < next && next < b.d ? next : mid);
                if (std::signbit(trial.*field) == std::signbit(a.*field))
                    a = trial;
                else
                    b = trial;
            }
            return std::abs(a.*field) < std::abs(b.*field) ? a : b;
        }

        // Search from the dilute limit or the dense bound. A change in
        // curvature can hide a close pair of spinodals between two points
        // with positive slopes. Locate the intervening slope minimum first.
        std::optional<Point> outer(bool liquid, const Point& high) {
            const double sign = liquid ? 1. : -1.;
            const double lower = std::min(1e-8, target * 1e-4);
            Point previous = liquid ? high : at(lower);
            if (sign * previous.error < 0 || previous.slope <= 0 ||
                sign * previous.curvature <= 0)
                return {};
            for (int i = 1; i <= high.d * intervals_per_unit; ++i) {
                const double offset = static_cast<double>(i) / intervals_per_unit;
                const double d = liquid ? std::max(lower, high.d - offset) : offset;
                Point next = at(d);
                const bool inflection = sign * next.curvature <= 0;
                if (inflection && next.slope > 0) {
                    // On the admissible side the slope decreases as we move
                    // inwards. The endpoint tangent bounds the pressure change.
                    if (std::abs(previous.error) > previous.slope * std::abs(d - previous.d))
                        return {};
                    next = refine(previous, next, &Point::curvature);
                }
                if (next.slope <= 0) {
                    // Eqs. (46)-(50). The first maximum bounds the vapor
                    // and the last minimum bounds the liquid.
                    const auto limit = refine(previous, next, &Point::slope);
                    if (sign * limit.curvature <= 0 || sign * limit.error >= 0)
                        return {};
                    next = limit;
                }
                if (sign * next.error <= 0) {
                    const auto root = refine(previous, next, &Point::error);
                    // Eqs. (51)-(52) apply over the whole sampled outer
                    // interval, including the candidate.
                    if (sign * root.curvature > 0 && root.admissible(target))
                        return root;
                    return {};
                }
                if (inflection)
                    return {};
                previous = next;
            }
            return {};
        }

        // Section 5, step 3(b). A monotone isotherm has one root and need
        // not have a vapor-like or liquid-like curvature everywhere.
        Point single(const Point& high, bool homogeneous) {
            Point previous = at(std::min(1e-8, target * 1e-4));
            equilibrium::require(previous.slope > 0 && high.slope > 0);
            std::optional<Point> root;
            // A prescribed homogeneous state can have just one crossing
            // even on a nonmonotone isotherm. Only accept that crossing
            // outside *all* loops: every pressure extremum must lie on the
            // same side of the target. This does not assign a phase label.
            double first_extremum = 0.;
            auto check_extremum = [&](const Point& a, const Point& b) {
                equilibrium::require(homogeneous);
                const Point limit = refine(a, b, &Point::slope);
                if (first_extremum == 0.)
                    first_extremum = limit.error;
                equilibrium::require(first_extremum * limit.error > 0.);
            };
            for (int i = 1; i <= high.d * intervals_per_unit; ++i) {
                const Point next = at(static_cast<double>(i) / intervals_per_unit);
                if ((previous.slope > 0) != (next.slope > 0)) {
                    check_extremum(previous, next);
                } else if (previous.slope > 0 && previous.curvature < 0 && next.curvature > 0) {
                    const auto minimum = refine(previous, next, &Point::curvature);
                    if (minimum.slope <= 0) {
                        check_extremum(previous, minimum);
                        check_extremum(minimum, next);
                    }
                }
                if (previous.error <= 0 && next.error >= 0)
                    root = refine(previous, next, &Point::error);
                previous = next;
            }
            equilibrium::require(root && root->admissible(target));
            return *root;
        }

        double select(Root branch, bool allow_other = false) {
            // Some water-rich solutions exceed 3 rho_r. Extend the finite
            // bound once if the pressure equation is not enclosed there.
            Point high = at(3.);
            if (high.error < 0)
                high = at(4.);
            equilibrium::require(high.error >= 0);
            if (branch != Root::stable) {
                const auto requested = outer(branch == Root::liquid, high);
                if (requested)
                    return requested->d;
                // Homogeneous phase labels are preferences. With a single
                // admissible branch both labels return the same volume.
                if (allow_other) {
                    if (const auto other = outer(branch != Root::liquid, high))
                        return other->d;
                }
                return single(high, allow_other).d;
            }
            const auto vapor = outer(false, high);
            const auto liquid = outer(true, high);
            if (!vapor)
                return liquid ? liquid->d : single(high, allow_other).d;
            if (!liquid)
                return vapor->d;
            // Section 5, step 4. Compare Gibbs energies only after testing
            // the outer branches. The common ideal-gas reference cancels.
            auto gibbs = [&](const Point& root) {
                const double z = target / root.d;
                return root.alpha + z - 1 - std::log(z);
            };
            const double gap = gibbs(*liquid) - gibbs(*vapor);
            equilibrium::require(liquid->d > vapor->d && std::isfinite(gap) &&
                                 std::abs(gap) > 1e-12);
            return gap < 0 ? liquid->d : vapor->d;
        }
    };

    Phase phase(Vector x, Root branch) const {
        // A Rachford–Rice composition may sum to one only up to its residual.
        equilibrium::normalize(x);
        const auto& b = tables;
        const Reduction tr(x, b.tc, b.tc_pair, b.bt, b.gt, false, true);
        const Reduction vr(x, b.rhoc, b.volume_pair, b.bv, b.gv, true, true);
        const double tau = tr.value / temperature;
        Isotherm isotherm{tables.residual, x, tau, ideal_density * vr.value,
                          equilibrium::dot(x, ideal_curvature)};
        const double delta = isotherm.select(branch);
        const double rho = delta / vr.value;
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
