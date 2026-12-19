#pragma once

// SI, double precision. The caller owns all tables and supplies normalized
// mole fractions. No tables of model coefficients are duplicated here.
#include "critical_terms.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace helmholtz {
using Vector = std::vector<double>;

// Most density powers are small integers. Reuse them across all terms
// at this density, leaving noninteger and large exponents untouched.
struct ReducedPowers {
    std::array<double, 11> powers{};
    // Regular terms share integer decay powers and often temperatures
    // on an eighth-power grid. Reuse only exact matches at this state.
    std::array<double, 11> damping{};
    std::array<double, 129> thermal{};
    const double tau;
    ReducedPowers(double delta, double tau) : tau(tau) {
        thermal[0] = 1;
        thermal[8] = tau;
        set_density(delta);
    }
    double density() const { return powers[1]; }

    // A pressure search varies only density. Keep the powers of the
    // fixed inverse temperature, but invalidate every decay factor.
    void set_density(double delta) {
        damping.fill(0.);
        damping[0] = 1;
        powers[0] = 1;
        powers[1] = delta;
        for (size_t k = 2; k < powers.size(); ++k) {
            powers[k] = powers[k / 2] * powers[k - k / 2];
        }
    }
    double temperature(double exponent) {
        const double slot = 8 * exponent;
        if (!(slot >= 0 && slot < thermal.size() && slot == std::floor(slot)))
            return std::pow(tau, exponent);
        auto& value = thermal[static_cast<size_t>(slot)];
        if (value == 0)
            value = std::pow(tau, exponent);
        return value;
    }
    double decay(double exponent, double power) {
        if (!(exponent >= 0 && exponent < damping.size() && exponent == std::floor(exponent)))
            return std::exp(-power);
        auto& value = damping[static_cast<size_t>(exponent)];
        if (value == 0)
            value = std::exp(-power);
        return value;
    }
    double operator()(double power) const {
        if (power >= 0 && power < powers.size() && power == std::floor(power)) {
            return powers[static_cast<size_t>(power)];
        }
        return std::pow(powers[1], power);
    }
};

// One contiguous coefficient column per field. Reading the live columns
// also handles in-place updates and zeros that become active after a fit.
struct Regular {
    const double *n, *d, *t, *decay, *eta, *epsilon, *beta, *gamma, *linear, *shift;
    size_t width;

    // Kunz & Wagner (2012), Eqs. (14)-(15), Tables B7-B8.
    // Neumann et al. (2023), Eq. (9). Differentiate the log of the
    // density and temperature factors separately. The mixed log slope is zero.
    // Pressure root searches use only density derivatives and the
    // temperature curvature for the constant-volume heat capacity.
    template <int order, bool isotherm = false>
    Jet evaluate(size_t row, double delta, double tau, ReducedPowers& powers) const {
        Jet sum;
        const auto end = (row + 1) * width;
        for (auto k = row * width; k < end; ++k) {
            if (n[k] == 0) {
                continue;
            }
            const double u = delta - epsilon[k], v = tau - gamma[k];
            const double power = decay[k] == 0 ? 0 : powers(decay[k]);
            const bool simple = eta[k] == 0 && beta[k] == 0 && linear[k] == 0;
            const double factor = simple ? powers.decay(decay[k], power)
                                         : std::exp(-power - eta[k] * u * u - beta[k] * v * v -
                                                    linear[k] * (delta - shift[k]));
            const double term = n[k] * powers(d[k]) * powers.temperature(t[k]) * factor;
            sum.value += term;
            if constexpr (order > 0) {
                const double density_power_slope = d[k] / delta;
                const double thermal_power_slope = t[k] / tau;
                const double decay_slope = decay[k] == 0 ? 0. : -decay[k] * power / delta;
                const double damping =
                    simple ? decay_slope : decay_slope - 2 * eta[k] * u - linear[k];
                const double ld = density_power_slope + damping;
                const double lt =
                    simple ? thermal_power_slope : thermal_power_slope - 2 * beta[k] * v;
                sum.delta += term * ld;
                if constexpr (!isotherm)
                    sum.tau += term * lt;
                if constexpr (order > 1) {
                    // Group d(d-1) before division to avoid cancellation for
                    // linear density powers in the dilute limit.
                    const double dd =
                        (d[k] * (d[k] - 1) - decay[k] * (decay[k] - 1) * power) / (delta * delta) +
                        damping * (2 * density_power_slope + damping) - 2 * eta[k];
                    const double tt =
                        t[k] * (t[k] - 1) / (tau * tau) -
                        2 * beta[k] * (1 + v * (2 * thermal_power_slope - 2 * beta[k] * v));
                    sum.dd += term * dd;
                    if constexpr (!isotherm)
                        sum.dt += term * ld * lt;
                    sum.tt += term * tt;
                    if constexpr (order > 2) {
                        // The damping exponent has a quadratic Gaussian part,
                        // a linear part and, when present, -delta^decay.
                        const double decay_dd = decay[k] * (decay[k] - 1) * power / delta / delta;
                        const double damping_dd = -decay_dd - 2 * eta[k];
                        const double damping_ddd = -decay_dd * (decay[k] - 2) / delta;
                        sum.ddd += term * density_third_ratio(delta, d[k], damping, damping_dd,
                                                              damping_ddd);
                        if constexpr (!isotherm) {
                            sum.ddt += term * dd * lt;
                            sum.dtt += term * ld * tt;
                            // The same power times Gaussian rule applies along tau.
                            sum.ttt += term * density_third_ratio(tau, t[k], -2 * beta[k] * v,
                                                                  -2 * beta[k], 0.);
                        }
                    }
                }
            }
        }
        return sum;
    }
};

template <int order = 3> inline void add(Jet& dest, double weight, const Jet& a) {
    dest.value += weight * a.value;
    if constexpr (order > 0) {
        dest.delta += weight * a.delta;
        dest.tau += weight * a.tau;
    }
    if constexpr (order > 1) {
        dest.dd += weight * a.dd;
        dest.dt += weight * a.dt;
        dest.tt += weight * a.tt;
    }
    if constexpr (order > 2) {
        dest.ddd += weight * a.ddd;
        dest.ddt += weight * a.ddt;
        dest.dtt += weight * a.dtt;
        dest.ttt += weight * a.ttt;
    }
}

struct Critical {
    const double *n, *a, *b, *c, *d, *power, *exponent, *beta;
    size_t width;
    template <int order = 2> void add_terms(Jet& sum, size_t i, double delta, double tau) const {
        for (size_t k = i * width; k < (i + 1) * width; ++k) {
            if (n[k] != 0) {
                add<order>(sum, 1.,
                           NonAnalytic{n[k], a[k], b[k], c[k], d[k], power[k], exponent[k], beta[k]}
                               .evaluate<order>(delta, tau));
            }
        }
    }
};

struct GaoTerms {
    const double *n, *d, *t, *eta, *epsilon, *beta, *gamma, *b;
    size_t width;
    template <int order = 2> void add_terms(Jet& sum, size_t i, double delta, double tau) const {
        for (size_t k = i * width; k < (i + 1) * width; ++k) {
            if (n[k] != 0) {
                add<order>(sum, 1.,
                           GaoB{n[k], d[k], t[k], eta[k], epsilon[k], beta[k], gamma[k], b[k]}
                               .evaluate<order>(delta, tau));
            }
        }
    }
};

// Accumulate one diagonal or pair at a time. With a direction, contract
// each contribution immediately instead of allocating a square block.
struct CompositionCurvature {
    size_t count;
    const Vector* direction;
    Vector entries;

    CompositionCurvature(size_t n, const Vector* v)
        : count(n), direction(v), entries(v ? n : n * n) {}

    void diagonal(size_t i, double value) {
        if (direction) {
            entries[i] += value * (*direction)[i];
        } else {
            entries[i * count + i] += value;
        }
    }

    void pair(size_t i, size_t j, double value) {
        if (direction) {
            entries[i] += value * (*direction)[j];
            entries[j] += value * (*direction)[i];
        } else {
            entries[i * count + j] = entries[j * count + i] = value;
        }
    }
};

inline double primal(double value) {
    return value;
}

// The ordinary and directional kernels use the same reducing equations.
template <class Scalar> struct ReducingFunction {
    Scalar value = 0;
    std::vector<Scalar> dx;
    // Kunz & Wagner (2012), Eqs. (16)-(17). Neumann et al. (2023),
    // Eqs. (5)-(6). Preserve one-sided slopes when exactly one xi is zero.
    ReducingFunction(const std::vector<Scalar>& x, const double* critical, const double* pair,
                     const double* beta, const double* gamma, bool inverse, bool gradients,
                     CompositionCurvature* hessian = nullptr)
        : dx(gradients ? x.size() : 0) {
        for (size_t i = 0; i < x.size(); ++i) {
            const double pure = inverse ? 1. / critical[i] : critical[i];
            value += x[i] * x[i] * pure;
            if (gradients) {
                dx[i] += 2 * x[i] * pure;
            }
            if (hessian) {
                hessian->diagonal(i, 2 * pure);
            }
            for (size_t j = i + 1; j < x.size(); ++j) {
                const size_t k = i * x.size() + j;
                const double xi = primal(x[i]), xj = primal(x[j]);
                if (xi + xj == 0)
                    continue;
                const double b2 = beta[k] * beta[k], denom = b2 * xi + xj;
                const double prefactor = 2 * beta[k] * gamma[k] * pair[k];
                // Use bounded ratios. The reciprocal of denom can overflow
                // for trace species with finite reducing properties.
                const double ratio = (xi + xj) / denom, factor = prefactor * ratio;
                const double contribution = xi * xj * factor;
                if constexpr (std::is_same_v<Scalar, double>) {
                    value += contribution;
                    if (!gradients && !hessian)
                        continue;
                }
                const double u = xi / denom, v = xj / denom;
                const double common = prefactor * u * xj;
                const double di = xj * factor + common * (1 - b2 * ratio);
                const double dj = xi * factor + common * (1 - ratio);
                if constexpr (std::is_same_v<Scalar, double>) {
                    if (gradients) {
                        dx[i] += di;
                        dx[j] += dj;
                    }
                    if (!hessian)
                        continue;
                }
                // Twice differentiate xi*xj*(xi+xj)/(b²*xi+xj).
                const double change = 2 * prefactor * (1 - b2);
                const double ii = change * v * v * v, jj = -change * b2 * u * u * u;
                const double ij = factor + 0.5 * change * u * v * (b2 * u - v);
                if constexpr (std::is_same_v<Scalar, double>) {
                    hessian->diagonal(i, ii);
                    hessian->diagonal(j, jj);
                    hessian->pair(i, j, ij);
                } else {
                    // The two-direction evaluation always requests the gradient.
                    value += compose(x[i], x[j], contribution, di, dj, ii, ij, jj);
                    const double third = pair_contraction(x[i], x[j], u, v, change, b2, denom);
                    dx[i] += Scalar(di, ii * x[i].u + ij * x[j].u, ii * x[i].v + ij * x[j].v,
                                    ii * x[i].uv + ij * x[j].uv - v * third);
                    dx[j] += Scalar(dj, ij * x[i].u + jj * x[j].u, ij * x[i].v + jj * x[j].v,
                                    ij * x[i].uv + jj * x[j].uv + u * third);
                }
            }
        }
    }
};

using Reduction = ReducingFunction<double>;

struct WeightSlopes {
    Vector delta, tau;
    explicit WeightSlopes(size_t count) : delta(count), tau(count) {}
};

// Compact state for repeated products. Only the linear-in-species
// derivatives survive the forward pass. Pair terms are streamed later.
struct ResidualSlopes {
    std::string task;
    Jet jet;
    double total, temperature, coordinate;
    Vector fractions, explicit_dx;
    WeightSlopes mixed;
    explicit ResidualSlopes(size_t count) : mixed(count) {}
};

struct Residual {
    Regular pure, departure;
    Critical critical;
    GaoTerms gao;
    const double* scale;

    template <int order, bool isotherm = false>
    Jet component(size_t i, double delta, double tau, ReducedPowers& powers) const {
        Jet a = pure.evaluate<order, isotherm>(i, delta, tau, powers);
        critical.add_terms<order>(a, i, delta, tau);
        gao.add_terms<order>(a, i, delta, tau);
        return a;
    }

    template <int order>
    Jet evaluate(const Vector& x, double delta, double tau, Vector* dx = nullptr,
                 bool density_derivative = false, WeightSlopes* mixed = nullptr,
                 CompositionCurvature* second = nullptr) const {
        ReducedPowers powers(delta, tau);
        return evaluate<order>(x, powers, dx, density_derivative, mixed, second);
    }

    template <int order, bool isotherm = false>
    Jet evaluate(const Vector& x, ReducedPowers& powers, Vector* dx = nullptr,
                 bool density_derivative = false, WeightSlopes* mixed = nullptr,
                 CompositionCurvature* second = nullptr) const {
        // Kunz & Wagner (2012), Eq. (10), and Neumann et al. (2023),
        // Eqs. (3) and (8). dx here holds only the explicit derivatives
        // of the mixture weights at fixed delta and tau.
        Jet sum;
        const double delta = powers.density(), tau = powers.tau;
        for (size_t i = 0; i < x.size(); ++i) {
            const Jet a = component<order, isotherm>(i, delta, tau, powers);
            add<order>(sum, x[i], a);
            if (dx) {
                (*dx)[i] = density_derivative ? a.delta : a.value;
            }
            if (mixed) {
                mixed->delta[i] = density_derivative ? a.dd : a.delta;
                mixed->tau[i] = density_derivative ? a.dt : a.tau;
            }
        }
        for (size_t i = 0; i < x.size(); ++i) {
            for (size_t j = i + 1; j < x.size(); ++j) {
                const auto k = i * x.size() + j;
                if (scale[k] == 0) {
                    continue;
                }
                const auto a = departure.evaluate<order, isotherm>(k, delta, tau, powers);
                add<order>(sum, x[i] * x[j] * scale[k], a);
                if (dx) {
                    const double contribution = scale[k] * (density_derivative ? a.delta : a.value);
                    (*dx)[i] += x[j] * contribution;
                    (*dx)[j] += x[i] * contribution;
                    if (mixed) {
                        if (second)
                            second->pair(i, j, contribution);
                        const double dd = scale[k] * (density_derivative ? a.dd : a.delta);
                        const double dt = scale[k] * (density_derivative ? a.dt : a.tau);
                        mixed->delta[i] += x[j] * dd;
                        mixed->delta[j] += x[i] * dd;
                        mixed->tau[i] += x[j] * dt;
                        mixed->tau[j] += x[i] * dt;
                    }
                }
            }
        }
        return sum;
    }
    // The cross derivative of x_i x_j F_ij is F_ij. Pure weights
    // are linear and do not contribute. Kunz & Wagner (2012), Eq. (10).
    void pair_curvature(size_t count, double delta, double tau, bool derivative,
                        CompositionCurvature& second) const {
        ReducedPowers powers(delta, tau);
        for (size_t i = 0; i < count; ++i) {
            for (size_t j = i + 1; j < count; ++j) {
                const size_t k = i * count + j;
                if (scale[k] == 0)
                    continue;
                const double value = derivative
                                         ? departure.evaluate<1>(k, delta, tau, powers).delta
                                         : departure.evaluate<0>(k, delta, tau, powers).value;
                second.pair(i, j, scale[k] * value);
            }
        }
    }
};

// Inverse temperature derivatives scaled by tau and tau². For each
// component tau_i = Tc_i/T, so these weighted derivatives add directly
// to those of the residual at the mixture's own reduced temperature.
struct ThermalTerms {
    double value = 0, slope = 0, curvature = 0;
};

enum class IdealRequest { Value, First, Second, CurvatureOnly };

struct Ideal {
    const double *constant, *linear, *logarithm, *tau_log, *scale;
    const double *power_n, *power_t, *planck_n, *planck_theta, *gerg_n, *gerg_theta, *gerg_sign;
    size_t powers, plancks, hyperbolic;

    // Ideal-gas terms at the pure reduced temperature Tc/T. Kunz &
    // Wagner (2012), Eqs. (12)-(13). Neumann et al. (2023), Eq. (2).
    // Cv and root screening need only curvature, without the logarithms.
    template <IdealRequest request> ThermalTerms thermal(size_t i, double tau) const {
        constexpr bool value = request != IdealRequest::CurvatureOnly;
        constexpr bool first = request == IdealRequest::First || request == IdealRequest::Second;
        constexpr bool second = request == IdealRequest::Second || !value;
        ThermalTerms terms;
        if constexpr (value) {
            const double log_tau = std::log(tau);
            terms.value =
                constant[i] + linear[i] * tau + (logarithm[i] + tau_log[i] * tau) * log_tau;
            if constexpr (first)
                terms.slope = linear[i] * tau + logarithm[i] + tau_log[i] * tau * (1 + log_tau);
        }
        if constexpr (second)
            terms.curvature = -logarithm[i] + tau_log[i] * tau;
        for (size_t k = i * powers; k < (i + 1) * powers; ++k) {
            const auto power = power_t[k];
            const double term = power_n[k] * std::pow(tau, power);
            if constexpr (value)
                terms.value += term;
            if constexpr (first)
                terms.slope += term * power;
            if constexpr (second)
                terms.curvature += term * power * (power - 1);
        }
        for (size_t k = i * plancks; k < (i + 1) * plancks; ++k) {
            if (planck_n[k] == 0) {
                continue;
            }
            const double u = planck_theta[k] * tau, den = -std::expm1(-u);
            if constexpr (value)
                terms.value += planck_n[k] * std::log(den);
            const double ratio = u / den;
            const double decay = std::exp(-u);
            if constexpr (first)
                terms.slope += planck_n[k] * ratio * decay;
            if constexpr (second)
                terms.curvature -= planck_n[k] * ratio * ratio * decay;
        }
        for (size_t k = i * hyperbolic; k < (i + 1) * hyperbolic; ++k) {
            if (gerg_n[k] == 0) {
                continue;
            }
            const double u = std::abs(gerg_theta[k] * tau);
            const bool sinh = gerg_sign[k] > 0;
            // Match the tensor implementation's lower bound on the argument.
            const double safe = std::max(u, std::numeric_limits<double>::min());
            const double decay = std::exp(-2 * safe);
            const double den = sinh ? -std::expm1(-2 * safe) : 1. + decay;
            if constexpr (value)
                terms.value +=
                    gerg_n[k] * (sinh ? 1. : -1.) * (safe + std::log(den) - std::log(2.));
            const double ratio = u < safe ? 0. : u / den;
            if constexpr (first)
                terms.slope += gerg_n[k] * ratio * (sinh ? 1. + decay : std::expm1(-2 * u));
            // Both ln(sinh u) and -ln(cosh u) have negative curvature.
            if constexpr (second)
                terms.curvature -= 4 * gerg_n[k] * ratio * ratio * decay;
        }
        return {scale[i] * terms.value, scale[i] * terms.slope, scale[i] * terms.curvature};
    }
};
} // namespace helmholtz
