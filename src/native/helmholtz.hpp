#pragma once

// SI, double precision. The caller owns all tables and supplies normalized
// mole fractions. No tables of model coefficients are duplicated here.
#include "critical_terms.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace helmholtz {
using Vector = std::vector<double>;

// Most density powers are small integers. Reuse them across all terms
// at this density, leaving noninteger and large exponents untouched.
struct DensityPowers {
    std::array<double, 11> powers{};
    explicit DensityPowers(double delta) {
        powers[0] = 1;
        powers[1] = delta;
        for (size_t k = 2; k < powers.size(); ++k) {
            powers[k] = powers[k / 2] * powers[k - k / 2];
        }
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
    template <int order>
    Jet evaluate(size_t row, double delta, double tau, const DensityPowers& powers) const {
        Jet sum;
        const auto end = (row + 1) * width;
        for (auto k = row * width; k < end; ++k) {
            if (n[k] == 0) {
                continue;
            }
            const double u = delta - epsilon[k], v = tau - gamma[k];
            const double power = decay[k] == 0 ? 0 : powers(decay[k]);
            const bool simple = eta[k] == 0 && beta[k] == 0 && linear[k] == 0;
            const double exponent =
                simple ? -power
                       : -power - eta[k] * u * u - beta[k] * v * v - linear[k] * (delta - shift[k]);
            const double thermal = t[k] == 0 ? 1. : (t[k] == 1 ? tau : std::pow(tau, t[k]));
            const double term =
                n[k] * powers(d[k]) * thermal * (exponent == 0 ? 1. : std::exp(exponent));
            sum.value += term;
            if constexpr (order > 0) {
                const double damping = -decay[k] * power / delta - 2 * eta[k] * u - linear[k];
                const double ld = d[k] / delta + damping;
                const double lt = t[k] / tau - 2 * beta[k] * v;
                sum.delta += term * ld;
                sum.tau += term * lt;
                if constexpr (order > 1) {
                    // Group d(d-1) before division to avoid cancellation for
                    // linear density powers in the dilute limit.
                    const double dd =
                        (d[k] * (d[k] - 1) - decay[k] * (decay[k] - 1) * power) / (delta * delta) +
                        damping * (2 * d[k] / delta + damping) - 2 * eta[k];
                    const double tt = t[k] * (t[k] - 1) / (tau * tau) -
                                      2 * beta[k] * (1 + v * (2 * t[k] / tau - 2 * beta[k] * v));
                    sum.dd += term * dd;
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
                        sum.ddt += term * dd * lt;
                        sum.dtt += term * ld * tt;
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

struct Reduction {
    double value = 0;
    Vector dx;
    // Kunz & Wagner (2012), Eqs. (16)-(17). Neumann et al. (2023),
    // Eqs. (5)-(6). Preserve one-sided slopes when exactly one xi is zero.
    Reduction(const Vector& x, const double* critical, const double* pair, const double* beta,
              const double* gamma, bool inverse, bool gradients,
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
                const double xi = x[i], xj = x[j];
                if (xi + xj == 0) {
                    continue;
                }
                const double b2 = beta[k] * beta[k], denom = b2 * xi + xj;
                const double prefactor = 2 * beta[k] * gamma[k] * pair[k];
                const double scale = prefactor / denom;
                // Two trace species can make the reciprocal overflow even
                // though the homogeneous ratio stays finite.
                const double factor =
                    std::isfinite(scale) ? scale * (xi + xj) : prefactor * ((xi + xj) / denom);
                value += xi * xj * factor;
                if (gradients) {
                    const double common =
                        std::isfinite(scale) ? xi * xj * scale : prefactor * (xi / denom) * xj;
                    dx[i] += xj * factor + common * (1 - b2 * (xi + xj) / denom);
                    dx[j] += xi * factor + common * (1 - (xi + xj) / denom);
                }
                if (hessian) {
                    // Twice differentiate xi*xj*(xi+xj)/(b²*xi+xj).
                    // Ratios keep powers of a small denominator out of the result.
                    const double u = xi / denom, v = xj / denom;
                    const double change = 2 * prefactor * (1 - b2);
                    hessian->diagonal(i, change * v * v * v);
                    hessian->diagonal(j, -change * b2 * u * u * u);
                    const double mixed = factor + 0.5 * change * u * v * (b2 * u - v);
                    hessian->pair(i, j, mixed);
                }
            }
        }
    }
};

struct WeightSlopes {
    Vector delta, tau;
    explicit WeightSlopes(size_t count) : delta(count), tau(count) {}
};

// Compact state for repeated products. Only the linear-in-species
// derivatives survive the forward pass. Pair terms are streamed later.
struct ResidualSlopes {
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

    template <int order>
    Jet evaluate(const Vector& x, double delta, double tau, Vector* dx = nullptr,
                 bool density_derivative = false, WeightSlopes* mixed = nullptr,
                 CompositionCurvature* second = nullptr) const {
        // Kunz & Wagner (2012), Eq. (10), and Neumann et al. (2023),
        // Eqs. (3) and (8). dx here holds only the explicit derivatives
        // of the mixture weights at fixed delta and tau.
        Jet sum;
        const DensityPowers powers(delta);
        for (size_t i = 0; i < x.size(); ++i) {
            Jet a = pure.evaluate<order>(i, delta, tau, powers);
            critical.add_terms<order>(a, i, delta, tau);
            gao.add_terms<order>(a, i, delta, tau);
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
                const auto a = departure.evaluate<order>(k, delta, tau, powers);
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
        const DensityPowers powers(delta);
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

struct Ideal {
    const double *constant, *linear, *logarithm, *tau_log, *scale;
    const double *power_n, *power_t, *planck_n, *planck_theta, *gerg_n, *gerg_theta, *gerg_sign;
    size_t powers, plancks, hyperbolic;

    // Ideal-gas terms at the pure reduced temperature Tc/T. Kunz &
    // Wagner (2012), Eqs. (12)-(13). Neumann et al. (2023), Eq. (2).
    // The second logarithmic-coordinate factor below is tau² * alpha_tt.
    double thermal(size_t i, double tau, bool curvature) const {
        double result = curvature ? -logarithm[i] + tau_log[i] * tau
                                  : constant[i] + linear[i] * tau +
                                        (logarithm[i] + tau_log[i] * tau) * std::log(tau);
        for (size_t k = i * powers; k < (i + 1) * powers; ++k) {
            const auto power = power_t[k];
            result += power_n[k] * std::pow(tau, power) * (curvature ? power * (power - 1) : 1.);
        }
        for (size_t k = i * plancks; k < (i + 1) * plancks; ++k) {
            if (planck_n[k] == 0) {
                continue;
            }
            const double u = planck_theta[k] * tau, den = -std::expm1(-u);
            result +=
                planck_n[k] * (curvature ? -u * u * std::exp(-u) / (den * den) : std::log(den));
        }
        for (size_t k = i * hyperbolic; k < (i + 1) * hyperbolic; ++k) {
            if (gerg_n[k] == 0) {
                continue;
            }
            const double u = std::abs(gerg_theta[k] * tau);
            const bool sinh = gerg_sign[k] > 0;
            const double den = sinh ? -std::expm1(-2 * u) : 1. + std::exp(-2 * u);
            // Both ln(sinh u) and -ln(cosh u) have negative curvature.
            const double term = curvature ? -4 * u * u * std::exp(-2 * u) / (den * den)
                                          : (sinh ? 1. : -1.) * (u + std::log(den) - std::log(2.));
            result += gerg_n[k] * term;
        }
        return scale[i] * result;
    }
};
} // namespace helmholtz
