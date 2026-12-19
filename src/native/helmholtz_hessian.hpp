#pragma once

#include "helmholtz.hpp"
#include <numeric>
#include <string>

namespace helmholtz {

// Neumaier summation limits loss of precision in projections of nearly
// cancelling partials and mixtures of major and trace species.
struct CompensatedSum {
    double sum = 0, correction = 0;

    void add(double term) {
        const double next = sum + term;
        correction += std::abs(sum) >= std::abs(term) ? (sum - next) + term : (term - next) + sum;
        sum = next;
    }
    double value() const {
        return sum + correction;
    }
};

inline double mole_total(const Vector& x) {
    CompensatedSum total;
    for (double v : x)
        total.add(v);
    return total.value();
}

template <class Iterator>
inline double compensated_dot(Iterator first, Iterator last, Vector::const_iterator other) {
    CompensatedSum sum;
    while (first != last)
        sum.add(*first++ * *other++);
    return sum.value();
}

// Axes are T, the public density or volume argument, then the independent
// mole amounts. Fixed composition needs only the first two axes.
// A directional calculation propagates one column H v, with one
// tangent per intermediate. A full matrix propagates the coordinate
// columns instead, using the same chain and product rules.
struct Differential {
    double value;
    Vector gradient, hessian;
    const Vector* direction;

    Differential(double value, size_t size, const Vector* direction)
        : value(value), gradient(size), hessian(direction ? size : size * size),
          direction(direction) {}

    size_t columns() const {
        return direction ? 1 : gradient.size();
    }

    double slope(size_t column) const {
        return direction ? compensated_dot(gradient.begin(), gradient.end(), direction->begin())
                         : gradient[column];
    }

    double& second(size_t i, size_t j) {
        return hessian[i * columns() + j];
    }

    void set_second(size_t i, size_t j, double entry) {
        second(i, j) = entry;
        if (!direction) {
            second(j, i) = entry;
        }
    }

    static Differential coordinate(double value, size_t size, size_t index, bool inverse,
                                   const Vector* direction) {
        Differential result(inverse ? 1. / value : value, size, direction);
        result.gradient[index] = inverse ? -result.value / value : 1.;
        if (inverse) {
            const double curvature = -2 * result.gradient[index] / value;
            result.second(index, direction ? 0 : index) =
                direction ? curvature * (*direction)[index] : curvature;
        }
        return result;
    }
};

inline Differential operator*(const Differential& a, const Differential& b) {
    const size_t size = a.gradient.size();
    Differential result(a.value * b.value, size, a.direction);
    for (size_t i = 0; i < size; ++i) {
        result.gradient[i] = a.gradient[i] * b.value + a.value * b.gradient[i];
    }
    for (size_t j = 0; j < result.columns(); ++j) {
        const double da = a.slope(j), db = b.slope(j);
        for (size_t i = j; i < size; ++i) {
            const size_t k = i * result.columns() + j;
            result.set_second(i, j,
                              a.hessian[k] * b.value + a.value * b.hessian[k] + a.gradient[i] * db +
                                  da * b.gradient[i]);
        }
    }
    return result;
}

// At N = sum n_i, the mole fraction tangent is (v_i - x_i sum v_j) / N.
// A plain composition cotangent has no temperature or volume slots.
struct AmountDirection {
    double amount = 0;
    Vector fractions;

    AmountDirection(const double* amounts, const Vector& x, double total) {
        if (amounts) {
            amount = std::accumulate(amounts, amounts + x.size(), 0.);
            fractions.resize(x.size());
            for (size_t i = 0; i < x.size(); ++i)
                fractions[i] = (amounts[i] - x[i] * amount) / total;
        }
    }
};

// In the mixed graph the first two entries are T and density or volume.
struct Direction : AmountDirection {
    const Vector* state;

    Direction(const Vector* v, const Vector& x, double total)
        : AmountDirection(v && v->size() > 2 ? v->data() + 2 : nullptr, x, total), state(v) {}

    double composition_slope(const Vector& gradient, size_t j) const {
        if (state) {
            return compensated_dot(gradient.begin(), gradient.end(), state->begin() + 2);
        }
        return j >= 2 ? gradient[j - 2] : 0.;
    }
};

// x_i = n_i / N. Apply the Jacobian (I - x 1^T) / N without a dense
// matrix product. The second derivative of this normalization contributes
// -(g_i + g_j) / N, with g already expressed in mole coordinates.
inline void project_gradient(Vector& gradient, const Vector& x, double total) {
    const double mean = compensated_dot(gradient.begin(), gradient.end(), x.begin());
    for (double& entry : gradient) {
        entry = (entry - mean) / total;
    }
}

inline Differential from_fractions(double value, Vector& dx, const CompositionCurvature& second,
                                   const Vector& x, double total, const Direction& direction) {
    const size_t count = dx.size();
    Differential result(value, count + 2, direction.state);
    if (!count) {
        return result;
    }
    project_gradient(dx, x, total);
    std::copy(dx.begin(), dx.end(), result.gradient.begin() + 2);
    const auto& dxx = second.entries;
    if (direction.state) {
        // H_n v = J^T (H_x v_x) - (g sum(v_n) + 1 (g . v_n)) / N.
        const double center = compensated_dot(dxx.begin(), dxx.end(), x.begin());
        const double slope = direction.composition_slope(dx, 0);
        for (size_t i = 0; i < count; ++i) {
            result.hessian[i + 2] = (dxx[i] - center - dx[i] * direction.amount - slope) / total;
        }
        return result;
    }
    Vector mean(count);
    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < count; ++j) {
            mean[i] += dxx[i * count + j] * x[j];
        }
    }
    const double center = compensated_dot(mean.begin(), mean.end(), x.begin());
    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            const double centered = dxx[i * count + j] - (mean[i] + mean[j]) + center;
            result.second(i + 2, j + 2) = result.second(j + 2, i + 2) =
                (centered / total - (dx[i] + dx[j])) / total;
        }
    }
    return result;
}

// Chain rule for F(delta, tau, x), where F is alpha^r or alpha^r_delta.
// The explicit composition terms come from the linear pure weights and
// the quadratic departure weights in Kunz & Wagner (2012), Eq. (10).
inline Differential compose_residual(const Jet& a, bool derivative, const Differential& delta,
                                     const Differential& tau, Vector& dx, WeightSlopes& weights,
                                     const CompositionCurvature& second, const Vector& x,
                                     double total, const Direction& direction) {
    auto result = from_fractions(derivative ? a.delta : a.value, dx, second, x, total, direction);
    const double fd = derivative ? a.dd : a.delta, ft = derivative ? a.dt : a.tau;
    const double fdd = derivative ? a.ddd : a.dd, fdt = derivative ? a.ddt : a.dt;
    const double ftt = derivative ? a.dtt : a.tt;
    project_gradient(weights.delta, x, total);
    project_gradient(weights.tau, x, total);
    const size_t size = result.gradient.size();
    const auto& d = delta.gradient;
    const auto& t = tau.gradient;
    for (size_t i = 0; i < size; ++i) {
        result.gradient[i] += fd * d[i] + ft * t[i];
    }
    for (size_t j = 0; j < result.columns(); ++j) {
        const double vd = delta.slope(j), vt = tau.slope(j);
        const double wd = direction.composition_slope(weights.delta, j);
        const double wt = direction.composition_slope(weights.tau, j);
        for (size_t i = j; i < size; ++i) {
            const size_t k = i * result.columns() + j;
            double entry = result.hessian[k] + fd * delta.hessian[k] + ft * tau.hessian[k] +
                           fdd * d[i] * vd + ftt * t[i] * vt + fdt * (d[i] * vt + vd * t[i]);
            if (i >= 2) {
                entry += weights.delta[i - 2] * vd + weights.tau[i - 2] * vt;
            }
            result.set_second(i, j, entry + wd * d[i] + wt * t[i]);
        }
    }
    return result;
}

struct HelmholtzTables {
    const double *gas, *tc, *rhoc, *tc_pair, *volume_pair, *bt, *gt, *bv, *gv;
    Residual residual{};

    Differential reducing(const Vector& x, double total, size_t count, bool volume,
                          const Direction& direction) const {
        CompositionCurvature hessian(count, direction.state ? &direction.fractions : nullptr);
        auto* second = count ? &hessian : nullptr;
        auto r = volume ? Reduction(x, rhoc, volume_pair, bv, gv, true, count != 0, second)
                        : Reduction(x, tc, tc_pair, bt, gt, false, count != 0, second);
        return from_fractions(r.value, r.dx, hessian, x, total, direction);
    }

    // Fixed T and fixed second coordinate. The active vector can contain
    // one or many species. Keep every composition derivative directional.
    Vector amount_product(const std::string& task, double temperature, double coordinate,
                          const Vector& x, double total, const Vector& seed,
                          const ResidualSlopes* saved = nullptr) const {
        const size_t offset = task == "psir_hessian" ? 0 : 2;
        Vector result(x.size() + offset);
        write_amount_product(task, temperature, coordinate, x, total, seed.data() + 2,
                             result.data() + offset, saved, 1.);
        return result;
    }

    // Both buffers have one entry per species. For an ordinary reverse
    // pass, read the incoming cotangent and write the result in place
    // without allocating or copying the two inactive state coordinates.
    void write_amount_product(const std::string& task, double temperature, double coordinate,
                              const Vector& x, double total, const double* seed, double* result,
                              const ResidualSlopes* saved, double scale) const {
        const bool density = task == "psir" || task == "psir_hessian";
        const bool extensive = density || task == "extensive";
        const bool pressure = task == "pressure";
        const bool derivative = pressure || task == "delta";
        const double volume = density ? 1. : coordinate;
        const double rho = extensive ? total / volume : (pressure ? 1. / coordinate : coordinate);
        const size_t count = x.size();
        const AmountDirection direction(seed, x, total);
        const double drho = extensive ? direction.amount / volume : 0.;
        const auto& dx = direction.fractions;
        const auto change = [&](const Vector& gradient) {
            return compensated_dot(gradient.begin(), gradient.end(), dx.begin());
        };

        // Kunz & Wagner (2012), Eqs. (11), (16)-(17). Neumann et al.
        // (2023), Eqs. (4)-(6). Apply each pair to dx as it is visited.
        CompositionCurvature dvr(count, &dx), dtr(count, &dx), weights(count, &dx);
        const Reduction vr(x, rhoc, volume_pair, bv, gv, true, true, &dvr);
        const Reduction tr(x, tc, tc_pair, bt, gt, false, true, &dtr);
        const double delta = rho * vr.value, tau = tr.value / temperature;
        const double ddelta = drho * vr.value + rho * change(vr.dx);
        const double dtau = change(tr.dx) / temperature;

        // Kunz & Wagner (2012), Eq. (10). Neumann et al. (2023), Eqs. (3)
        // and (8). W is the explicit gradient of f at fixed delta and tau,
        // where f is alpha^r or its delta derivative. Only W and the mixed
        // slopes are needed from the forward pass. Stream the pair terms.
        WeightSlopes fresh(saved ? 0 : count);
        Vector explicit_dx(saved ? 0 : count);
        Jet a;
        if (saved) {
            a = saved->jet;
            residual.pair_curvature(count, delta, tau, derivative, weights);
        } else {
            a = derivative
                    ? residual.evaluate<3>(x, delta, tau, &explicit_dx, true, &fresh, &weights)
                    : residual.evaluate<2>(x, delta, tau, &explicit_dx, false, &fresh, &weights);
        }
        const auto& mixed = saved ? saved->mixed : fresh;
        const double fd = derivative ? a.dd : a.delta, ft = derivative ? a.dt : a.tau;
        const double fdd = derivative ? a.ddd : a.dd, fdt = derivative ? a.ddt : a.dt;
        const double ftt = derivative ? a.dtt : a.tt;
        const double dfd = fdd * ddelta + fdt * dtau + change(mixed.delta);
        const double dft = fdt * ddelta + ftt * dtau + change(mixed.tau);

        // g = W + rho f_delta grad(vr) + f_tau grad(Tr)/T.
        // The weights buffer initially contains (dW/dx) dx at fixed
        // reduced coordinates. Its last use is the full change of g.
        auto& dg = weights.entries;
        for (size_t i = 0; i < count; ++i) {
            dg[i] += mixed.delta[i] * ddelta + mixed.tau[i] * dtau +
                     (drho * fd + rho * dfd) * vr.dx[i] + rho * fd * dvr.entries[i] +
                     (dft * tr.dx[i] + ft * dtr.entries[i]) / temperature;
        }
        if (extensive) {
            // Kunz & Wagner (2012), Table B3. For mu_i/(RT) =
            // f + delta f_delta + g_i - x.g, the composition part of
            // df cancels g.dx. Only the change in g remains.
            const double mean = compensated_dot(dg.begin(), dg.end(), x.begin());
            const double common = (vr.value * drho + ddelta) * fd + delta * dfd;
            const double factor = density ? *gas * temperature : 1.;
            for (size_t i = 0; i < count; ++i)
                result[i] = scale * (factor * (common + (dg[i] - mean)));
            return;
        }

        // For an intensive result differentiate (g - x.g)/N at fixed
        // molar density. Pressure also differentiates delta f, Eq. (18)
        // of Kunz & Wagner (2012) and Eq. (11) of Neumann et al. (2023).
        const Vector& w = saved ? saved->explicit_dx : explicit_dx;
        const double df = fd * ddelta + ft * dtau + change(w);
        Vector g(count);
        for (size_t i = 0; i < count; ++i) {
            g[i] = w[i] + rho * fd * vr.dx[i] + ft * tr.dx[i] / temperature;
            if (pressure) {
                dg[i] = delta * dg[i] + ddelta * g[i] +
                        rho * (df * vr.dx[i] + a.delta * dvr.entries[i]);
                g[i] = delta * g[i] + rho * a.delta * vr.dx[i];
            }
        }
        const double mean = compensated_dot(g.begin(), g.end(), x.begin());
        const double dmean = compensated_dot(dg.begin(), dg.end(), x.begin()) + change(g);
        const double factor = pressure ? *gas * temperature * rho : 1.;
        for (size_t i = 0; i < count; ++i)
            result[i] =
                scale *
                (factor * ((dg[i] - dmean) - (g[i] - mean) * (direction.amount / total)) / total);
    }

    Vector curvature(const std::string& task, double temperature, double coordinate,
                     const Vector& x, double total, bool active_amounts,
                     const Vector* vector = nullptr, const ResidualSlopes* saved = nullptr,
                     Vector* gradient = nullptr) const {
        if (vector && task == "psir_hessian")
            return amount_product(task, temperature, coordinate, x, total, *vector);
        const Direction direction(vector, x, total);
        const bool pressure = task == "pressure" || task == "pressure_hessian";
        const bool density_energy = task == "psir";
        const bool extensive = task == "extensive" || task == "psir_hessian" || density_energy;
        const bool derivative = pressure || task == "delta";
        const size_t count = active_amounts ? x.size() : 0, size = count + 2;
        Differential amount(total, size, vector);
        std::fill(amount.gradient.begin() + 2, amount.gradient.end(), 1.);
        // The original pressure method accepts molar volume. The full
        // pressure Hessian takes density, avoiding an inverse on both sides.
        auto rho =
            Differential::coordinate(coordinate, size, 1, task == "pressure" || extensive, vector);
        if (density_energy) {
            rho = amount;
        } else if (extensive) {
            rho = amount * rho;
        }
        // Kunz & Wagner (2012), Eqs. (11), (16)-(17). Neumann et al. (2023),
        // Eqs. (4)-(6). The two reductions depend on normalized composition.
        const auto delta = rho * reducing(x, total, count, true, direction);
        const auto tr = reducing(x, total, count, false, direction);
        auto tau = Differential::coordinate(temperature, size, 0, true, vector) * tr;
        tau.value = tr.value / temperature;
        CompositionCurvature second(count, vector ? &direction.fractions : nullptr);
        WeightSlopes weights = saved ? saved->mixed : WeightSlopes(count);
        Vector dx = saved ? saved->explicit_dx : Vector(count);
        Jet a;
        if (saved) {
            a = saved->jet;
            residual.pair_curvature(count, delta.value, tau.value, derivative, second);
        } else {
            auto* slopes = count ? &dx : nullptr;
            auto* mixed = count ? &weights : nullptr;
            a = derivative
                    ? residual.evaluate<3>(x, delta.value, tau.value, slopes, true, mixed, &second)
                    : residual.evaluate<2>(x, delta.value, tau.value, slopes, false, mixed,
                                           &second);
        }
        auto result =
            compose_residual(a, derivative, delta, tau, dx, weights, second, x, total, direction);
        if (extensive) {
            result = amount * result;
            if (density_energy) {
                auto rt = Differential::coordinate(temperature, size, 0, false, vector);
                rt.value *= *gas;
                rt.gradient[0] = *gas;
                result = rt * result;
            } else if (task == "psir_hessian") {
                // V = 1 m³, n_i = rho_i V. Convert the mole block of
                // A^r/(RT) to derivatives of A^r/V at constant T.
                Vector block(count * count);
                for (size_t i = 0; i < count; ++i) {
                    for (size_t j = 0; j < count; ++j) {
                        block[i * count + j] = *gas * temperature * result.second(i + 2, j + 2);
                    }
                }
                return block;
            }
        } else if (pressure) {
            // Kunz & Wagner (2012), Eq. (18). Neumann et al. (2023), Eq. (11).
            // Cancel the terms in alpha_dt analytically in P_TT.
            auto z = delta * result;
            z.value += 1.;
            auto rt = Differential::coordinate(temperature, size, 0, false, vector);
            rt.value *= *gas;
            rt.gradient[0] = *gas;
            result = rt * rho * z;
            const double ptt =
                *gas * rho.value / temperature * delta.value * tau.value * tau.value * a.dtt;
            if (!vector) {
                result.second(0, 0) = ptt;
            } else {
                // Differentiate P_T = R rho [1 + delta (a_d - tau a_dt)].
                // Remove the temperature component from d tau before
                // evaluating the remaining composition terms.
                const double d = delta.value, t = tau.value;
                const double change = a.delta - t * a.dt;
                const double explicit_change = direction.composition_slope(dx, 0) -
                                               t * direction.composition_slope(weights.tau, 0);
                const double change_tr = tr.slope(0) / temperature;
                const double dchange =
                    (a.dd - t * a.ddt) * delta.slope(0) - t * a.dtt * change_tr + explicit_change;
                result.second(0, 0) = ptt * (*vector)[0] +
                                      *gas * (rho.slope(0) * (1 + d * change) +
                                              rho.value * (delta.slope(0) * change + d * dchange));
            }
        }
        // The implicit equilibrium residuals use both orders at the same root.
        if (gradient)
            *gradient = std::move(result.gradient);
        return std::move(result.hessian);
    }
};
} // namespace helmholtz
