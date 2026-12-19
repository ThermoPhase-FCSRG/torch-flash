#pragma once

#include "jet.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace helmholtz {

struct GaoB {
    double n, d, t, eta, epsilon, beta, gamma, b;

    template <int order = 2> Jet evaluate(double delta, double tau) const {
        if (n == 0.0) {
            return {};
        }
        // Gao et al. (2023), Eq. (29), Tables 5 and 8, terms 19-20.
        // The coefficient table stored by torch-flash already includes the
        // minus sign on eta in the density part of the exponent.
        const double x = delta - epsilon;
        const double y = tau - gamma;
        const double inverse = 1.0 / (beta * (y * y) + b);
        const double exponent = d * std::log(delta) + t * std::log(tau) + eta * (x * x) + inverse;
        Jet result;
        result.value = n * std::exp(exponent);
        if constexpr (order == 0) {
            return result;
        }

        // The exponent separates in delta and tau, so its mixed partial vanishes.
        const double gaussian_d = 2.0 * eta * x;
        const double ld = d / delta + gaussian_d;
        const double lt = t / tau - 2.0 * beta * y * inverse * inverse;
        result.delta = result.value * ld;
        result.tau = result.value * lt;
        if constexpr (order == 1) {
            return result;
        }
        // Combine the 1/delta² terms before evaluation. They cancel for d = 1.
        const double curvature =
            d * (d - 1.0) / delta / delta + gaussian_d * (2.0 * d / delta + gaussian_d) + 2.0 * eta;
        const double ltt = -t / (tau * tau) +
                           2.0 * beta * inverse * inverse * (4.0 * beta * y * y * inverse - 1.0);
        result.dd = result.value * curvature;
        result.dt = result.delta * lt;
        result.tt = result.value * (lt * lt + ltt);
        if constexpr (order > 2) {
            result.ddd = result.value * density_third_ratio(delta, d, gaussian_d, 2 * eta, 0);
            result.ddt = result.dd * lt;
            result.dtt = result.delta * (lt * lt + ltt);
            // Third log derivative of tau^t exp(1/(beta*y² + b)).
            const double lttt = 2 * t / (tau * tau * tau) + 24 * beta * beta * y * inverse *
                                                                inverse * inverse *
                                                                (1 - 2 * beta * y * y * inverse);
            result.ttt = result.value * (lt * lt * lt + 3 * lt * ltt + lttt);
        }
        return result;
    }
};

struct NonAnalytic {
    double n, capital_a, capital_b, capital_c, capital_d, a, b, beta;

    template <int order = 2> Jet evaluate(double delta, double tau) const {
        if (n == 0.0) {
            return {};
        }
        // Span and Wagner (1996), Eq. (6.5), Table 31, terms 40-42 (CO2).
        // Wagner and Pruss (2002), Eq. (6.6), Tables 6.2 and 6.5, terms 55-56 (water).
        constexpr double tiny = std::numeric_limits<double>::min();
        const double x = delta - 1.0;
        const double y = tau - 1.0;
        const double squared = std::max(x * x, tiny);
        // The density derivatives of the clamped square vanish on its flat part.
        const double active = x * x > tiny ? 1.0 : 0.0;
        const double theta_power = 0.5 / beta;
        const double theta_term = capital_a * std::pow(squared, theta_power);
        const double theta = theta_term - y;
        const double radial = capital_b * std::pow(squared, a);
        const double distance = theta * theta + radial;
        const double weight = n * std::exp(-capital_c * squared - capital_d * (y * y));
        const double power = std::pow(distance, b);
        Jet result;
        result.value = weight * delta * power;
        if constexpr (order == 0) {
            return result;
        }
        if (distance < tiny) {
            // Match the protected pressure derivative at the critical point.
            // The temperature curvature is singular. Leave it visible to callers.
            const double undefined = std::numeric_limits<double>::quiet_NaN();
            result.delta = weight * std::pow(tiny, b);
            result.tau = undefined;
            if constexpr (order > 1) {
                result.tt = undefined;
            }
            if constexpr (order > 2) {
                result.dtt = result.ttt = undefined;
            }
            return result;
        }

        // For a density power c*(x²)^p its second derivative is
        // 2p(2p-1) times the power divided by x² outside the clamp.
        const double theta_scale = active * 2.0 * theta_power * theta_term / squared;
        const double radial_scale = active * 2.0 * a * radial / squared;
        const double theta_d = theta_scale * x;
        const double distance_d = 2.0 * theta * theta_d + radial_scale * x;
        const double distance_t = -2.0 * theta;

        // Apply the chain rule to the critical factor Delta^b.
        const double first = b * power / distance;
        const double power_d = first * distance_d;
        const double power_t = first * distance_t;

        // Differentiate n*Psi*Delta^b, then apply the remaining factor delta.
        const double ld = -2.0 * capital_c * active * x;
        const double lt = -2.0 * capital_d * y;
        const double d = ld * power + power_d;
        const double t = lt * power + power_t;
        result.delta = weight * (power + delta * d);
        result.tau = weight * delta * t;
        if constexpr (order == 1) {
            return result;
        }

        const double theta_dd = theta_scale * (2.0 * theta_power - 1.0);
        const double radial_dd = radial_scale * (2.0 * a - 1.0);
        const double distance_dd = 2.0 * (theta_d * theta_d + theta * theta_dd) + radial_dd;
        const double second = (b - 1.0) * first / distance;
        const double power_dd = first * distance_dd + second * distance_d * distance_d;
        const double power_dt = -2.0 * first * theta_d + second * distance_d * distance_t;
        const double power_tt = 2.0 * first + second * distance_t * distance_t;
        const double psi_dd = ld * ld - 2.0 * capital_c * active;
        const double psi_tt = lt * lt - 2.0 * capital_d;
        const double dd = psi_dd * power + 2.0 * ld * power_d + power_dd;
        const double dt = ld * t + lt * power_d + power_dt;
        const double tt = psi_tt * power + 2.0 * lt * power_t + power_tt;
        result.dd = weight * (2.0 * d + delta * dd);
        result.dt = weight * (t + delta * dt);
        result.tt = weight * delta * tt;
        if constexpr (order > 2) {
            // Differentiate Delta = theta² + B*(x²)^a once more. Since
            // theta_tau = -1, Delta_ddt = -2 theta_dd and Delta_dtt = 0.
            const double theta_ddd = theta_dd * (2 * theta_power - 2) * x / squared;
            const double radial_ddd = radial_dd * (2 * a - 2) * x / squared;
            const double distance_ddd =
                2 * (3 * theta_d * theta_dd + theta * theta_ddd) + radial_ddd;
            const double distance_dt = -2 * theta_d;
            const double third_d = (b - 2) * second * (distance_d / distance);
            const double power_ddd = first * distance_ddd + 3 * second * distance_d * distance_dd +
                                     third_d * distance_d * distance_d;
            const double power_ddt =
                -2 * first * theta_dd +
                second * (distance_dd * distance_t + 2 * distance_d * distance_dt) +
                third_d * distance_d * distance_t;
            const double power_dtt = 2 * second * (distance_d + distance_dt * distance_t) +
                                     third_d * distance_t * distance_t;

            // Psi separates in delta and tau. Reuse the second derivatives
            // of Psi*Delta^b in the two mixed product rules.
            const double psi_ddd = ld * (ld * ld - 6 * capital_c * active);
            const double ddd =
                psi_ddd * power + 3 * psi_dd * power_d + 3 * ld * power_dd + power_ddd;
            const double ddt = lt * dd + psi_dd * power_t + 2 * ld * power_dt + power_ddt;
            const double dtt = ld * tt + psi_tt * power_d + 2 * lt * power_dt + power_dtt;
            result.ddd = weight * (3 * dd + delta * ddd);
            result.ddt = weight * (2 * dt + delta * ddt);
            result.dtt = weight * (tt + delta * dtt);
            // Delta_tt = 2, Delta_ttt = 0 for the temperature factor.
            const double power_ttt =
                second * distance_t * (6 + (b - 2) * distance_t * distance_t / distance);
            const double psi_ttt = lt * (lt * lt - 6 * capital_d);
            result.ttt = weight * delta *
                         (psi_ttt * power + 3 * (psi_tt * power_t + lt * power_tt) + power_ttt);
        }
        return result;
    }
};

} // namespace helmholtz
