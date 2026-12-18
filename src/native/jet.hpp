#pragma once

namespace helmholtz {
// Contribution to the dimensionless residual Helmholtz energy and its
// unscaled derivatives with respect to reduced density and inverse temperature.
struct Jet {
    double value = 0, delta = 0, tau = 0, dd = 0, dt = 0, tt = 0;
    // Pressure and alpha_delta each differentiate alpha once in density.
    // Their Hessians need these three third derivatives, but never alpha_ttt.
    double ddd = 0, ddt = 0, dtt = 0;
};

// For F = delta^d exp(g), return F'''/F. Differentiate the power separately
// so terms in 1/delta^3 cancel exactly for d = 0, 1 or 2 in dilute states.
inline double density_third_ratio(double delta, double d, double g_d, double g_dd, double g_ddd) {
    const double power_d = d / delta;
    const double power_dd = d * (d - 1) / delta / delta;
    const double power_ddd = power_dd * (d - 2) / delta;
    return power_ddd + 3 * power_dd * g_d + (3 * power_d + g_d) * g_d * g_d +
           3 * (power_d + g_d) * g_dd + g_ddd;
}
} // namespace helmholtz
