#pragma once

#include "helmholtz_hessian.hpp"

namespace helmholtz {

// Two directional derivatives and their mixed derivative. The uv input
// may itself be nonzero, for example when a direction depends on density.
// Product and quotient rules need no derivative arrays indexed by species.
struct Mixed {
    double value, u, v, uv;

    Mixed(double value = 0, double u = 0, double v = 0, double uv = 0)
        : value(value), u(u), v(v), uv(uv) {}

    Mixed& operator+=(const Mixed& other) {
        value += other.value;
        u += other.u;
        v += other.v;
        uv += other.uv;
        return *this;
    }
};

inline double primal(const Mixed& x) {
    return x.value;
}
inline Mixed operator+(Mixed x, const Mixed& y) {
    return x += y;
}
inline Mixed operator-(const Mixed& x, const Mixed& y) {
    return {x.value - y.value, x.u - y.u, x.v - y.v, x.uv - y.uv};
}
inline Mixed operator*(const Mixed& x, const Mixed& y) {
    return {x.value * y.value, x.u * y.value + x.value * y.u, x.v * y.value + x.value * y.v,
            x.uv * y.value + x.u * y.v + x.v * y.u + x.value * y.uv};
}
inline Mixed operator/(const Mixed& x, const Mixed& y) {
    // Differentiate x = quotient * y to avoid high powers of a small y.
    const double q = x.value / y.value;
    const double u = (x.u - q * y.u) / y.value, v = (x.v - q * y.v) / y.value;
    return {q, u, v, (x.uv - u * y.v - v * y.u - q * y.uv) / y.value};
}

// Compose a function of (delta,tau) with both directions. The same
// chain rule lifts alpha, alpha_delta and alpha_tau from the existing jets.
inline Mixed compose(const Mixed& d, const Mixed& t, double value, double fd, double ft, double fdd,
                     double fdt, double ftt) {
    return {value, fd * d.u + ft * t.u, fd * d.v + ft * t.v,
            fd * d.uv + ft * t.uv + fdd * d.u * d.v + fdt * (d.u * t.v + d.v * t.u) +
                ftt * t.u * t.v};
}

// The pair term in Kunz and Wagner (2012), Eqs. (16)-(17), is homogeneous
// of degree two. Its third derivative is proportional to the tensor cube
// of (v,-u). Contract before division so radial perturbations cancel even
// for two traces. Differentiating 1/denom first would form 1/denom³.
inline double pair_contraction(const Mixed& xi, const Mixed& xj, double u, double v, double change,
                               double b2, double denom) {
    const double first = v * xi.u - u * xj.u, second = v * xi.v - u * xj.v;
    return 3 * change * b2 * first * second / denom;
}

using Directions = std::vector<Mixed>;

struct EnergyGradient {
    Mixed energy, temperature;
    Directions mu;
};

// Psi = RT rho alpha^r. Propagate only the requested directions through
// its physical gradient (Psi_T, mu^r). Work is O(C²) and storage O(C).
inline EnergyGradient energy_gradient(const HelmholtzTables& tables, Mixed temperature,
                                      const Directions& concentrations) {
    const size_t n = concentrations.size();
    Mixed rho;
    for (const auto& c : concentrations)
        rho += c;
    Directions x(n);
    for (size_t i = 0; i < n; ++i)
        x[i] = concentrations[i] / rho;
    // Kunz and Wagner (2012), Eqs. (11), (16)-(17). Neumann et al.
    // (2023), Eqs. (4)-(6). Both reducing functions depend on x.
    const ReducingFunction<Mixed> tr(x, tables.tc, tables.tc_pair, tables.bt, tables.gt, false,
                                     true);
    const ReducingFunction<Mixed> vr(x, tables.rhoc, tables.volume_pair, tables.bv, tables.gv, true,
                                     true);
    const Mixed d = rho * vr.value, t = tr.value / temperature;
    Mixed alpha, ad, at;
    Directions dx(n);
    const auto add_term = [&](const Jet& a, Mixed weight) {
        const Mixed value = compose(d, t, a.value, a.delta, a.tau, a.dd, a.dt, a.tt);
        alpha += weight * value;
        ad += weight * compose(d, t, a.delta, a.dd, a.dt, a.ddd, a.ddt, a.dtt);
        at += weight * compose(d, t, a.tau, a.dt, a.tt, a.ddt, a.dtt, a.ttt);
        return value;
    };
    // Kunz and Wagner (2012), Eq. (10). Neumann et al. (2023), Eqs. (3),(8).
    // The explicit derivatives of x_i and x_i x_j account for the term
    // weights. Never store an array of pair derivatives.
    const auto& residual = tables.residual;
    ReducedPowers powers(d.value, t.value);
    for (size_t i = 0; i < n; ++i) {
        const Jet pure = residual.component<3>(i, d.value, t.value, powers);
        dx[i] = add_term(pure, x[i]);
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const size_t k = i * n + j;
            const double scale = residual.scale[k];
            if (scale == 0)
                continue;
            const Jet pair = residual.departure.evaluate<3>(k, d.value, t.value, powers);
            const Mixed value = scale * add_term(pair, x[i] * x[j] * scale);
            dx[i] += x[j] * value;
            dx[j] += x[i] * value;
        }
    }
    // Kunz and Wagner (2012), Table B3. Project fraction partials onto
    // independent component densities, including the change in rho.
    Mixed mean;
    for (size_t i = 0; i < n; ++i) {
        dx[i] += rho * ad * vr.dx[i] + at * tr.dx[i] / temperature;
        mean += x[i] * dx[i];
    }
    const Mixed rt = *tables.gas * temperature;
    for (auto& part : dx)
        part = rt * (alpha + d * ad + (part - mean));
    return {rt * rho * alpha, *tables.gas * rho * (alpha - t * at), std::move(dx)};
}

struct PropertyAdjoints {
    double temperature = 0, coordinate = 0;
    Vector amounts, direction;
    explicit PropertyAdjoints(size_t count) : amounts(count) {}
};

// For w^T H d, the d derivative is H w. The T and c derivatives are
// D_d D_w of the two parts of the energy gradient (Schwarz symmetry).
inline PropertyAdjoints product_pullback(const HelmholtzTables& tables, double t, const Vector& c,
                                         const Vector& d, const Vector& w) {
    Directions points(c.size());
    for (size_t i = 0; i < c.size(); ++i)
        points[i] = {c[i], d[i], w[i]};
    const auto gradient = energy_gradient(tables, t, points);
    PropertyAdjoints result(c.size());
    result.temperature = gradient.temperature.uv;
    result.direction.resize(c.size());
    for (size_t i = 0; i < c.size(); ++i) {
        result.amounts[i] = gradient.mu[i].uv;
        result.direction[i] = gradient.mu[i].v;
    }
    return result;
}

// For mu(T, n/V), project H w onto the independent volume and amount axes.
// The reduced chemical potentials also differentiate the divisor RT.
inline PropertyAdjoints potential_pullback(const HelmholtzTables& tables, double t, double volume,
                                           const Vector& n, const Vector& w, bool reduced) {
    Directions c(n.size());
    for (size_t i = 0; i < n.size(); ++i)
        c[i] = {n[i] / volume, w[i]};
    const auto gradient = energy_gradient(tables, t, c);
    const double divisor = reduced ? *tables.gas * t : 1.;
    PropertyAdjoints result(n.size());
    result.temperature = gradient.temperature.u / divisor;
    for (size_t i = 0; i < n.size(); ++i) {
        result.amounts[i] = gradient.mu[i].u / (volume * divisor);
        result.coordinate -= c[i].value * result.amounts[i];
        if (reduced)
            result.temperature -= w[i] * gradient.mu[i].value / (t * divisor);
    }
    return result;
}

struct PropertyWeights {
    double energy, pressure, dp_dt, dp_drho;
    Vector mu;
};

// P = RT rho + c.mu - Psi (Kunz and Wagner, 2012, Eq. (18) and Table B3).
// For G = grad Psi, the residual pressure gradient is D_(0,c) G - (Psi_T,0).
// Differentiate it once along (w_T,w_rho x) for the two pressure slopes.
// Seed the mixed input with the change of c in that direction plus the
// pressure and potential weights. This combines all fields in one pass.
inline PropertyAdjoints properties_pullback(const HelmholtzTables& tables, double t,
                                            const Vector& c, const PropertyWeights& w,
                                            bool fixed_density = false) {
    const double rho = mole_total(c), fraction = w.dp_drho / rho;
    Directions points(c.size());
    for (size_t i = 0; i < c.size(); ++i) {
        const double shift = fraction * c[i];
        points[i] = {c[i], c[i], shift, w.mu[i] + w.pressure * c[i] + shift};
    }
    const auto gradient = energy_gradient(tables, {t, 0, w.dp_dt}, points);
    const auto& gt = gradient.temperature;
    const double gas = *tables.gas;
    // The ideal pressure is independent of composition at fixed density.
    const double ideal = gas * (t * w.pressure + w.dp_dt);
    PropertyAdjoints result(c.size());
    result.temperature =
        w.energy * gt.value + w.pressure * (gas * rho - gt.value) + gas * w.dp_drho + gt.uv - gt.v;
    // When varying c at fixed rho derivative weights, x=c/rho also
    // changes. Apply its Jacobian to the pressure gradient H c.
    double mean = 0;
    for (size_t i = 0; i < c.size(); ++i)
        mean += c[i] * gradient.mu[i].u / rho;
    for (size_t i = 0; i < c.size(); ++i) {
        const auto& mu = gradient.mu[i];
        result.amounts[i] =
            w.energy * mu.value + (fixed_density ? 0. : ideal) + mu.uv + fraction * (mu.u - mean);
    }
    return result;
}

// Convert concentration adjoints to independent (rho, n) adjoints
// where c_i = rho*n_i/N. This projection also applies to P_T and P_rho.
inline void project_concentration_gradient(PropertyAdjoints& result, double rho,
                                           const Vector& amounts) {
    const double total = mole_total(amounts);
    // Accumulate differences from the major species. In a dilute mixture
    // its own projected derivative may be orders smaller than the mean.
    const auto major = std::max_element(amounts.begin(), amounts.end()) - amounts.begin();
    const double anchor = result.amounts[major];
    for (auto& g : result.amounts)
        g -= anchor;
    const double shift =
        compensated_dot(result.amounts.begin(), result.amounts.end(), amounts.begin()) / total;
    result.coordinate = anchor + shift;
    for (auto& g : result.amounts)
        g = (g - shift) * rho / total;
}

// alpha = Psi / (RT rho). A direction in T and rho suffices to contract
// the derivatives of all three fields (alpha, alpha_T, alpha_rho).
inline PropertyAdjoints alpha_pullback(const HelmholtzTables& tables, double t, double rho,
                                       const Vector& amounts, double value, double dt,
                                       double drho) {
    const double total = mole_total(amounts);
    Directions c(amounts.size());
    for (size_t i = 0; i < c.size(); ++i)
        c[i] = {rho * amounts[i] / total, drho * amounts[i] / total};
    const Mixed temperature(t, dt), density(rho, drho);
    const auto gradient = energy_gradient(tables, temperature, c);
    const Mixed scale = *tables.gas * temperature * density;
    const Mixed alpha = gradient.energy / scale;
    const Mixed gt = gradient.temperature / scale - alpha / temperature;
    Mixed gr;
    for (size_t i = 0; i < c.size(); ++i)
        gr += gradient.mu[i] * (amounts[i] / total);
    PropertyAdjoints result(c.size());
    const Mixed slope = gr / scale - alpha / density;
    result.temperature = value * gt.value + gt.u;
    result.coordinate = value * slope.value + slope.u;
    for (size_t i = 0; i < c.size(); ++i) {
        const Mixed gx = (gradient.mu[i] - gr) / (*tables.gas * temperature * total);
        result.amounts[i] = value * gx.value + gx.u;
    }
    return result;
}

} // namespace helmholtz
