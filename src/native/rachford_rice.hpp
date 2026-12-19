// Shared positive-composition bracket for two-phase material balances.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace material_balance {
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

struct Root {
    double vapor;
    int evaluations; // Zero tells the caller to use the tensor or extended solver.
};

// Rachford & Rice (1952), Eq. (6), doi:10.2118/952327-G.
// F(V) = sum z_i t_i, t_i = (K_i - 1)/(1 + V (K_i - 1)), F'(V) = -sum z_i t_i^2.
// The poles, not [0,1], bound V. Negative flashes are admissible here.
inline Root solve(const double* feed, const double* k, py::ssize_t size, double tolerance,
                  int limit, const double* initial = nullptr, bool polish = false) {
    auto [smallest, largest] = std::minmax_element(k, k + size);
    if (!(*smallest < 1. && *largest > 1.)) {
        return {};
    }
    const double left_pole = 1. / (1. - *largest), right_pole = 1. / (1. - *smallest);
    double lower = left_pole, upper = right_pole;
    double vapor = initial ? std::clamp(*initial, 0., 1.) : (lower + upper) / 2.;
    // Clearing the two denominators of Eq. (6) gives the binary root.
    // At a rounded pole keep the midpoint, as in the tensor iteration.
    const bool binary = !initial && size == 2 && !polish;
    if (binary) {
        const double estimate = -(feed[1] / (k[0] - 1.) + feed[0] / (k[1] - 1.));
        if (lower < estimate && estimate < upper) {
            vapor = estimate;
        }
    }
    for (int count = 0; count < limit; ++count) {
        double residual = 0., magnitude = 0.;
        for (py::ssize_t i = 0; i < size; ++i) {
            const double delta = k[i] - 1.;
            const double ratio = delta / (1. + vapor * delta);
            residual += feed[i] * ratio;
            // Keep the operation order of the cubic and tensor reference paths.
            magnitude += initial ? feed[i] * ratio * ratio : feed[i] * (ratio * ratio);
        }
        if (std::abs(residual) <= tolerance) {
            return {vapor, count + 1};
        }
        if (residual > 0.) {
            lower = vapor;
        } else if (residual < 0.) {
            upper = vapor;
        }
        const double proposal = vapor + residual / magnitude;
        const double next = lower < proposal && proposal < upper ? proposal : (lower + upper) / 2.;
        // A rounded step can stagnate before the residual reaches tolerance.
        // Only the compensated solver may use this as a starting point.
        if (polish && (vapor == proposal || vapor == next)) {
            return {vapor, count + 1};
        }
        // A final bisection can round onto a pole for a trace species.
        // Preserve the last interior iterate and report its actual residual.
        if (!binary || (left_pole < next && next < right_pole)) {
            vapor = next;
        }
    }
    // The binary caller checks the residual once more after the final update.
    return binary ? Root{vapor, limit} : Root{};
}

inline bool matching_shapes(const Array& feed, const Array& k) {
    return feed.ndim() > 0 && feed.ndim() == k.ndim() &&
           std::equal(feed.shape(), feed.shape() + feed.ndim(), k.shape());
}

// Fuse normalization, search and both phase compositions for binary CPU
// tensors without gradients. Defer invalid inputs to the public validator,
// including small negative amounts that require its roundoff clipping rule.
inline py::object binary_split(const Array& feed, const Array& k, double tolerance, int limit) {
    if (!matching_shapes(feed, k) || feed.shape(feed.ndim() - 1) != 2 || limit < 1) {
        return py::none();
    }
    std::vector<py::ssize_t> shape(feed.shape(), feed.shape() + feed.ndim());
    Array x(shape), y(shape);
    shape.pop_back();
    Array vapor(shape), liquid(shape), residual(shape);
    py::array_t<bool> converged(shape);
    int iterations = 1;
    for (py::ssize_t row = 0; row < vapor.size(); ++row) {
        const auto* amounts = feed.data() + 2 * row;
        const auto* ratios = k.data() + 2 * row;
        const double total = amounts[0] + amounts[1];
        if (!(amounts[0] >= 0. && amounts[1] >= 0. && total > 0. && std::isfinite(total)) ||
            !(ratios[0] > 0. && ratios[1] > 0. && std::isfinite(ratios[0]) &&
              std::isfinite(ratios[1]))) {
            return py::none();
        }
        const double z[] = {amounts[0] / total, amounts[1] / total};
        const auto root = solve(z, ratios, 2, tolerance, limit);
        if (!root.evaluations) {
            return py::none();
        }
        iterations = std::max(iterations, root.evaluations);
        vapor.mutable_data()[row] = root.vapor;
        liquid.mutable_data()[row] = 1. - root.vapor;
        double balance = 0.;
        for (int i = 0; i < 2; ++i) {
            const double delta = ratios[i] - 1.;
            const double d = 1. + root.vapor * delta;
            const double xi = z[i] / d;
            x.mutable_data()[2 * row + i] = xi;
            y.mutable_data()[2 * row + i] = ratios[i] * xi;
            balance += z[i] * (delta / d);
        }
        residual.mutable_data()[row] = balance;
        converged.mutable_data()[row] = std::abs(balance) <= tolerance;
    }
    return py::make_tuple(vapor, liquid, x, y, converged, residual, iterations);
}

// PyTorch checks the residual in its own reduction order. A missing root
// fails that check, so only the corresponding row needs another search.
inline py::object fractions(const Array& feed, const Array& k, double tolerance, int limit) {
    if (!matching_shapes(feed, k)) {
        return py::none();
    }
    const auto n = feed.shape(feed.ndim() - 1);
    if (n < 3 || limit < 1) {
        return py::none();
    }
    std::vector<py::ssize_t> shape(feed.shape(), feed.shape() + feed.ndim() - 1);
    Array vapor(shape);
    int iterations = 1;
    for (py::ssize_t row = 0; row < vapor.size(); ++row) {
        const auto root = solve(feed.data() + row * n, k.data() + row * n, n, tolerance, limit);
        vapor.mutable_data()[row] = root.evaluations ? root.vapor
                                                     : std::numeric_limits<double>::quiet_NaN();
        iterations = std::max(iterations, root.evaluations);
    }
    return py::make_tuple(vapor, iterations);
}

// Error-free addition in round-to-nearest arithmetic. Ogita, Rump & Oishi
// (2005), Accurate Sum and Dot Product, Algorithm 3.1 (TwoSum).
struct Sum {
    double value, error;
};

inline Sum two_sum(double a, double b) {
    const double value = a + b;
    const double from_b = value - a;
    return {value, (a - (value - from_b)) + (b - from_b)};
}

// Keep the rounding error in D_i = 1 + V (K_i - 1). Close to a pole,
// a rounded K_i - 1 or a rounded V alone can spoil the phase balances.
inline Sum denominator(double vapor, Sum delta) {
    const double product = vapor * delta.value;
    const auto d = two_sum(1., product);
    const double error = std::fma(vapor, delta.value, -product) + vapor * delta.error;
    return two_sum(d.value, d.error + error);
}

// One compensated Newton correction of Rachford & Rice (1952), Eq. (6).
// Keep the correction separate when evaluating both fractions and compositions.
// A nonlocal correction or an unresolved denominator needs the extended solver.
inline py::object precise_split(const Array& feed, const Array& k) {
    const auto n = feed.size();
    if (feed.ndim() != 1 || k.ndim() != 1 || n < 2 || k.size() != n) {
        return py::none();
    }
    const auto* z = feed.data();
    const auto* ratios = k.data();
    constexpr double eps = std::numeric_limits<double>::epsilon();
    // An absolute residual alone cannot locate the root when all K approach one.
    const auto root = solve(z, ratios, n, 0., 100, nullptr, true);
    if (!root.evaluations) {
        return py::none();
    }

    double residual = 0., error = 0., magnitude = 0., largest_term = 0.;
    for (py::ssize_t i = 0; i < n; ++i) {
        const auto delta = two_sum(ratios[i], -1.);
        const auto d = denominator(root.vapor, delta);
        if (!(z[i] > 0. && d.value > 0.)) {
            return py::none();
        }
        const double term = delta.value / d.value;
        const double remainder = std::fma(-term, d.value, delta.value)
                               + (delta.error - term * d.error);
        const double contribution = z[i] * term;
        const auto next = two_sum(residual, contribution);
        residual = next.value;
        error += next.error + std::fma(z[i], term, -contribution) + z[i] * (remainder / d.value);
        magnitude += z[i] * term * term;
        largest_term = std::max(largest_term, std::abs(term));
    }
    const double correction = (residual + error) / magnitude;
    // |correction * t_i| is the relative change of D_i. Its square
    // bounds the scale of the omitted second-order term in the update.
    const double relative_step = correction * largest_term;
    if (!(relative_step * relative_step < eps / 4.) || !std::isfinite(magnitude)) {
        return py::none();
    }
    const double vapor = root.vapor + correction;
    const auto [smallest, largest] = std::minmax_element(ratios, ratios + n);
    if (!(1. / (1. - *largest) < vapor && vapor < 1. / (1. - *smallest))) {
        return py::none();
    }
    const auto complement = two_sum(1., -root.vapor);
    const double liquid = complement.value + (complement.error - correction);
    // Near K = 1 a small relative change in D can still move V substantially.
    // F'' / (2 |F'|) is a weighted mean of the terms t_i. Bound the leading
    // Newton error in units of the smaller fraction as well as in D.
    const double smaller = std::min(std::abs(vapor), std::abs(liquid));
    if (std::abs(correction * relative_step) > (eps / 4.) * smaller) {
        return py::none();
    }
    Array x(n), y(n);
    for (py::ssize_t i = 0; i < n; ++i) {
        const auto delta = two_sum(ratios[i], -1.);
        const auto d = denominator(root.vapor, delta);
        const double tail = d.error + correction * delta.value;
        const double estimate = z[i] / d.value;
        const double remainder = std::fma(-estimate, d.value, z[i]) - estimate * tail;
        const double adjustment = remainder / d.value;
        const double xi = estimate + adjustment;
        const double yi = std::fma(ratios[i], estimate, ratios[i] * adjustment);
        if (!(xi > 0. && yi > 0.) || !std::isnormal(xi) || !std::isnormal(yi)) {
            return py::none();
        }
        x.mutable_data()[i] = xi;
        y.mutable_data()[i] = yi;
    }
    return py::make_tuple(1, y, x, vapor, liquid);
}
} // namespace material_balance
