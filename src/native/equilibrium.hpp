// Michelsen stability and two-phase TP search for multicomponent mixtures.
// The model owns the thermodynamics. Implicit derivatives use the converged
// equations in PyTorch, never the line search or the discrete root switches.
#pragma once

#include "rachford_rice.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#define EIGEN_MPL2_ONLY
#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace equilibrium {
using Array = py::array_t<double>;
using Vector = std::vector<double>;
enum class Root { liquid, vapor, stable };

inline void require(bool valid) {
    if (!valid) {
        throw py::value_error("Unresolved scalar equilibrium");
    }
}

inline double dot(const Vector& x, const Vector& y) {
    return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
}

inline void normalize(Vector& x) {
    double total = std::accumulate(x.begin(), x.end(), 0.);
    require(total > 0 && std::isfinite(total));
    for (double& value : x) {
        value /= total;
    }
}

constexpr double curvature_threshold = 1e-10;

inline double smallest(const Eigen::MatrixXd& hessian) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(hessian, Eigen::EigenvaluesOnly);
    require(solver.info() == Eigen::Success);
    const double minimum = solver.eigenvalues()[0];
    require(std::isfinite(minimum));
    // Trace components can produce a very large spectral range.
    const double scale = solver.eigenvalues().cwiseAbs().maxCoeff();
    const double roundoff = std::numeric_limits<double>::epsilon() * hessian.rows() * scale;
    // Estimate when cancellation can obscure a relative change of 1e-10
    // or the stability decision. Refine the Rayleigh quotient in the
    // lowest eigendirection using the same lower triangle as the solver.
    if (roundoff > 1e-10 * std::abs(minimum) ||
        std::abs(minimum - curvature_threshold) <= roundoff) {
        solver.compute(hessian);
        require(solver.info() == Eigen::Success);
        const auto direction = solver.eigenvectors().col(0).cast<long double>();
        const auto symmetric = hessian.cast<long double>().selfadjointView<Eigen::Lower>();
        const double refined = direction.dot(symmetric * direction) / direction.squaredNorm();
        require(std::isfinite(refined));
        return refined;
    }
    return minimum;
}

template <class Phase> struct Minimum {
    double distance;
    Vector trial;
    int iteration;
    Phase phase;
};

template <class Model, class Phase>
Minimum<Phase> minimum(const Model& eos, const Vector& feed, const Phase& reference_phase,
                       double tolerance, int limit, bool decision_only) {
    // Michelsen (1982), Part I, Eqs. (11)-(13), doi:10.1016/0378-3812(82)85001-2.
    const int n = eos.n;
    Vector reference = reference_phase.log_phi;
    for (int i = 0; i < n; ++i) {
        reference[i] += std::log(feed[i]);
    }
    auto differences = [&](const Vector& x, const auto& phase) {
        Vector result(n);
        for (int i = 0; i < n; ++i) {
            result[i] = std::log(x[i]) + phase.log_phi[i] - reference[i];
        }
        return result;
    };

    // Retain the two density roots for the final curvature and property
    // evaluations. Repeating a stable-root scan is expensive for Helmholtz models.
    Minimum<Phase> best{0., feed, 1, reference_phase};
    for (int start = 0; start < n + 2; ++start) {
        Vector x(n);
        for (int i = 0; i < n; ++i) {
            if (start == 0) {
                x[i] = feed[i] * eos.wilson[i];
            } else if (start == 1) {
                x[i] = feed[i] / eos.wilson[i];
            } else {
                x[i] = .05 * feed[i] + (i == start - 2 ? .95 : 0.);
            }
        }
        normalize(x);
        auto phase = eos.phase(x, Root::stable);
        Vector diff = differences(x, phase);
        double distance = dot(x, diff);
        require(std::isfinite(distance));
        for (int iteration = 1;; ++iteration) {
            require(iteration <= limit);
            if (decision_only && distance < -1e-8) {
                return {distance, std::move(x), iteration, std::move(phase)};
            }
            double norm = 0.;
            for (int i = 0; i < n - 1; ++i) {
                norm = std::max(norm, std::abs(diff[i] - diff.back()));
            }
            if (norm <= tolerance) {
                if (distance < best.distance - 2e-14) {
                    best = {distance, std::move(x), iteration, std::move(phase)};
                }
                break;
            }
            Vector step(n);
            for (int i = 0; i < n; ++i) {
                step[i] = std::exp(reference[i] - phase.log_phi[i]);
            }
            normalize(step);
            for (int i = 0; i < n; ++i) {
                step[i] -= x[i];
            }
            if (iteration >= 4 && norm < .2) {
                Eigen::VectorXd rhs(n - 1);
                for (int i = 0; i < n - 1; ++i) {
                    rhs[i] = diff.back() - diff[i];
                }
                // Partial pivoting, as in the dense LAPACK solve. Reject a
                // singular Newton system before division by a zero pivot.
                const auto lu = eos.curvature(x, phase).partialPivLu();
                require((lu.matrixLU().diagonal().array() != 0).all());
                const Eigen::VectorXd correction = lu.solve(rhs);
                require(correction.allFinite());
                if (correction.dot(rhs) > 0) {
                    step.back() = 0.;
                    for (int i = 0; i < n - 1; ++i) {
                        step[i] = correction[i];
                        step.back() -= step[i];
                    }
                } else {
                    for (double& s : step) {
                        s *= 8.;
                    }
                }
            }
            double factor = 1.;
            for (int backtrack = 0;; ++backtrack, factor *= .5) {
                require(backtrack < 20);
                Vector trial(n);
                for (int i = 0; i < n; ++i) {
                    trial[i] = x[i] + factor * step[i];
                }
                if (*std::min_element(trial.begin(), trial.end()) <= 0) {
                    continue;
                }
                normalize(trial);
                auto next = eos.phase(trial, Root::stable);
                Vector delta = differences(trial, next);
                double value = dot(trial, delta);
                if (value <= distance + 2e-14) {
                    x.swap(trial);
                    phase = std::move(next);
                    diff.swap(delta);
                    distance = value;
                    break;
                }
            }
        }
    }
    require(smallest(eos.curvature(best.trial, best.phase)) > curvature_threshold);
    return best;
}

inline int balance(const Vector& feed, const Vector& k, double& beta, Vector& x, Vector& y) {
    const auto root =
        material_balance::solve(feed.data(), k.data(), feed.size(), 2e-14, 60, &beta);
    require(root.evaluations > 0);
    beta = root.vapor;
    for (size_t i = 0; i < feed.size(); ++i) {
        x[i] = feed[i] / (1 + beta * (k[i] - 1));
        y[i] = k[i] * x[i];
    }
    return root.evaluations;
}

template <class Model>
py::tuple split(const Model& eos, const Vector& feed, double tolerance, int limit) {
    int n = eos.n;
    Vector log_k(n), previous(n), k(n), x(n), y(n), residual(n);
    for (int i = 0; i < n; ++i) {
        log_k[i] = std::log(eos.wilson[i]);
    }
    double beta = .5;
    for (int iteration = 1;; ++iteration) {
        require(iteration <= limit);
        auto bounds = std::minmax_element(log_k.begin(), log_k.end());
        if (*bounds.first >= 0 || *bounds.second <= 0) {
            double center = dot(feed, log_k);
            for (double& v : log_k) {
                v -= center;
            }
        }
        for (int i = 0; i < n; ++i) {
            k[i] = std::exp(log_k[i]);
        }
        int count = balance(feed, k, beta, x, y);
        auto liquid = eos.phase(x, Root::liquid), vapor = eos.phase(y, Root::vapor);
        // Michelsen (1982), Part II, Eq. (5), doi:10.1016/0378-3812(82)85002-4.
        double norm = 0., separation = 0.;
        for (int i = 0; i < n; ++i) {
            residual[i] = liquid.log_phi[i] - vapor.log_phi[i] - log_k[i];
            require(std::isfinite(residual[i]));
            norm = std::max(norm, std::abs(residual[i]));
            separation = std::max(separation, std::abs(x[i] - y[i]));
        }
        if (norm <= std::min(1e-12, tolerance)) {
            require(0 < beta && beta < 1 && liquid.z < vapor.z && separation >= 1e-7);
            require(std::abs(eos.phase(x, Root::stable).z - liquid.z) <= 1e-10);
            require(std::abs(eos.phase(y, Root::stable).z - vapor.z) <= 1e-10);
            double curvature =
                std::min(smallest(eos.curvature(x, liquid)), smallest(eos.curvature(y, vapor)));
            Array rows({2, eos.columns()});
            eos.write(rows, 0, x, liquid, 1 - beta);
            eos.write(rows, 1, y, vapor, beta);
            return py::make_tuple(rows, true, iteration, count, curvature);
        }
        double factor = 1.;
        if (iteration % 2 == 0 && dot(previous, previous) > 0) {
            double rate = dot(residual, previous) / dot(previous, previous);
            if (0 < rate && rate < 1) {
                factor = std::min(8., 1 / (1 - rate));
            }
        }
        for (int i = 0; i < n; ++i) {
            log_k[i] += factor * residual[i];
        }
        previous.swap(residual);
    }
}

// Each model supplies a branch evaluator, the constrained TPD Hessian,
// Wilson ratios and a writer for its own phase properties. Only the
// converged rows cross into Python, irrespective of the iteration count.
template <class Model>
py::tuple solve(const Model& eos, const Vector& feed, const std::string& mode,
                double tolerance, int limit) {
    require(mode == "decision" || mode == "stability" || mode == "split" || mode == "flash");
    require(tolerance > 0 && limit > 0 && eos.n >= 3);
    require(feed.size() == static_cast<size_t>(eos.n));
    for (double fraction : feed)
        require(fraction > 1e-12 && std::isfinite(fraction));
    if (mode != "split") {
        bool full = mode == "stability";
        const auto reference = eos.phase(feed, Root::stable);
        auto best = minimum(eos, feed, reference, full ? tolerance : 1e-9, full ? limit : 40, !full);
        if (mode == "decision") {
            Array result({1, 1});
            result.mutable_at(0, 0) = best.distance;
            return py::make_tuple(result, false, best.iteration, 0, py::none());
        }
        if (full || best.distance >= -1e-8) {
            Array rows({2, eos.columns()});
            eos.write(rows, 0, feed, reference, 1.);
            eos.write(rows, 1, best.trial, best.phase, best.distance);
            return py::make_tuple(rows, false, best.iteration, 0, py::none());
        }
    }
    return split(eos, feed, tolerance, limit);
}
} // namespace equilibrium
