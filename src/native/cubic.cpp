// Double-precision CPU search for multicomponent cubic equilibria.
// The public Python layer owns the differentiable equations and fallbacks.
// See _multicomponent_cubic.py for the independent NumPy implementation.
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
namespace {
using Array = py::array_t<double>;
using Vector = std::vector<double>;
enum class Root { liquid, vapor, stable };

void require(bool valid) {
    if (!valid) {
        throw py::value_error("Unresolved scalar cubic equilibrium");
    }
}

double dot(const Vector& x, const Vector& y) {
    return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
}

void normalize(Vector& x) {
    double total = std::accumulate(x.begin(), x.end(), 0.);
    require(total > 0 && std::isfinite(total));
    for (double& value : x) {
        value /= total;
    }
}

struct Phase {
    double z, b, a, attraction, repulsion;
    Vector rows, partial_b, log_phi;
};

struct Mixture {
    const int n;
    const double d1, d2;
    using PairMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    PairMatrix attraction_pairs, excess_covolume;
    Vector pure_b, slope, wilson;

    Mixture(int n, double t, double p, const Array& tc, const Array& pc, const Array& omega,
            const Array& kij, const Array& lij, py::tuple eos)
        : n(n), d1(eos[0].cast<double>()), d2(eos[1].cast<double>()), attraction_pairs(n, n),
          excess_covolume(PairMatrix::Zero(n, n)), pure_b(n), slope(n), wilson(n) {
        auto temperature = tc.unchecked<1>(), pressure = pc.unchecked<1>();
        auto factor = omega.unchecked<1>();
        auto interaction = kij.unchecked<2>(), covolume = lij.unchecked<2>();
        require(tc.size() == n && pc.size() == n && omega.size() == n);
        require(kij.shape(0) == n && kij.shape(1) == n);
        require(!lij.size() || (lij.shape(0) == n && lij.shape(1) == n));
        const auto low = eos[4].cast<std::array<double, 3>>();
        const auto high = eos[5].cast<std::array<double, 4>>();
        const double omega_a = eos[2].cast<double>(), omega_b = eos[3].cast<double>();
        const double threshold = eos[6].cast<double>();
        Vector pure_a(n);
        for (int i = 0; i < n; ++i) {
            // Peng & Robinson (1976), Eqs. (17)-(18), Robinson & Peng
            // (1978), GPA RR-28, and Soave (1972), Eqs. (13), (15).
            double w = factor(i), scale = temperature(i) / t, root = std::sqrt(t / temperature(i));
            double kappa = w <= threshold ? low[0] + w * (low[1] + w * low[2])
                                          : high[0] + w * (high[1] + w * (high[2] + w * high[3]));
            double alpha = 1 + kappa * (1 - root);
            pure_a[i] = omega_a * (p / pressure(i)) * ((scale * alpha) * (scale * alpha));
            pure_b[i] = omega_b * (p / pressure(i)) * scale;
            slope[i] = -kappa * root / alpha;
            wilson[i] = pressure(i) / p * std::exp(5.373 * (1 + w) * (1 - scale));
            // Peng & Robinson (1976), Eqs. (20)-(22). The excess
            // term is the departure from additive covolume.
            attraction_pairs(i, i) = pure_a[i];
            for (int j = 0; j < i; ++j) {
                attraction_pairs(i, j) = attraction_pairs(j, i) =
                    std::sqrt(pure_a[i] * pure_a[j]) *
                    (1 - .5 * (interaction(i, j) + interaction(j, i)));
                if (lij.size()) {
                    excess_covolume(i, j) = excess_covolume(j, i) =
                        -.25 * (pure_b[i] + pure_b[j]) * (covolume(i, j) + covolume(j, i));
                }
            }
        }
    }

    double compressibility(double a, double b, Root branch) const {
        // Peng & Robinson (1976) or Soave (1972), Eq. (4).
        // (Z-B-1)(Z+d1 B)(Z+d2 B) + A(Z-B) = 0.
        const bool pr = d1 == 1 + std::sqrt(2.) && d2 == 1 - std::sqrt(2.);
        double u = pr ? 2. : d1 + d2, w = pr ? -1. : d1 * d2;
        double c2 = (u - 1) * b - 1, c1 = a - u * b + (w - u) * b * b,
               c0 = -b * (a + w * b * (1 + b));
        double shift = -c2 / 3, p = c1 / 3 - shift * shift;
        double q = (shift * (c1 - 2 * shift * shift) + c0) / 2;
        double disc = q * q + p * p * p, z;
        require(std::abs(disc) > 1e-14 * (q * q + std::abs(p * p * p)));
        if (disc > 0) {
            double r = std::cbrt(-q - std::copysign(std::sqrt(disc), q));
            z = shift + r - p / r;
        } else {
            double radius = std::sqrt(-p);
            double angle = std::acos(-q / (radius * radius * radius)) / 3;
            double vapor = shift + 2 * radius * std::cos(angle);
            double liquid = shift + 2 * radius * std::cos(angle + 2 * std::acos(-1.) / 3);
            require(liquid > b);
            if (branch == Root::stable) {
                // Composition sum of Peng & Robinson (1976), Eq. (19).
                auto gibbs = [&](double r) {
                    return r - 1 - std::log(r - b) -
                           a * std::log((r + d1 * b) / (r + d2 * b)) / (b * (d1 - d2));
                };
                double gap = gibbs(liquid) - gibbs(vapor);
                require(std::abs(gap) >= 1e-12);
                branch = gap < 0 ? Root::liquid : Root::vapor;
            }
            z = branch == Root::liquid ? liquid : vapor;
        }
        double derivative = (3 * z + 2 * c2) * z + c1;
        require(derivative > 1e-10);
        z -= (((z + c2) * z + c1) * z + c0) / derivative;
        require(z > b * (1 + 1e-12));
        return z;
    }

    Phase phase(const Vector& x, Root branch) const {
        Phase f{0, 0, 0, 0, 0, Vector(n), Vector(n), Vector(n)};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                f.rows[i] += attraction_pairs(i, j) * x[j];
                f.partial_b[i] += excess_covolume(i, j) * x[j];
            }
        }
        // Peng & Robinson (1976), Eqs. (19)-(22), with d(nB)/dn_i.
        double correction = dot(x, f.partial_b);
        f.b = dot(x, pure_b) + correction;
        f.a = dot(x, f.rows);
        f.z = compressibility(f.a, f.b, branch);
        f.attraction = std::log1p((d1 - d2) * f.b / (f.z + d2 * f.b)) / (f.b * (d1 - d2));
        f.repulsion = (f.z - 1 + f.attraction * f.a) / f.b;
        double free_volume = std::log(f.z - f.b);
        for (int i = 0; i < n; ++i) {
            f.partial_b[i] = pure_b[i] + 2 * f.partial_b[i] - correction;
            f.log_phi[i] =
                f.repulsion * f.partial_b[i] - free_volume - 2 * f.attraction * f.rows[i];
            require(std::isfinite(f.log_phi[i]));
        }
        return f;
    }

    Eigen::MatrixXd curvature(const Vector& x, const Phase& f) const {
        // Differentiate Peng & Robinson (1976), Eqs. (4) and (19)
        // along e_j - e_last. Common terms cancel upon projection.
        const double z = f.z, b = f.b, a = f.a;
        double den = (z + d1 * b) * (z + d2 * b);
        double dz_den = 2 * z + (d1 + d2) * b, db_den = (d1 + d2) * z + 2 * d1 * d2 * b;
        double derivative = den + a + (z - b - 1) * dz_den;
        int last = n - 1;
        Eigen::MatrixXd hessian(last, last);
        for (int j = 0; j < last; ++j) {
            double db = f.partial_b[j] - f.partial_b[last];
            double da = 2 * (f.rows[j] - f.rows[last]);
            double dz = ((den + a - (z - b - 1) * db_den) * db - (z - b) * da) / derivative;
            double d_attraction = (z / den - f.attraction) * db / b - dz / den;
            double d_repulsion = (dz + f.attraction * da + a * d_attraction - f.repulsion * db) / b;
            for (int i = 0; i < last; ++i) {
                auto project = [&](const PairMatrix& m) {
                    return (m(i, j) - m(last, j)) - (m(i, last) - m(last, last));
                };
                hessian(i, j) = (i == j ? 1 / x[i] : 0.) + 1 / x[last] -
                                2 * f.attraction * project(attraction_pairs) +
                                2 * f.repulsion * project(excess_covolume) +
                                (f.partial_b[i] - f.partial_b[last]) * d_repulsion -
                                2 * (f.rows[i] - f.rows[last]) * d_attraction;
            }
        }
        return hessian;
    }

    void write(Array& output, int row, const Vector& x, const Phase& f, double amount) const {
        auto out = output.mutable_unchecked<2>();
        // Temperature departure from Eq. (19) at fixed pressure and x.
        double departure = 0;
        for (int i = 0; i < n; ++i) {
            out(row, i) = x[i];
            out(row, n + i) = f.log_phi[i];
            departure += x[i] * (slope[i] - 1) * f.rows[i];
        }
        out(row, 2 * n) = f.z;
        out(row, 2 * n + 1) = f.b;
        out(row, 2 * n + 2) = f.z - 1 + f.attraction * departure;
        out(row, 2 * n + 3) = amount;
    }
};

constexpr double curvature_threshold = 1e-10;

double smallest(const Eigen::MatrixXd& hessian) {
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

struct Minimum {
    double distance;
    Vector trial;
    int iteration;
};

Minimum minimum(const Mixture& eos, const Vector& feed, double tolerance, int limit,
                bool decision_only) {
    // Michelsen (1982), Part I, Eqs. (11)-(13), doi:10.1016/0378-3812(82)85001-2.
    const int n = eos.n;
    Vector reference = eos.phase(feed, Root::stable).log_phi;
    for (int i = 0; i < n; ++i) {
        reference[i] += std::log(feed[i]);
    }
    auto differences = [&](const Vector& x, const Phase& phase) {
        Vector result(n);
        for (int i = 0; i < n; ++i) {
            result[i] = std::log(x[i]) + phase.log_phi[i] - reference[i];
        }
        return result;
    };

    Minimum best{0., feed, 1};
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
        Phase phase = eos.phase(x, Root::stable);
        Vector diff = differences(x, phase);
        double distance = dot(x, diff);
        require(std::isfinite(distance));
        for (int iteration = 1;; ++iteration) {
            require(iteration <= limit);
            if (decision_only && distance < -1e-8) {
                return {distance, x, iteration};
            }
            double norm = 0.;
            for (int i = 0; i < n - 1; ++i) {
                norm = std::max(norm, std::abs(diff[i] - diff.back()));
            }
            if (norm <= tolerance) {
                if (distance < best.distance - 2e-14) {
                    best = {distance, x, iteration};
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
                Phase next = eos.phase(trial, Root::stable);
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
    require(smallest(eos.curvature(best.trial, eos.phase(best.trial, Root::stable))) >
            curvature_threshold);
    return best;
}

int balance(const Vector& feed, const Vector& k, double& beta, Vector& x, Vector& y) {
    // Rachford & Rice (1952), Eq. (6), doi:10.2118/952327-G.
    auto bounds = std::minmax_element(k.begin(), k.end());
    require(*bounds.first < 1 && *bounds.second > 1);
    double lower = 1 / (1 - *bounds.second), upper = 1 / (1 - *bounds.first);
    beta = std::clamp(beta, 0., 1.);
    for (int count = 1;; ++count) {
        require(count <= 60);
        double residual = 0., magnitude = 0.;
        for (size_t i = 0; i < feed.size(); ++i) {
            double delta = k[i] - 1, ratio = delta / (1 + beta * delta);
            residual += feed[i] * ratio;
            magnitude += feed[i] * ratio * ratio;
        }
        if (std::abs(residual) <= 2e-14) {
            for (size_t i = 0; i < feed.size(); ++i) {
                x[i] = feed[i] / (1 + beta * (k[i] - 1));
                y[i] = k[i] * x[i];
            }
            return count;
        }
        if (residual > 0) {
            lower = beta;
        } else {
            upper = beta;
        }
        double proposal = beta + residual / magnitude;
        beta = lower < proposal && proposal < upper ? proposal : (lower + upper) / 2;
    }
}

py::tuple split(const Mixture& eos, const Vector& feed, double tolerance, int limit) {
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
            Array rows({2, 2 * n + 4});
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

py::tuple solve(double t, double p, const Array& composition, const Array& tc, const Array& pc,
                const Array& omega, const Array& kij, const Array& lij, const std::string& mode,
                double tolerance, int limit, py::tuple constants) {
    // Dense pair matrices are indexed by i*n+j in a signed int.
    require(composition.ndim() == 1 && composition.size() >= 3 &&
            composition.size() <= std::sqrt(std::numeric_limits<int>::max()));
    require(mode == "decision" || mode == "stability" || mode == "split" || mode == "flash");
    require(constants.size() == 7 && tolerance > 0 && limit > 0 && t > 0 && p > 0);
    int n = static_cast<int>(composition.size());
    Vector feed(n);
    for (int i = 0; i < n; ++i) {
        feed[i] = composition.at(i);
        require(feed[i] > 1e-12 && std::isfinite(feed[i]));
    }
    Mixture eos(n, t, p, tc, pc, omega, kij, lij, constants);
    if (mode != "split") {
        bool full = mode == "stability";
        auto best = minimum(eos, feed, full ? tolerance : 1e-9, full ? limit : 40, !full);
        if (mode == "decision") {
            Array result({1, 1});
            result.mutable_at(0, 0) = best.distance;
            return py::make_tuple(result, false, best.iteration, 0, py::none());
        }
        if (full || best.distance >= -1e-8) {
            Array rows({2, 2 * n + 4});
            eos.write(rows, 0, feed, eos.phase(feed, Root::stable), 1.);
            eos.write(rows, 1, best.trial, eos.phase(best.trial, Root::stable), best.distance);
            return py::make_tuple(rows, false, best.iteration, 0, py::none());
        }
    }
    return split(eos, feed, tolerance, limit);
}
} // namespace

PYBIND11_MODULE(_torch_flash_cubic_v1, module) {
    module.def("solve", &solve, "Solve a regular multicomponent scalar equilibrium in float64.");
}
