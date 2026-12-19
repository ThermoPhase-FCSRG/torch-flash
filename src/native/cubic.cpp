// Double-precision CPU search for multicomponent cubic equilibria.
// The public Python layer owns the differentiable equations and fallbacks.
// See _multicomponent_cubic.py for the independent NumPy implementation.
#include "equilibrium.hpp"

namespace {
using equilibrium::Array;
using equilibrium::dot;
using equilibrium::require;
using equilibrium::Root;
using equilibrium::Vector;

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

    int columns() const { return 2 * n + 4; }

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

// At fixed composition the two pressure roots come from the same cubic.
// Differentiate its implicit equation and ln(phi_i) together, using the
// phase contractions already evaluated by Mixture::phase. Peng & Robinson
// (1976), Eqs. (4), (19)-(22). No differentiation through Cardano's formula.
struct FugacityResponse {
    Eigen::MatrixXd composition;
    Eigen::VectorXd pressure, temperature;
};

FugacityResponse response(const Mixture& eos, const Vector& x, const Phase& f,
                          bool composition, bool temperature) {
    const int n = eos.n;
    FugacityResponse result{Eigen::MatrixXd(n, composition ? n : 0), Eigen::VectorXd(n),
                            Eigen::VectorXd(temperature ? n : 0)};
    const double z = f.z, b = f.b, a = f.a;
    const double den = (z + eos.d1 * b) * (z + eos.d2 * b);
    const double dz_den = 2 * z + (eos.d1 + eos.d2) * b;
    const double db_den = (eos.d1 + eos.d2) * z + 2 * eos.d1 * eos.d2 * b;
    const double derivative = den + a + (z - b - 1) * dz_den;
    auto differentiate = [&](auto column, double da, double db, const auto& rows) {
        double dz = ((den + a - (z - b - 1) * db_den) * db - (z - b) * da) / derivative;
        double d_attraction = (z / den - f.attraction) * db / b - dz / den;
        double d_repulsion = (dz + f.attraction * da + a * d_attraction - f.repulsion * db) / b;
        for (int i = 0; i < n; ++i) {
            auto [drow, dpartial_b] = rows(i);
            column[i] = d_repulsion * f.partial_b[i] + f.repulsion * dpartial_b -
                        (dz - db) / (z - b) - 2 * (d_attraction * f.rows[i] + f.attraction * drow);
        }
    };
    // A and B are both proportional to P. Column views write directly into the result.
    differentiate(result.pressure.col(0), a, b, [&](int i) {
        return std::pair{f.rows[i], f.partial_b[i]};
    });
    if (temperature) {
        // d ln(A_ij)/d ln(T) for fixed binary interactions.
        Vector change(n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                change[i] += eos.attraction_pairs(i, j) * x[j] *
                             (0.5 * (eos.slope[i] + eos.slope[j]) - 2);
        differentiate(result.temperature.col(0), dot(x, change), -b, [&](int i) {
            return std::pair{change[i], -f.partial_b[i]};
        });
    }
    // d x / d ln(n_j) = x_j (e_j - x). This also covers a softmax
    // parametrization by taking the last mole number as reference.
    for (int j = 0; j < result.composition.cols(); ++j) {
        double da = 2 * x[j] * (f.rows[j] - a);
        double db = x[j] * (f.partial_b[j] - b);
        differentiate(result.composition.col(j), da, db, [&](int i) {
            double drow = x[j] * (eos.attraction_pairs(i, j) - f.rows[i]);
            double dpartial_b = x[j] * (2 * eos.excess_covolume(i, j) + eos.pure_b[i] +
                                        eos.pure_b[j] - f.partial_b[i] - f.partial_b[j]);
            return std::pair{drow, dpartial_b};
        });
    }
    return result;
}

#include "cubic_saturation.hpp"
#include "cubic_grid.hpp"

py::tuple solve_cubic(double t, double p, const Array& composition, const Array& tc, const Array& pc,
                      const Array& omega, const Array& kij, const Array& lij, const std::string& mode,
                      double tolerance, int limit, py::tuple constants) {
    // Dense pair matrices are indexed by i*n+j in a signed int.
    require(composition.ndim() == 1 && composition.size() >= 3 &&
            composition.size() <= std::sqrt(std::numeric_limits<int>::max()));
    require(constants.size() == 7 && tolerance > 0 && limit > 0 && t > 0 && p > 0);
    int n = static_cast<int>(composition.size());
    Vector feed(n);
    for (int i = 0; i < n; ++i) {
        feed[i] = composition.at(i);
    }
    Mixture eos(n, t, p, tc, pc, omega, kij, lij, constants);
    return equilibrium::solve(eos, feed, mode, tolerance, limit);
}
} // namespace

PYBIND11_MODULE(_torch_flash_cubic_v1, module) {
    module.def("rachford_rice_binary", &material_balance::binary_split);
    module.def("rachford_rice_numpy", &material_balance::precise_split);
    module.def("rachford_rice", &material_balance::fractions);
    module.def("refine_grid", &refine_grid, "Correct three-phase cubic grid seeds at fixed T,P.");
    module.def("saturation", &saturation, "Correct a cubic phase boundary in log coordinates.");
    module.def("solve", &solve_cubic, "Solve a regular multicomponent scalar equilibrium in float64.");
}
