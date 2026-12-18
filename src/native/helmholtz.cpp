// Scalar CPU adapter for the shared multiparameter equations. Coefficient
// tensors stay in Python. A kernel holds owning views, never a model state.
#include "helmholtz_hessian.hpp"
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>

#ifdef TORCH_FLASH_AUTOGRAD
#include "helmholtz_autograd.hpp"
#endif

namespace py = pybind11;
namespace helmholtz {
namespace {

struct Views {
    struct Buffer {
        py::str name;
        py::object tensor;
        py::array view;
        long long version;
#ifdef TORCH_FLASH_AUTOGRAD
        // Keep a native handle to check versions without a Python call per column.
        at::Tensor native;
#endif
    };
    std::vector<Buffer> buffers;
    py::str counter{"_version"}, requires_grad{"requires_grad"};

    // Replacing a buffer, converting dtype/device, or fitting a formerly
    // fixed table invalidates the adapter. Aliased NumPy writes are visible
    // through the underlying view even without a PyTorch version change.
    size_t residual_end = 0;
    bool current(const py::dict& source, bool with_ideal) const {
        const auto end = with_ideal ? buffers.size() : residual_end;
        for (size_t i = 0; i < end; ++i) {
            const auto& column = buffers[i];
            if (PyDict_GetItem(source.ptr(), column.name.ptr()) != column.tensor.ptr()) {
                return false;
            }
#ifdef TORCH_FLASH_AUTOGRAD
            if (column.native.requires_grad() || column.native._version() != column.version ||
                column.native.const_data_ptr() != column.view.data()) {
#else
            if (py::getattr(column.tensor, requires_grad).ptr() != Py_False ||
                PyLong_AsLongLong(py::getattr(column.tensor, counter).ptr()) != column.version) {
#endif
                return false;
            }
        }
        return true;
    }

    const double* read(const py::dict& source, const std::string& key, size_t rows, size_t& width) {
        py::str name(key);
        auto tensor = source[name].cast<py::object>();
        auto column = tensor.attr("numpy")().cast<py::array>();
        if (width == 0) {
            width = column.size() / rows;
        }
        if (!column.dtype().is(py::dtype::of<double>()) || !(column.flags() & py::array::c_style) ||
            static_cast<size_t>(column.size()) != width * rows || !width ||
            reinterpret_cast<uintptr_t>(column.data()) % alignof(double) != 0) {
            throw py::value_error("Unsupported Helmholtz coefficient layout: " + key);
        }
#ifdef TORCH_FLASH_AUTOGRAD
        auto native = tensor.cast<at::Tensor>();
        buffers.push_back({name, tensor, column, native._version(), native});
#else
        buffers.push_back({name, tensor, column, py::getattr(tensor, counter).cast<long long>()});
#endif
        return static_cast<const double*>(column.data());
    }
};

struct Kernel : Views, HelmholtzTables {
    size_t count;
    Ideal ideal;

    Kernel(const py::dict& source, size_t components, bool critical_terms, bool gao_terms)
        : count(components) {
        if (count == 0 || count > 46340) {
            throw py::value_error("Invalid component count");
        }
        size_t one = 1;
        auto vector = [&](const char* key) { return read(source, key, count, one); };
        auto matrix = [&](const char* key) { return read(source, key, count * count, one); };
        gas = read(source, "gas_constant", 1, one);
        tc = vector("critical_temperature");
        rhoc = vector("critical_density");
        tc_pair = matrix("_critical_temperature_pair");
        volume_pair = matrix("_inverse_density_pair");
        bt = matrix("beta_temperature");
        gt = matrix("gamma_temperature");
        bv = matrix("beta_volume");
        gv = matrix("gamma_volume");
        auto regular = [&](const std::string& prefix, size_t rows) {
            size_t width = 0;
            auto term = [&](const char* key) { return read(source, prefix + key, rows, width); };
            return Regular{term("n"),
                           term("d"),
                           term("t"),
                           term("decay"),
                           term("eta"),
                           term("epsilon"),
                           term("beta"),
                           term("gamma"),
                           term("linear_density"),
                           term("linear_shift"),
                           width};
        };
        residual.pure = regular("pure_", count);
        residual.departure = regular("departure_", count * count);
        residual.scale = matrix("departure_scale");
        size_t critical = 0, gaob = 0, power = 0, planck = 0, hyperbolic = 0;
        auto special = [&](const char* key) {
            return read(source, std::string("pure_nonanalytic_") + key, count, critical);
        };
        if (critical_terms) {
            residual.critical = {special("n"),         special("capital_a"), special("capital_b"),
                                 special("capital_c"), special("capital_d"), special("a"),
                                 special("b"),         special("beta"),      critical};
        }
        auto gao = [&](const char* key) {
            return read(source, std::string("pure_gaob_") + key, count, gaob);
        };
        if (gao_terms) {
            residual.gao = {gao("n"),    gao("d"),     gao("t"), gao("eta"), gao("epsilon"),
                            gao("beta"), gao("gamma"), gao("b"), gaob};
        }
        residual_end = buffers.size();
        ideal = {vector("ideal_lead_constant"),
                 vector("ideal_lead_tau"),
                 vector("ideal_log_tau"),
                 vector("ideal_tau_log_tau"),
                 vector("ideal_gas_scale"),
                 read(source, "ideal_power_n", count, power),
                 read(source, "ideal_power_t", count, power),
                 read(source, "ideal_planck_n", count, planck),
                 read(source, "ideal_planck_theta", count, planck),
                 read(source, "ideal_gerg_n", count, hyperbolic),
                 read(source, "ideal_gerg_theta", count, hyperbolic),
                 read(source, "ideal_gerg_sign", count, hyperbolic),
                 power,
                 planck,
                 hyperbolic};
    }

    double heat_capacity(double temperature, const Vector& x, double tau, const Jet& a) const {
        // Neumann et al. (2023), Table 1, first two terms of Eq. (12).
        double curvature = tau * tau * a.tt;
        for (size_t i = 0; i < count; ++i) {
            curvature += x[i] * ideal.thermal(i, tc[i] / temperature, true);
        }
        return -*gas * curvature;
    }

    py::object isotherm(double temperature, const Vector& x, const Vector& densities,
                        bool screen) const {
        // The pressure solver has already validated and normalized its feed.
        if (x.size() != count) {
            throw py::value_error("Inconsistent component count");
        }
        const double tau = Reduction(x, tc, tc_pair, bt, gt, false, false).value / temperature;
        const double vr = Reduction(x, rhoc, volume_pair, bv, gv, true, false).value;
        const double rt = *gas * temperature;
        Vector results;
        results.reserve(densities.size());
        for (double rho : densities) {
            const double delta = rho * vr;
            // Neumann et al. (2023), Eqs. (11)-(12). At fixed composition
            // screen all candidate roots with the same two response tests.
            if (screen) {
                const auto a = residual.evaluate<2>(x, delta, tau);
                const double cv = heat_capacity(temperature, x, tau, a);
                const double slope = rt * (1 + 2 * delta * a.delta + delta * delta * a.dd);
                results.push_back(std::isfinite(cv) && cv > 0 && std::isfinite(slope) && slope > 0);
            } else {
                const auto a = residual.evaluate<1>(x, delta, tau);
                results.push_back(rt * rho * (1 + delta * a.delta));
            }
        }
        return py::cast(results);
    }

    py::object evaluate(const std::string& task, double temperature, double input, Vector x,
                        bool gradient) const {
        return compute(task, temperature, input, std::move(x), gradient, true);
    }

    // The portable wheel supplies the same local Hessian action to a
    // Python autograd node. Axes follow the state order T, y, amounts.
    Vector curvature_action(const std::string& task, double t, double y, Vector amounts,
                            const Vector& direction) const {
        if (amounts.size() != count || direction.size() != count + 2 ||
            (task != "pressure" && task != "extensive" && task != "alpha" && task != "delta" &&
             task != "psir")) {
            throw py::value_error("Invalid Helmholtz product or state dimensions");
        }
        const double total = mole_total(amounts);
        for (auto& amount : amounts)
            amount /= total;
        return curvature(task, t, y, amounts, total, true, &direction);
    }

    py::object density_hvp(double temperature, Vector concentrations,
                           const Vector& direction) const {
        if (direction.size() != count || !std::all_of(direction.begin(), direction.end(),
                                                      [](double d) { return std::isfinite(d); })) {
            throw py::value_error("Expected a finite direction with one entry per component");
        }
        Vector seed(count + 2);
        std::copy(direction.begin(), direction.end(), seed.begin() + 2);
        return compute("psir_hessian", temperature, 1., std::move(concentrations), false, true,
                       nullptr, &seed);
    }

#ifdef TORCH_FLASH_AUTOGRAD
    at::Tensor hessian(const std::string& task, const at::Tensor& t, const at::Tensor& y,
                       const at::Tensor& x) const {
        if (!t.is_cpu() || !y.is_cpu() || !x.is_cpu() || x.dim() != 1 ||
            x.numel() != static_cast<int64_t>(count)) {
            throw py::value_error("Invalid scalar Helmholtz Hessian inputs");
        }
        const auto feed = x.is_neg() ? x.resolve_neg().contiguous() : x.contiguous();
        const auto* first = feed.const_data_ptr<double>();
        Vector fractions(first, first + count);
        const double total = mole_total(fractions);
        for (double& fraction : fractions) {
            fraction /= total;
        }
        const auto values = curvature(task, t.item<double>(), y.item<double>(), fractions, total,
                                      x.requires_grad());
        const int64_t size = 2 + (x.requires_grad() ? x.numel() : 0);
        return at::tensor(values, t.options()).reshape({size, size});
    }

    py::object tracked(const std::string& task, const at::Tensor& t, const at::Tensor& y,
                       const at::Tensor& x, py::object replay) const {
        if (!t.is_cpu() || !y.is_cpu() || !x.is_cpu() || x.dim() != 1 ||
            x.numel() != static_cast<int64_t>(count)) {
            return py::none();
        }
        const auto feed = x.is_neg() ? x.resolve_neg().contiguous() : x.contiguous();
        const auto* first = feed.const_data_ptr<double>();
        TrackedState state{t, y, x, std::move(replay)};
        return compute(task, t.item<double>(), y.item<double>(), Vector(first, first + count), true,
                       x.requires_grad(), &state);
    }
#else
    struct TrackedState;
#endif

  private:
    py::object compute(const std::string& task, double temperature, double input, Vector x,
                       bool gradient, bool want_x, TrackedState* state = nullptr,
                       const Vector* direction = nullptr) const {
        if (x.size() != count || !(temperature > 0 && input > 0)) {
            return py::none();
        }
        const bool density_energy = task == "psir";
        const bool extensive =
            task == "extensive" || task == "mu" || task == "psir_hessian" || density_energy;
        // The density objective takes concentrations at unit volume.
        if (density_energy)
            input = 1.;
        for (auto amount : x) {
            if (!std::isfinite(amount) || amount < 0) {
                return py::none();
            }
        }
        const double total = mole_total(x);
        if (!(total > 0 && std::isfinite(total))) {
            return py::none();
        }
        for (auto& amount : x) {
            amount /= total;
        }
        const double rho = extensive ? total / input : (task == "pressure" ? 1. / input : input);
        // Preserve the tensor evaluation at singular limits and invalid
        // states rather than extrapolating the finite-state derivative rules.
        if (!std::isfinite(rho) || !std::isfinite(temperature)) {
            return py::none();
        }
        if (task == "ideal") {
            double result = 0;
            for (size_t i = 0; i < count; ++i) {
                if (x[i] != 0) {
                    result +=
                        x[i] * (std::log(rho / rhoc[i]) +
                                ideal.thermal(i, tc[i] / temperature, false) + std::log(x[i]));
                }
            }
            return py::float_(result);
        }
        const bool log_phi = task == "log_phi";
        const bool need_x = (gradient && want_x) || task == "mu" || log_phi;
        const bool pressure = task == "pressure", derivative = pressure || task == "delta";
        const Reduction tr(x, tc, tc_pair, bt, gt, false, need_x);
        const Reduction vr(x, rhoc, volume_pair, bv, gv, true, need_x);
        // Kunz & Wagner (2012), Eq. (11), Neumann et al. (2023), Eq. (4).
        const double tau = tr.value / temperature, delta = rho * vr.value;
        if (!(tau > 0 && delta > 0) || (delta == 1 && tau == 1)) {
            return py::none();
        }
        if (task == "alpha_hessian" || task == "pressure_hessian" || task == "psir_hessian") {
            return py::cast(
                curvature(task, temperature, input, x, total, task == "psir_hessian", direction));
        }
        Vector dx(need_x ? count : 0);
        Jet a;
#ifdef TORCH_FLASH_AUTOGRAD
        std::shared_ptr<ResidualSlopes> saved;
        if (state && want_x) {
            saved = std::make_shared<ResidualSlopes>(count);
            a = derivative ? residual.evaluate<3>(x, delta, tau, &dx, true, &saved->mixed)
                           : residual.evaluate<2>(x, delta, tau, &dx, false, &saved->mixed);
            saved->jet = a;
            saved->temperature = temperature;
            saved->coordinate = input;
            saved->explicit_dx = dx;
        } else
#endif
            if (state && !want_x) {
            // For fixed composition the two-variable Hessian costs three scalars.
            // Obtain it while the pure and departure terms are in registers.
            a = derivative ? residual.evaluate<3>(x, delta, tau)
                           : residual.evaluate<2>(x, delta, tau);
        } else if (task == "alpha" || extensive || log_phi || task == "alpha_partials") {
            a = (gradient || need_x || task == "alpha_partials")
                    ? residual.evaluate<1>(x, delta, tau, need_x ? &dx : nullptr)
                    : residual.evaluate<0>(x, delta, tau);
            if (task == "alpha_partials") {
                return py::make_tuple(a.value, -tau * a.tau / temperature, a.delta * vr.value);
            }
        } else {
            a = (!gradient && derivative)
                    ? residual.evaluate<1>(x, delta, tau)
                    : residual.evaluate<2>(x, delta, tau, need_x ? &dx : nullptr, derivative);
        }
        // Kunz & Wagner (2012), Eq. (18), Table B2, and Neumann et al.
        // (2023), Table 1, Eqs. (11)-(12). Density derivatives hold x fixed.
        const double R = *gas, z = 1 + delta * a.delta;
        const double p = R * temperature * rho * z;
        const double dp_dt = R * rho * (z - delta * tau * a.dt);
        const double dp_drho = R * temperature * (1 + 2 * delta * a.delta + delta * delta * a.dd);
        if (task == "partials") {
            return py::make_tuple(p, dp_dt, dp_drho);
        }
        if (task == "heat" || task == "cv") {
            const double cv = heat_capacity(temperature, x, tau, a);
            if (task == "cv") {
                return py::float_(cv);
            }
            return py::make_tuple(cv, cv + temperature * dp_dt * dp_dt / (rho * rho * dp_drho),
                                  dp_drho);
        }

        const double amount = extensive ? total : 1.;
        const double reduced_value = pressure ? p : (derivative ? a.delta : amount * a.value);
        const double value = density_energy ? R * temperature * reduced_value : reduced_value;
        if (!need_x && !gradient) {
            return py::float_(value);
        }
        const double da_dd = derivative ? a.dd : a.delta, da_dt = derivative ? a.dt : a.tau;
        double dtemp = -amount * tau * da_dt / temperature;
        double dinput = amount * vr.value * da_dd;
        if (pressure) {
            dtemp = dp_dt;
            dinput = -rho * rho * dp_drho;
        } else if (extensive) {
            dinput = -total * delta * a.delta / input;
        }
        if (need_x) {
            // Differentiate the reduction in both coordinates. For extensive
            // energy, d(n alpha^r)/dn_i also contains the change in density
            // at fixed V. Kunz & Wagner (2012), Table B3.
            for (size_t i = 0; i < count; ++i) {
                dx[i] += da_dd * rho * vr.dx[i] + da_dt * tr.dx[i] / temperature;
                if (pressure) {
                    dx[i] = R * temperature * rho * rho * (vr.value * dx[i] + a.delta * vr.dx[i]);
                }
            }
            const double mean = std::inner_product(x.begin(), x.end(), dx.begin(), 0.);
            if (log_phi) {
                const double base = a.value + delta * a.delta - std::log1p(delta * a.delta);
                for (auto& part : dx) {
                    part = base + (part - mean);
                }
                return py::cast(dx);
            }
            for (auto& part : dx) {
                part =
                    extensive ? a.value + delta * a.delta + (part - mean) : (part - mean) / total;
            }
            if (task == "mu") {
                return py::cast(dx);
            }
        }
        if (density_energy) {
            // Psi^r = R T rho alpha^r. Kunz & Wagner (2012), Eq. (10),
            // Neumann et al. (2023), Eq. (3). R is a fixed model buffer.
            dtemp = R * (reduced_value + temperature * dtemp);
            dinput = 0.;
            for (double& part : dx)
                part *= R * temperature;
        }
#ifdef TORCH_FLASH_AUTOGRAD
        if (state) {
            const auto fixed =
                want_x ? FixedCurvature{}
                       : fixed_curvature(task, a, temperature, input, rho, amount, R, delta, tau);
            if (saved) {
                saved->total = total;
                saved->fractions = std::move(x);
            }
            return state->attach(value, dtemp, dinput, std::move(dx), fixed, std::move(saved));
        }
#endif
        return py::make_tuple(value, dtemp, dinput, dx);
    }
};
} // namespace

#ifdef TORCH_FLASH_AUTOGRAD
inline const HelmholtzTables& checked_tables(py::handle graph) {
    const auto& kernel = graph.attr("kernel").cast<const Kernel&>();
    const auto buffers = graph.attr("model").attr("_buffers").cast<py::dict>();
    if (!kernel.current(buffers, false)) {
        throw std::runtime_error("Helmholtz coefficients changed between forward and backward");
    }
    return kernel;
}
#endif
} // namespace helmholtz

PYBIND11_MODULE(_torch_flash_helmholtz_v1, module) {
    using helmholtz::Kernel;
#ifdef TORCH_FLASH_AUTOGRAD
    const auto torch = py::module_::import("torch");
    if (torch.attr("__version__").cast<std::string>() != TORCH_FLASH_AUTOGRAD ||
        torch.attr("_C").attr("_GLIBCXX_USE_CXX11_ABI").cast<bool>() != TORCH_FLASH_ABI) {
        throw py::import_error("Rebuild the Helmholtz extension for this PyTorch installation");
    }
#endif
    auto cls = py::class_<Kernel>(module, "Kernel", py::module_local());
    cls.attr("supports_density_energy") = py::bool_(true);
    cls.attr("supports_hessians") = py::bool_(true);
    cls.def(py::init<const py::dict&, size_t, bool, bool>())
        .def("current", &Kernel::current)
        .def("isotherm", &Kernel::isotherm)
        .def("curvature_action", &Kernel::curvature_action)
        .def("density_hvp", &Kernel::density_hvp)
        .def("evaluate", &Kernel::evaluate);
#ifdef TORCH_FLASH_AUTOGRAD
    cls.def("hessian", &Kernel::hessian);
    cls.def("tracked", &Kernel::tracked);
#endif
}
