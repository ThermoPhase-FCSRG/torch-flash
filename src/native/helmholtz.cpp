// Scalar CPU adapter for the shared multiparameter equations. Coefficient
// tensors stay in Python. A kernel holds owning views, never a model state.
#include "helmholtz_hessian.hpp"
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>
#include <type_traits>

#ifdef TORCH_FLASH_AUTOGRAD
#include "helmholtz_autograd.hpp"
#endif

namespace py = pybind11;
namespace helmholtz {

// Keep Eigen and the large LibTorch headers in separate translation units.
py::array_t<double> outer_volumes(const HelmholtzTables&, const Ideal&, size_t,
                                  const py::array_t<double>&, const std::string&);

py::tuple equilibrium_search(const HelmholtzTables&, const Ideal&, double, double, const Vector&,
                             Vector, const std::string&, double, int);

py::array_t<double> equilibrium_jacobian(const HelmholtzTables&, int, const py::array_t<double>&,
                                         const py::array_t<double>&, bool);

// Keep both extension ABIs on the same numerical code. The portable
// module returns numbers. LibTorch writes tensors with one shared node
// for every requested field, in the same order as the public tuple.
struct PropertyResults {
#ifdef TORCH_FLASH_AUTOGRAD
    bool tensors = false;
    int64_t matrix_size = 0;
    std::shared_ptr<PropertyPullback> node;
#endif

    template <class Value> py::object operator()(const Value& value) const {
#ifdef TORCH_FLASH_AUTOGRAD
        if (tensors) {
            Tensor result;
            if constexpr (std::is_same_v<Value, Vector>)
                result = vector_result(value, matrix_size);
            else
                result = scalar_result(value);
            if (node)
                torch::autograd::set_history(result, node);
            return py::cast(result);
        }
#endif
        return py::cast(value);
    }

    template <class... Values> py::tuple fields(const Values&... values) const {
        py::tuple result(sizeof...(values));
        size_t index = 0;
        ((result[index++] = (*this)(values)), ...);
        return result;
    }
};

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
            // Read the live version counter directly. Dispatching an ATen
            // operation per coefficient column dominates small mixtures.
            const auto* impl = column.native.unsafeGetTensorImpl();
            if (impl->version_counter().current_version() != column.version ||
                impl->requires_grad() || column.native.const_data_ptr() != column.view.data()) {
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
        auto name = py::reinterpret_steal<py::str>(PyUnicode_InternFromString(key.c_str()));
        if (!name)
            throw py::error_already_set();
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

struct Kernel : Views, HelmholtzTables, std::enable_shared_from_this<Kernel> {
    size_t count;
    Ideal ideal;
    const double* molar_mass;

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
        molar_mass = vector("molar_mass");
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

    // Kunz & Wagner (2012), Eq. (9). The density and mixing logarithms
    // are constant in both temperature derivatives at fixed rho and x.
    template <IdealRequest request>
    ThermalTerms ideal_mixture(double temperature, double rho, const Vector& x) const {
        ThermalTerms sum;
        for (size_t i = 0; i < count; ++i) {
            if (x[i] == 0)
                continue;
            const auto terms = ideal.thermal<request>(i, tc[i] / temperature);
            if constexpr (request != IdealRequest::CurvatureOnly)
                sum.value += x[i] * (std::log(rho / rhoc[i]) + terms.value + std::log(x[i]));
            sum.slope += x[i] * terms.slope;
            sum.curvature += x[i] * terms.curvature;
        }
        return sum;
    }

    static bool single_energy(const std::string& task) {
        return task == "helmholtz" || task == "entropy" || task == "internal_energy" ||
               task == "enthalpy" || task == "gibbs";
    }

    static bool needs_heat_capacity(const std::string& task) {
        return task == "cv" || task == "heat" || task == "sound" || task == "molar";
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
        // The ideal contribution to Cv depends only on T and x. The
        // density logarithm has zero curvature, so no trial density is needed.
        const double ideal_curvature =
            screen ? ideal_mixture<IdealRequest::CurvatureOnly>(temperature, 1., x).curvature : 0.;
        Vector results;
        results.reserve(densities.size());
        for (double rho : densities) {
            const double delta = rho * vr;
            // Neumann et al. (2023), Eqs. (11)-(12). At fixed composition
            // screen all candidate roots with the same two response tests.
            if (screen) {
                const auto a = residual.evaluate<2>(x, delta, tau);
                const double cv = -*gas * (tau * tau * a.tt + ideal_curvature);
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
                            const Vector& direction, bool amounts_only = false) const {
        if (amounts.size() != count || direction.size() != count + 2 ||
            (task != "pressure" && task != "extensive" && task != "alpha" && task != "delta" &&
             task != "psir")) {
            throw py::value_error("Invalid Helmholtz product or state dimensions");
        }
        const double total = mole_total(amounts);
        for (auto& amount : amounts)
            amount /= total;
        if (amounts_only)
            return amount_product(task, t, y, amounts, total, direction);
        return curvature(task, t, y, amounts, total, true, &direction);
    }

    py::object density_hvp(double temperature, Vector concentrations, const Vector& direction,
                           const PropertyResults& output = {}) const {
        if (direction.size() != count || !std::all_of(direction.begin(), direction.end(),
                                                      [](double d) { return std::isfinite(d); })) {
            throw py::value_error("Expected a finite direction with one entry per component");
        }
        Vector seed(count + 2);
        std::copy(direction.begin(), direction.end(), seed.begin() + 2);
        return compute("psir_hessian", temperature, 1., std::move(concentrations), false, true,
                       nullptr, &seed, output);
    }

#ifdef TORCH_FLASH_AUTOGRAD
    const py::str model_key{"model"}, buffers_key{"_buffers"};

    bool current_buffers(py::handle graph) const {
        const auto model = py::getattr(graph, model_key);
        const auto buffers = py::getattr(model, buffers_key);
        return PyDict_Check(buffers.ptr()) &&
               current(py::reinterpret_borrow<py::dict>(buffers), false);
    }

    // Batched energies with fixed temperature and volume. Expand only
    // state coordinates; each composition row remains an independent input.
    py::object batch_energy(const std::string& task, const Tensor& t, const Tensor& y,
                            const Tensor& x, py::object replay) const {
        const auto eligible = [](const Tensor& a) {
            return a.is_cpu() && a.scalar_type() == at::kDouble && a.has_storage() &&
                   a.layout() == at::kStrided && !a._is_zerotensor();
        };
        if ((task != "psir" && task != "extensive") || !eligible(t) || !eligible(y) ||
            !eligible(x) || t.requires_grad() || y.requires_grad() || !x.requires_grad() ||
            x.dim() < 2 || x.size(-1) != static_cast<int64_t>(count) || x.numel() == 0)
            return py::none();
        const auto batch = x.sizes().slice(0, x.dim() - 1);
        if (!at::is_expandable_to(t.sizes(), batch) || !at::is_expandable_to(y.sizes(), batch))
            return py::none();

        auto values = dense_result(batch);
        auto rows = std::make_shared<EnergyRows>(x);
        TrackedState state{t,
                           y,
                           x,
                           weak_from_this(),
                           std::move(replay),
                           rows.get(),
                           values.mutable_data_ptr<double>()};
        {
            at::NoGradGuard guard;
            const auto coordinate = [&](const Tensor& value) {
                if (value.numel() == 1)
                    return Vector(values.numel(), read_scalar(value));
                return read_amounts(value.sizes() == batch ? value : value.expand(batch));
            };
            const auto temperatures = coordinate(t);
            const auto volumes = task == "psir" ? Vector{} : coordinate(y);
            const auto amounts = read_amounts(x);
            for (size_t i = 0; i < temperatures.size(); ++i) {
                const auto first = amounts.begin() + i * count;
                const double volume = task == "psir" ? 1. : volumes[i];
                if (compute(task, temperatures[i], volume, Vector(first, first + count), true, true,
                            &state)
                        .is_none())
                    return py::none();
            }
        }
        std::shared_ptr<BatchEnergyPullback> node(
            new BatchEnergyPullback(t, y, x, weak_from_this(), std::move(state.replay), rows),
            torch::autograd::deleteNode);
        torch::autograd::set_history(values, node);
        return py::cast(values);
    }

    py::object operators(const std::string& task, const Tensor& t, const Tensor& y, const Tensor& x,
                         py::object replay, const py::dict& source) const {
        const bool product = task == "psir_hvp";
        if (t.scalar_type() != at::kDouble || y.scalar_type() != at::kDouble ||
            x.scalar_type() != at::kDouble ||
            !current(source, needs_heat_capacity(task) || single_energy(task)))
            return py::none();
        if (!t.is_cpu() || !x.is_cpu() || !y.is_cpu() || t.dim() || x.dim() != 1 ||
            x.numel() != static_cast<int64_t>(count) || x._is_zerotensor() ||
            y.dim() != (product ? 1 : 0) || (product && y.numel() != x.numel()) ||
            !x.has_storage() || !y.has_storage())
            return py::none();
        PropertyResults output;
        output.tensors = true;
        if (task == "psir_hessian")
            output.matrix_size = static_cast<int64_t>(count);
        if (task == "alpha_hessian" || task == "pressure_hessian")
            output.matrix_size = 2;
        if (!replay.is_none())
            output.node = std::shared_ptr<PropertyPullback>(
                new PropertyPullback(task, t, y, x, weak_from_this(), std::move(replay)),
                torch::autograd::deleteNode);
        const double temperature = read_scalar(t);
        if (product) {
            const auto direction = y._is_zerotensor() ? Vector(count) : read_amounts(y);
            return density_hvp(temperature, read_amounts(x), direction, output);
        }
        return compute(task, temperature, task == "psir_hessian" ? 1. : read_scalar(y),
                       read_amounts(x), false, true, nullptr, nullptr, output);
    }

    at::Tensor hessian(const std::string& task, const at::Tensor& t, const at::Tensor& y,
                       const at::Tensor& x) const {
        if (!t.is_cpu() || !y.is_cpu() || !x.is_cpu() || t.dim() || y.dim() || x.dim() != 1 ||
            x._is_zerotensor() || x.numel() != static_cast<int64_t>(count)) {
            throw py::value_error("Invalid scalar Helmholtz Hessian inputs");
        }
        auto fractions = read_amounts(x);
        const double total = mole_total(fractions);
        for (double& fraction : fractions) {
            fraction /= total;
        }
        const auto values = curvature(task, t.item<double>(), y.item<double>(), fractions, total,
                                      x.requires_grad());
        const int64_t size = 2 + (x.requires_grad() ? x.numel() : 0);
        return at::tensor(values, t.options()).reshape({size, size});
    }

    // Check the state and live tables during the same Python call that
    // creates the graph. A stale cache must go through the regular adapter.
    py::object cached_scalar(const std::string& task, const at::Tensor& t, const at::Tensor& y,
                             const at::Tensor& x, py::object replay, const py::dict& source) const {
        if (t.dim() || y.dim() || x.dim() != 1 || t.scalar_type() != at::kDouble ||
            y.scalar_type() != at::kDouble || x.scalar_type() != at::kDouble ||
            !current(source, false)) {
            return py::none();
        }
        return tracked(task, t, y, x, std::move(replay));
    }

    py::object tracked(const std::string& task, const at::Tensor& t, const at::Tensor& y,
                       const at::Tensor& x, py::object replay) const {
        if (!t.is_cpu() || !y.is_cpu() || !x.is_cpu() || t.dim() || y.dim() || x.dim() != 1 ||
            x._is_zerotensor() || x.numel() != static_cast<int64_t>(count)) {
            return py::none();
        }
        TrackedState state{t, y, x, weak_from_this(), std::move(replay)};
        return compute(task, read_scalar(t), task == "psir" ? 1. : read_scalar(y), read_amounts(x),
                       true, x.requires_grad(), &state);
    }
#else
    struct TrackedState;
#endif

  private:
    py::object compute(const std::string& task, double temperature, double input, Vector x,
                       bool gradient, bool want_x, TrackedState* state = nullptr,
                       const Vector* direction = nullptr,
                       const PropertyResults& output = {}) const {
        if (x.size() != count || !(temperature > 0 && input > 0)) {
            return py::none();
        }
        const bool properties = task == "properties";
        const bool physical_mu = task == "chemical_potentials";
        const bool density_energy = task == "psir" || properties;
        const bool extensive = task == "extensive" || task == "mu" || physical_mu ||
                               task == "psir_hessian" || density_energy;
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
            return py::float_(ideal_mixture<IdealRequest::Value>(temperature, rho, x).value);
        }
        const bool log_phi = task == "log_phi";
        const bool need_x =
            (gradient && want_x) || task == "mu" || physical_mu || properties || log_phi;
        const bool pressure = task == "pressure", derivative = pressure || task == "delta";
        const Reduction tr(x, tc, tc_pair, bt, gt, false, need_x);
        const Reduction vr(x, rhoc, volume_pair, bv, gv, true, need_x);
        // Kunz & Wagner (2012), Eq. (11), Neumann et al. (2023), Eq. (4).
        const double tau = tr.value / temperature, delta = rho * vr.value;
        if (!(tau > 0 && delta > 0) || (delta == 1 && tau == 1)) {
            return py::none();
        }
        if (task == "alpha_hessian" || task == "pressure_hessian" || task == "psir_hessian") {
            return output(
                curvature(task, temperature, input, x, total, task == "psir_hessian", direction));
        }
        Vector dx(need_x ? count : 0);
        const bool single = single_energy(task);
        Jet a;
#ifdef TORCH_FLASH_AUTOGRAD
        std::shared_ptr<ResidualSlopes> saved;
        if (state && want_x) {
            saved = std::make_shared<ResidualSlopes>(count);
            a = derivative ? residual.evaluate<3>(x, delta, tau, &dx, true, &saved->mixed)
                           : residual.evaluate<2>(x, delta, tau, &dx, false, &saved->mixed);
            saved->jet = a;
            const bool energy_only = (density_energy || task == "extensive") &&
                                     !state->t.requires_grad() && !state->y.requires_grad();
            if (!energy_only)
                saved->explicit_dx = dx;
            saved->task = task;
            saved->temperature = temperature;
            saved->coordinate = input;
        } else
#endif
            if (state && !want_x) {
            // For fixed composition the two-variable Hessian costs three scalars.
            // Obtain it while the pure and departure terms are in registers.
            a = derivative ? residual.evaluate<3>(x, delta, tau)
                           : residual.evaluate<2>(x, delta, tau);
        } else if (properties) {
            // One residual pass supplies energy, pressure, both pressure
            // derivatives and the explicit composition part of each potential.
            a = residual.evaluate<2>(x, delta, tau, &dx);
        } else if (single) {
            a = task == "helmholtz" ? residual.evaluate<0>(x, delta, tau)
                                    : residual.evaluate<1>(x, delta, tau);
        } else if (task == "alpha" || extensive || log_phi || task == "alpha_partials") {
            a = (gradient || need_x || task == "alpha_partials")
                    ? residual.evaluate<1>(x, delta, tau, need_x ? &dx : nullptr)
                    : residual.evaluate<0>(x, delta, tau);
            if (task == "alpha_partials") {
                return output.fields(a.value, -tau * a.tau / temperature, a.delta * vr.value);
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
            return output.fields(p, dp_dt, dp_drho);
        }
        if (single || needs_heat_capacity(task)) {
            ThermalTerms ideal_part;
            if (task == "molar")
                ideal_part = ideal_mixture<IdealRequest::Second>(temperature, rho, x);
            else if (!single)
                ideal_part = ideal_mixture<IdealRequest::CurvatureOnly>(temperature, rho, x);
            else if (task == "helmholtz" || task == "gibbs")
                ideal_part = ideal_mixture<IdealRequest::Value>(temperature, rho, x);
            else
                ideal_part = ideal_mixture<IdealRequest::First>(temperature, rho, x);

            // Kunz & Wagner (2012), Eqs. (8), (18)-(21) and Table B1.
            // The pressure work converts U to H and Helmholtz energy to G.
            const double alpha = ideal_part.value + a.value;
            const double slope = ideal_part.slope + tau * a.tau;
            const double helmholtz = R * temperature * alpha;
            const double entropy = R * (slope - alpha);
            const double internal = R * temperature * slope;
            const double enthalpy = internal + p / rho;
            const double gibbs = helmholtz + p / rho;
            if (single) {
                if (task == "helmholtz")
                    return output(helmholtz);
                if (task == "entropy")
                    return output(entropy);
                if (task == "internal_energy")
                    return output(internal);
                return output(task == "enthalpy" ? enthalpy : gibbs);
            }

            // Neumann et al. (2023), Table 1, Eqs. (12)-(14).
            const double cv = -R * (tau * tau * a.tt + ideal_part.curvature);
            if (task == "cv")
                return output(cv);
            const double cp = cv + temperature * dp_dt * dp_dt / (rho * rho * dp_drho);
            if (task == "heat")
                return output.fields(cv, cp, dp_drho);
            const double mass = std::inner_product(x.begin(), x.end(), molar_mass, 0.);
            const double sound = std::sqrt((cp / cv) * dp_drho / mass);
            if (task == "sound")
                return output(sound);
            return output.fields(helmholtz, entropy, internal, enthalpy, gibbs, p, dp_dt, dp_drho,
                                 cv, cp, sound);
        }

        const double amount = extensive ? total : 1.;
        const double reduced_value = pressure ? p : (derivative ? a.delta : amount * a.value);
        const double value = density_energy ? R * temperature * reduced_value : reduced_value;
        if (!need_x && !gradient) {
            return output(value);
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
                return output(dx);
            }
            for (auto& part : dx) {
                part =
                    extensive ? a.value + delta * a.delta + (part - mean) : (part - mean) / total;
            }
            if (task == "mu")
                return output(dx);
            if (properties || physical_mu) {
                for (double& part : dx)
                    part *= R * temperature;
                if (properties)
                    return output.fields(value, p, dx, dp_dt, dp_drho);
                return output(dx);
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

#ifdef TORCH_FLASH_AUTOGRAD
inline std::shared_ptr<const HelmholtzTables> SavedState::tables() const {
    auto owner = kernel.lock();
    if (!owner || !owner->current_buffers(callback())) {
        throw std::runtime_error("Helmholtz coefficients changed between forward and backward");
    }
    return owner;
}
#endif
} // namespace helmholtz

PYBIND11_MODULE(_torch_flash_helmholtz_v1, module) {
    using helmholtz::Kernel;
    using helmholtz::Vector;
#ifdef TORCH_FLASH_AUTOGRAD
    const auto torch = py::module_::import("torch");
    if (torch.attr("__version__").cast<std::string>() != TORCH_FLASH_AUTOGRAD ||
        torch.attr("_C").attr("_GLIBCXX_USE_CXX11_ABI").cast<bool>() != TORCH_FLASH_ABI) {
        throw py::import_error("Rebuild the Helmholtz extension for this PyTorch installation");
    }
#endif
    auto cls = py::class_<Kernel, std::shared_ptr<Kernel>>(module, "Kernel", py::module_local());
    cls.attr("supports_amount_product") = py::bool_(true);
    cls.attr("supports_density_energy") = py::bool_(true);
    cls.attr("supports_properties") = py::bool_(true);
    cls.attr("supports_molar") = py::bool_(true);
    cls.attr("supports_hessians") = py::bool_(true);
    cls.attr("equilibrium_density_policy") = py::str("outer-branches");
    cls.def(py::init<const py::dict&, size_t, bool, bool>())
        .def("current", &Kernel::current)
        .def("isotherm", &Kernel::isotherm)
        .def("outer_volumes", [](const Kernel& kernel, const py::array_t<double>& states,
                                 const std::string& phase) {
            return helmholtz::outer_volumes(kernel, kernel.ideal, kernel.count, states, phase);
        })
        .def("equilibrium", [](const Kernel& kernel, double t, double p, const Vector& feed,
                               Vector wilson, const std::string& mode, double tol, int limit) {
            if (feed.size() != kernel.count || wilson.size() != kernel.count)
                throw py::value_error("Inconsistent component count");
            return helmholtz::equilibrium_search(kernel, kernel.ideal, t, p, feed,
                                                  std::move(wilson), mode, tol, limit);
        })
        .def("equilibrium_jacobian", [](const Kernel& kernel, const py::array_t<double>& rows,
                                         const py::array_t<double>& state, bool split) {
            return helmholtz::equilibrium_jacobian(kernel, static_cast<int>(kernel.count), rows,
                                                    state, split);
        })
        .def("curvature_action", &Kernel::curvature_action, py::arg("task"), py::arg("temperature"),
             py::arg("coordinate"), py::arg("amounts"), py::arg("direction"),
             py::arg("amounts_only") = false)
        .def("density_hvp", [](const Kernel& k, double t, Vector x,
                               const Vector& d) { return k.density_hvp(t, std::move(x), d); })
        .def("evaluate", &Kernel::evaluate);
#ifdef TORCH_FLASH_AUTOGRAD
    cls.def("batch_energy", &Kernel::batch_energy);
    cls.def("operators", &Kernel::operators);
    cls.def("hessian", &Kernel::hessian);
    cls.def("tracked", &Kernel::tracked);
    cls.def("cached_scalar", &Kernel::cached_scalar);
#endif
}
