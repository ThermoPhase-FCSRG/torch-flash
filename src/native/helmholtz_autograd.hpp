#pragma once

// Optional LibTorch bridge. Keep the thermodynamic equations in the
// independent Helmholtz kernel and let PyTorch manage the input edges.
#include "helmholtz_response.hpp"
#include <ATen/EmptyTensor.h>
#include <ATen/ExpandUtils.h>
#include <ATen/LegacyVmapTransforms.h>
#include <ATen/ops/add.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/mul.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/tensor.h>
#include <c10/core/SafePyObject.h>
#include <c10/util/intrusive_ptr.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <torch/csrc/PyInterpreter.h>
#include <torch/csrc/autograd/edge.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/csrc/autograd/saved_variable.h>
#include <type_traits>
#include <utility>

namespace helmholtz {
namespace py = pybind11;
using at::Tensor;
using torch::autograd::SavedVariable;
using torch::autograd::variable_list;

// Match the installed LibTorch edge ownership model. Older shared-pointer
// builds require their own deleter to release deep graphs iteratively.
using NodeHandle = decltype(torch::autograd::Edge::function);

template <class Pullback, class... Args> NodeHandle make_pullback(Args&&... args) {
    if constexpr (std::is_base_of_v<c10::intrusive_ptr_target, Pullback>) {
        return c10::make_intrusive<Pullback>(std::forward<Args>(args)...);
    } else {
        // Argument-dependent lookup finds deleteNode only in the legacy API.
        return std::shared_ptr<Pullback>(new Pullback(std::forward<Args>(args)...),
                                         [](Pullback* node) { deleteNode(node); });
    }
}

// The tracked scalar bridge already checks device, precision and shape.
// Allocate an ordinary result once, then attach the explicit autograd
// edge. Transformed seeds still use the ATen operations below.
inline Tensor dense_result(at::IntArrayRef shape) {
    return Tensor(at::detail::empty_cpu(shape, at::kDouble));
}

inline Tensor scalar_result(double value) {
    auto result = dense_result({});
    *result.mutable_data_ptr<double>() = value;
    return result;
}

// torch.frombuffer can expose contiguous doubles at an unaligned
// byte offset. memcpy preserves the scalar bits on every CPU.
inline double read_scalar(const Tensor& value) {
    if (!value.has_storage() || value.is_neg() || value._is_zerotensor())
        return value.item<double>();
    double result;
    std::memcpy(&result, value.const_data_ptr<double>(), sizeof(result));
    return result;
}

inline Vector read_amounts(const Tensor& x) {
    const auto feed = x.is_neg() ? x.resolve_neg().contiguous() : x.contiguous();
    Vector values(feed.numel());
    std::memcpy(values.data(), feed.const_data_ptr<double>(), values.size() * sizeof(double));
    return values;
}

inline bool plain_seed(const Tensor& g, const Tensor& reference) {
    return g.is_cpu() && g.key_set() == reference.key_set() && g.has_storage() &&
           !g._is_zerotensor() && !g.is_neg() && g.scalar_type() == at::kDouble && g.dim() == 0 &&
           !g._fw_grad(0).defined();
}

struct Kernel;
using KernelHandle = std::weak_ptr<const Kernel>;

struct FixedCurvature {
    double tt = 0, ty = 0, yy = 0;
};

// At fixed x the second axis is rho (alpha, alpha_delta), molar volume
// (pressure) or total volume (extensive energy). Differentiate the reducing
// coordinates in Kunz & Wagner (2012), Eq. (11), Neumann et al. (2023), Eq. (4).
inline FixedCurvature fixed_curvature(const std::string& task, const Jet& a, double temperature,
                                      double y, double rho, double amount, double gas, double delta,
                                      double tau) {
    if (task == "psir") {
        // At fixed concentrations Psi^r = R T rho alpha^r. The terms
        // containing alpha_tau cancel in the second T derivative.
        return {gas * rho / temperature * tau * tau * a.tt, 0., 0.};
    }
    if (task == "pressure") {
        // Kunz & Wagner (2012), Eq. (18), Neumann et al. (2023), Eq. (11).
        // Combine the alpha_dt terms before evaluating P_TT to avoid cancellation.
        const double d2 = delta * delta;
        return {gas * rho / temperature * delta * tau * tau * a.dtt,
                -gas * rho * rho *
                    (1 + 2 * delta * a.delta + d2 * a.dd - tau * (2 * delta * a.dt + d2 * a.ddt)),
                gas * temperature * rho * rho * rho *
                    (2 + 6 * delta * a.delta + 6 * d2 * a.dd + d2 * delta * a.ddd)};
    }
    const bool derivative = task == "delta", extensive = task == "extensive";
    const double fd = derivative ? a.dd : a.delta, ft = derivative ? a.dt : a.tau;
    const double fdd = derivative ? a.ddd : a.dd, fdt = derivative ? a.ddt : a.dt;
    const double ftt = derivative ? a.dtt : a.tt;
    const double delta_y = extensive ? -delta / y : delta / y;
    return {amount * tau * (2 * ft + tau * ftt) / (temperature * temperature),
            -amount * tau * fdt * delta_y / temperature,
            amount * (fdd * delta_y * delta_y + (extensive ? 2 * fd * delta / (y * y) : 0.))};
}

// A derivative graph can reuse the saved input edges. Keeping one set
// of SavedVariables preserves tensor version checks and avoids packing
// the same inputs twice for a single forward evaluation.
struct SavedState {
    SavedVariable temperature, coordinate, amounts;
    // The Python replay object owns the exact kernel for this forward.
    // Lock its native handle under the GIL instead of converting a Python
    // object back into a C++ reference in each reverse pass.
    KernelHandle kernel;
    c10::SafePyObject replay;
    SavedState(const Tensor& t, const Tensor& y, const Tensor& x, KernelHandle owner,
               py::object callback)
        : temperature(t, false), coordinate(y, false), amounts(x, false), kernel(std::move(owner)),
          replay(callback.release().ptr(), getPyInterpreter()) {}

    py::handle callback() const {
        return replay.ptr(getPyInterpreter());
    }

    std::shared_ptr<const HelmholtzTables> tables() const;
};

inline Tensor vector_result(const Vector& values, int64_t dimension = 0) {
    auto result = dimension ? dense_result({dimension, dimension})
                            : dense_result({static_cast<int64_t>(values.size())});
    TORCH_CHECK(result.numel() == static_cast<int64_t>(values.size()),
                "Unexpected Helmholtz result size");
    std::memcpy(result.mutable_data_ptr<double>(), values.data(), values.size() * sizeof(double));
    return result;
}

// Explicit property derivatives are themselves differentiable outputs.
// Their VJP can require third or higher derivatives. Rebuild only that
// graph on demand, retaining the original arguments and table versions.
class PropertyPullback final : public torch::autograd::Node {
    std::unique_ptr<SavedState> inputs;
    const std::string task;

    // Only the terminal reverse pass may consume ordinary numeric
    // cotangents. A transformed seed or create_graph needs a tensor VJP.
    bool native(const Tensor& t, const variable_list& weights) const {
        if (at::GradMode::is_enabled() ||
            (task != "psir_hvp" && task != "properties" && task != "mu" &&
             task != "chemical_potentials" && task != "partials" && task != "alpha_partials"))
            return false;
        return std::all_of(weights.begin(), weights.end(), [&](const Tensor& w) {
            return !w.defined() ||
                   (w.key_set() == t.key_set() && w.has_storage() && !w._is_zerotensor() &&
                    w.scalar_type() == at::kDouble && !w._fw_grad(0).defined());
        });
    }

    PropertyAdjoints contract(const HelmholtzTables& tables, double temperature,
                              const Tensor& coordinate, Vector x,
                              const variable_list& weights) const {
        const auto number = [&](size_t i) {
            return weights[i].defined() ? read_scalar(weights[i]) : 0.;
        };
        const auto vector = [&](size_t i) {
            return weights[i].defined() ? read_amounts(weights[i]) : Vector(x.size());
        };
        if (task == "psir_hvp")
            return product_pullback(tables, temperature, x, read_amounts(coordinate), vector(0));
        if (task == "properties")
            return properties_pullback(tables, temperature, x,
                                       {number(0), number(1), number(3), number(4), vector(2)});
        const double y = read_scalar(coordinate);
        if (task == "alpha_partials")
            return alpha_pullback(tables, temperature, y, x, number(0), number(1), number(2));
        if (task == "partials") {
            Vector c = x;
            const double total = mole_total(x);
            for (double& entry : c)
                entry = y * (entry / total);
            auto result =
                properties_pullback(tables, temperature, c,
                                    {0., number(0), number(1), number(2), Vector(x.size())}, true);
            project_concentration_gradient(result, y, x);
            result.coordinate += *tables.gas * (temperature * number(0) + number(1));
            return result;
        }
        return potential_pullback(tables, temperature, y, x, vector(0), task == "mu");
    }

  public:
    PropertyPullback(const std::string& task, const Tensor& t, const Tensor& y, const Tensor& x,
                     KernelHandle owner, py::object callback)
        : Node(torch::autograd::collect_next_edges(t, y, x)),
          inputs(std::make_unique<SavedState>(t, y, x, std::move(owner), std::move(callback))),
          task(task) {}

    variable_list apply(variable_list&& weights) override {
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(inputs, torch::autograd::ERR_BACKWARD_TWICE);
        const auto t = inputs->temperature.unpack(), y = inputs->coordinate.unpack(),
                   x = inputs->amounts.unpack();
        py::gil_scoped_acquire gil;
        variable_list result(3);
        if (native(t, weights) && !y._is_zerotensor()) {
            auto g = contract(*inputs->tables(), read_scalar(t), y, read_amounts(x), weights);
            if (task_should_compute_output(0))
                result[0] = scalar_result(g.temperature);
            if (task_should_compute_output(1))
                result[1] =
                    task == "psir_hvp" ? vector_result(g.direction) : scalar_result(g.coordinate);
            if (task_should_compute_output(2))
                result[2] = vector_result(g.amounts);
            return result;
        }
        auto gradients = inputs->callback()(t, y, x, weights).cast<py::tuple>();
        for (size_t i = 0; i < result.size(); ++i)
            if (task_should_compute_output(i) && !gradients[i].is_none())
                result[i] = gradients[i].cast<Tensor>();
        return result;
    }

    void release_variables() override {
        std::lock_guard<std::mutex> lock(mutex_);
        inputs.reset();
    }
};

class StateNode : public torch::autograd::Node {
  protected:
    std::shared_ptr<SavedState> inputs;
    const FixedCurvature fixed;
    std::shared_ptr<const ResidualSlopes> saved;

    // With fixed T and coordinate there is just one outgoing edge and
    // one incoming direction for the derivative node. Keep the full
    // state in SavedVariable for version checks, hooks and graph replay.
    static torch::autograd::edge_list state_edges(const Tensor& t, const Tensor& y,
                                                  const Tensor& x) {
        if (!t.requires_grad() && !y.requires_grad())
            return torch::autograd::collect_next_edges(x);
        return torch::autograd::collect_next_edges(t, y, x);
    }

    // The active axes are either (T, y, x) or just (x).
    size_t first_axis() const {
        return 3 - num_outputs();
    }

    bool needs(size_t axis) const {
        return axis >= first_axis() && task_should_compute_output(axis - first_axis());
    }

    StateNode(const Tensor& t, const Tensor& y, const Tensor& x, KernelHandle owner,
              py::object callback, FixedCurvature fixed,
              std::shared_ptr<const ResidualSlopes> saved)
        : Node(state_edges(t, y, x)),
          inputs(std::make_shared<SavedState>(t, y, x, std::move(owner), std::move(callback))),
          fixed(fixed), saved(std::move(saved)) {}

    explicit StateNode(const StateNode& parent)
        : Node(torch::autograd::edge_list(parent.next_edges())), inputs(parent.inputs),
          fixed(parent.fixed), saved(parent.saved) {}

    void release_variables() override {
        std::lock_guard<std::mutex> lock(mutex_);
        inputs.reset();
        saved.reset();
    }
};

// All three partials share one node. For active amounts the direction
// becomes known only on the second backward. Until then we need just
// the input state, the slopes and the checked coefficient tables.
class HessianPullback final : public StateNode {
    const double scale;

  public:
    HessianPullback(const StateNode& parent, double scale) : StateNode(parent), scale(scale) {}

    variable_list apply(variable_list&& directions) override {
        variable_list result(num_outputs());
        const Tensor absent;
        const auto& a = first_axis() == 0 ? directions[0] : absent;
        const auto& b = first_axis() == 0 ? directions[1] : absent;
        const auto& c = directions.back();
        if (!a.defined() && !b.defined() && !c.defined()) {
            return result;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(inputs, torch::autograd::ERR_BACKWARD_TWICE);
        const auto t = inputs->temperature.unpack(), y = inputs->coordinate.unpack(),
                   x = inputs->amounts.unpack();
        if (at::GradMode::is_enabled()) {
            // The next differentiation needs a graph of this Hessian action.
            py::gil_scoped_acquire gil;
            auto call = inputs->callback();
            auto values = call(t, y, x, py::none(), py::make_tuple(a, b, c)).cast<py::tuple>();
            for (size_t i = 0; i < result.size(); ++i) {
                auto value = values[i + first_axis()];
                if (!value.is_none()) {
                    result[i] = value.cast<Tensor>();
                    if (scale != 1.)
                        result[i] = at::mul(result[i], scale);
                }
            }
            return result;
        }
        if (!saved) {
            for (int i = 0; i < 2; ++i) {
                if (!needs(i))
                    continue;
                const double ht = scale * (i == 0 ? fixed.tt : fixed.ty);
                const double hy = scale * (i == 0 ? fixed.ty : fixed.yy);
                if ((!a.defined() || plain_seed(a, t)) && (!b.defined() || plain_seed(b, t))) {
                    const double da = a.defined() ? read_scalar(a) : 0.;
                    const double db = b.defined() ? read_scalar(b) : 0.;
                    result[i] = scalar_result(ht * da + hy * db);
                } else {
                    if (a.defined())
                        result[i] = at::mul(a, ht);
                    if (b.defined()) {
                        auto term = at::mul(b, hy);
                        result[i] = a.defined() ? at::add(result[i], term) : term;
                    }
                }
            }
            return result;
        }
        py::gil_scoped_acquire gil;
        const auto tables = inputs->tables();
        const auto& task = saved->task;
        const Vector& fractions = saved->fractions;
        const double total = saved->total;
        const double temp = saved->temperature, coord = saved->coordinate;
        // Preserve forward-mode tangents and tensor wrappers. The
        // ordinary path can read a seed directly. For other transforms,
        // stream one column at a time and let ATen apply the weights.
        const auto wrapped_seed = [&](const Tensor& v) {
            return v.defined() && !at::isBatchedTensor(v) &&
                   (v.key_set() != t.key_set() || !v.has_storage() || v._is_zerotensor() ||
                    v._fw_grad(0).defined());
        };
        if (first_axis() == 2 && !at::isBatchedTensor(c) && !wrapped_seed(c) && !c.is_neg() &&
            c.is_contiguous() && c.scalar_type() == at::kDouble &&
            reinterpret_cast<std::uintptr_t>(c.const_data_ptr()) % alignof(double) == 0) {
            const auto size = static_cast<int64_t>(fractions.size());
            TORCH_CHECK(c.numel() == size, "Invalid Helmholtz seed size");
            result.back() = dense_result({size});
            tables->write_amount_product(
                task, temp, coord, fractions, total, c.const_data_ptr<double>(),
                result.back().mutable_data_ptr<double>(), saved.get(), scale);
            return result;
        }

        Vector seed(fractions.size() + 2);
        const auto product = [&]() {
            auto row = first_axis() == 2 ? tables->amount_product(task, temp, coord, fractions,
                                                                  total, seed, saved.get())
                                         : tables->curvature(task, temp, coord, fractions, total,
                                                             true, &seed, saved.get());
            if (scale != 1.)
                for (auto& entry : row)
                    entry *= scale;
            return row;
        };

        if (std::any_of(directions.begin(), directions.end(), wrapped_seed)) {
            const Tensor amounts_seed = c.defined() && c.is_sparse() ? c.to_dense() : c;
            Tensor accumulated;
            for (size_t j = 0; j < seed.size(); ++j) {
                const auto& source = j < 2 ? (j == 0 ? a : b) : amounts_seed;
                if (!source.defined())
                    continue;
                seed[j] = 1.;
                // tensor(ArrayRef) writes through a raw data pointer, which
                // a forward-mode wrapper need not expose. Copy an ordinary
                // view before applying the transformed cotangent.
                auto data = product();
                auto column = at::from_blob(data.data(), {static_cast<int64_t>(data.size())},
                                            t.options().layout(at::kStrided))
                                  .clone();
                seed[j] = 0.;
                auto term = at::mul(column, j < 2 ? source : source.select(0, j - 2));
                accumulated = accumulated.defined() ? at::add(accumulated, term) : term;
            }
            for (int i = 0; i < 3; ++i) {
                if (needs(i))
                    result[i - first_axis()] =
                        i == 2 ? accumulated.slice(0, 2) : accumulated.select(0, i);
            }
        } else if (std::any_of(directions.begin(), directions.end(), [](const Tensor& v) {
                       return v.defined() && at::isBatchedTensor(v);
                   })) {
            // autograd.grad(..., is_grads_batched=True) wraps a leading
            // direction axis. Process one seed at a time, then restore the
            // wrapper so downstream operations retain their batch semantics.
            const bool amounts_only = !a.defined() && !b.defined() && !needs(0) && !needs(1);
            auto seeds = amounts_only ? c
                                      : at::cat({a.defined() ? a.reshape({1}) : t.new_zeros({1}),
                                                 b.defined() ? b.reshape({1}) : y.new_zeros({1}),
                                                 c.defined() ? c : x.new_zeros(x.sizes())});
            auto view = at::MultiBatchVmapTransform::logicalToPhysical(seeds);
            auto plain = view.tensor().resolve_neg().contiguous();
            auto values = at::empty(plain.sizes(), x.options());
            const auto* in = plain.const_data_ptr<double>();
            auto* out = values.mutable_data_ptr<double>();
            const auto width = plain.size(-1);
            const size_t start = amounts_only ? 2 : 0;
            TORCH_CHECK(width == static_cast<int64_t>(seed.size() - start),
                        "Invalid Helmholtz seed size");
            for (int64_t offset = 0; offset < plain.numel(); offset += width) {
                std::memcpy(seed.data() + start, in + offset, width * sizeof(double));
                auto row = product();
                std::copy(row.begin() + start, row.end(), out + offset);
            }
            auto wrapped = view.getPhysicalToLogicalMap().apply(values);
            if (amounts_only) {
                result.back() = wrapped;
                return result;
            }
            for (int i = 0; i < 3; ++i) {
                if (needs(i))
                    result[i - first_axis()] = i == 2 ? wrapped.slice(0, 2) : wrapped.select(0, i);
            }
        } else {
            if (a.defined())
                seed[0] = a.item<double>();
            if (b.defined())
                seed[1] = b.item<double>();
            if (c.defined()) {
                const auto tangent = c.is_neg() ? c.resolve_neg().contiguous() : c.contiguous();
                TORCH_CHECK(tangent.numel() == static_cast<int64_t>(fractions.size()),
                            "Invalid Helmholtz seed size");
                std::memcpy(seed.data() + 2, tangent.const_data_ptr<double>(),
                            fractions.size() * sizeof(double));
            }
            auto values = product();
            for (int i = 0; i < 2; ++i) {
                if (needs(i))
                    result[i] = scalar_result(values[i]);
            }
            if (needs(2)) {
                result.back() = dense_result({static_cast<int64_t>(fractions.size())});
                std::memcpy(result.back().mutable_data_ptr<double>(), values.data() + 2,
                            fractions.size() * sizeof(double));
            }
        }
        return result;
    }
};

class ScalarPullback final : public StateNode {
    const double dt, dy;
    Vector dx;

    // Make just one tensor for the requested partial. A constant seed
    // needs no extra multiply node, even for a graph of the gradient.
    Tensor amount_gradient(double seed) const {
        auto gradient = dense_result({static_cast<int64_t>(dx.size())});
        auto* values = gradient.mutable_data_ptr<double>();
        for (size_t i = 0; i < dx.size(); ++i)
            values[i] = seed * dx[i];
        return gradient;
    }

    // A transformed seed may cause ATen factories to return a wrapper
    // without storage. Copy the native values before applying the seed.
    Tensor wrapped_gradient(const Tensor& x) {
        return at::from_blob(dx.data(), {static_cast<int64_t>(dx.size())}, x.options()).clone();
    }

  public:
    ScalarPullback(const Tensor& t, const Tensor& y, const Tensor& x, double dt, double dy,
                   Vector composition_gradient, FixedCurvature fixed,
                   std::shared_ptr<const ResidualSlopes> saved, KernelHandle owner,
                   py::object callback)
        : StateNode(t, y, x, std::move(owner), std::move(callback), fixed, std::move(saved)),
          dt(dt), dy(dy), dx(std::move(composition_gradient)) {}

    variable_list apply(variable_list&& gradients) override {
        variable_list result(num_outputs());
        const auto& g = gradients[0];
        // A branch with no incoming gradient contributes nothing to its inputs.
        if (!g.defined()) {
            return result;
        }
        // Unpacking checks tensor versions and honors saved-tensor hooks,
        // even when the first-order pullback only needs the analytic slopes.
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(inputs, torch::autograd::ERR_BACKWARD_TWICE);
        const auto t = inputs->temperature.unpack(), y = inputs->coordinate.unpack(),
                   x = inputs->amounts.unpack();
        if (at::GradMode::is_enabled()) {
            {
                py::gil_scoped_acquire gil;
                inputs->tables();
            }
            // Constant scalar seeds can be folded into both pullbacks.
            // A variable or wrapped seed must retain its own autograd edge.
            const bool fold = !g.requires_grad() && plain_seed(g, t);
            const double scale = fold ? read_scalar(g) : 1.;
            if (needs(0))
                result[0] = scalar_result(scale * dt);
            if (needs(1))
                result[1] = scalar_result(scale * dy);
            if (needs(2))
                result.back() = fold ? amount_gradient(scale) : wrapped_gradient(x);
            auto node = make_pullback<HessianPullback>(*this, scale);
            torch::autograd::set_history(result, node);
            if (!fold) {
                for (auto& part : result) {
                    if (part.defined())
                        part = at::mul(part, g);
                }
            }
            return result;
        }

        const bool plain = plain_seed(g, t);
        const double seed = plain ? read_scalar(g) : 1.;
        if (needs(0))
            result[0] = plain ? scalar_result(seed * dt) : at::mul(g, dt);
        if (needs(1))
            result[1] = plain ? scalar_result(seed * dy) : at::mul(g, dy);
        if (needs(2))
            result.back() = plain ? amount_gradient(seed) : at::mul(g, wrapped_gradient(x));
        return result;
    }
};

// The last axis of each independent row is an amount or concentration
// vector. Only that axis is active. Store the same O(C) slopes as for a
// single state and use one graph edge for the entire batch.
struct EnergyRows {
    Tensor gradient;
    std::vector<std::shared_ptr<const ResidualSlopes>> slopes;

    explicit EnergyRows(const Tensor& x) : gradient(dense_result(x.sizes())) {
        slopes.reserve(x.numel() / x.size(-1));
    }
};

class BatchHessianPullback final : public StateNode {
    std::shared_ptr<const EnergyRows> rows;
    Tensor scale;

  public:
    BatchHessianPullback(const StateNode& parent, std::shared_ptr<const EnergyRows> rows,
                         Tensor scale)
        : StateNode(parent), rows(std::move(rows)), scale(std::move(scale)) {}

    variable_list apply(variable_list&& directions) override {
        const auto& seed = directions.front();
        if (!seed.defined())
            return {Tensor()};
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(inputs, torch::autograd::ERR_BACKWARD_TWICE);
        const auto t = inputs->temperature.unpack(), y = inputs->coordinate.unpack(),
                   x = inputs->amounts.unpack();
        py::gil_scoped_acquire gil;
        const auto tables = inputs->tables();
        if (at::GradMode::is_enabled() || seed.key_set() != x.key_set() ||
            seed.scalar_type() != at::kDouble || !seed.has_storage() || seed._is_zerotensor() ||
            seed._fw_grad(0).defined()) {
            return {inputs->callback().attr("batch_product")(t, y, x, seed, scale).cast<Tensor>()};
        }

        TORCH_CHECK(seed.sizes() == rows->gradient.sizes(), "Invalid Helmholtz batch direction");
        const Vector tangent = read_amounts(seed);
        const auto* d = tangent.data();
        auto result = dense_result(seed.sizes());
        auto* out = result.mutable_data_ptr<double>();
        const auto* weights = scale.defined() ? scale.const_data_ptr<double>() : nullptr;
        for (const auto& row : rows->slopes) {
            tables->write_amount_product(row->task, row->temperature, row->coordinate,
                                         row->fractions, row->total, d, out, row.get(),
                                         weights ? *weights++ : 1.);
            d += row->fractions.size();
            out += row->fractions.size();
        }
        return {result};
    }

    void release_variables() override {
        std::lock_guard<std::mutex> lock(mutex_);
        inputs.reset();
        rows.reset();
        scale.reset();
    }
};

class BatchEnergyPullback final : public StateNode {
    std::shared_ptr<const EnergyRows> rows;

  public:
    BatchEnergyPullback(const Tensor& t, const Tensor& y, const Tensor& x, KernelHandle owner,
                        py::object callback, std::shared_ptr<const EnergyRows> rows)
        : StateNode(t, y, x, std::move(owner), std::move(callback), {}, nullptr),
          rows(std::move(rows)) {}

    variable_list apply(variable_list&& weights) override {
        const auto& seed = weights.front();
        if (!seed.defined())
            return {Tensor()};
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(inputs, torch::autograd::ERR_BACKWARD_TWICE);
        inputs->temperature.unpack();
        inputs->coordinate.unpack();
        inputs->amounts.unpack();
        const Tensor weight = seed.is_sparse() ? seed.to_dense() : seed;
        if (!at::GradMode::is_enabled())
            return {at::mul(rows->gradient, weight.unsqueeze(-1))};
        {
            py::gil_scoped_acquire gil;
            inputs->tables();
        }

        // Fold ordinary row weights into both pullbacks, as in the scalar
        // case. Preserve a distinct edge for differentiable or mapped seeds.
        const bool fold = !weight.requires_grad() && weight.key_set() == rows->gradient.key_set() &&
                          !weight._fw_grad(0).defined() && weight.has_storage() &&
                          weight.scalar_type() == at::kDouble;
        Tensor gradient =
            fold ? at::mul(rows->gradient, weight.unsqueeze(-1)) : rows->gradient.clone();
        auto scale = fold ? weight.clone(at::MemoryFormat::Contiguous) : Tensor();
        auto node = make_pullback<BatchHessianPullback>(*this, rows, std::move(scale));
        torch::autograd::set_history(gradient, node);
        return {fold ? gradient : at::mul(gradient, weight.unsqueeze(-1))};
    }

    void release_variables() override {
        std::lock_guard<std::mutex> lock(mutex_);
        inputs.reset();
        rows.reset();
    }
};

struct TrackedState {
    const Tensor &t, &y, &x;
    KernelHandle kernel;
    py::object replay;
    EnergyRows* rows = nullptr;
    double* values = nullptr;

    py::object attach(double value, double dt, double dy, Vector dx, FixedCurvature fixed,
                      std::shared_ptr<const ResidualSlopes> saved) {
        if (rows) {
            const auto i = rows->slopes.size();
            values[i] = value;
            std::copy(dx.begin(), dx.end(),
                      rows->gradient.mutable_data_ptr<double>() + i * dx.size());
            rows->slopes.push_back(std::move(saved));
            return py::bool_(true);
        }
        auto output = scalar_result(value);
        auto node = make_pullback<ScalarPullback>(t, y, x, dt, dy, std::move(dx), fixed,
                                                  std::move(saved), std::move(kernel),
                                                  std::move(replay));
        torch::autograd::set_history(output, node);
        return py::cast(output);
    }
};
} // namespace helmholtz
