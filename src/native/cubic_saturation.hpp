// Cubic bubble, dew and local phase-transition corrections.
#pragma once

// Michelsen (1980), Fluid Phase Equilibria 4, 1-10, Eq. (18).
// The last specification fixes T or one ln(K_i). A local phase-transition
// solve instead eliminates closure with n-1 incipient composition logits.
Array saturation(const Array& feed, const Array& tc, const Array& pc, const Array& omega,
                 const Array& kij, const Array& lij, py::tuple constants,
                 const Array& initial, const Array& lower, const Array& upper,
                 const Array& coordinates, int controlled, bool bubble, int substitutions,
                 double tolerance, int limit, const std::string& parent_root,
                 const std::string& incipient_root, double short_tie_line) {
    require(feed.ndim() == 1 && feed.size() >= 2 &&
            feed.size() <= std::sqrt(std::numeric_limits<int>::max()));
    const int n = static_cast<int>(feed.size());
    const bool vary_temperature = controlled >= 0;
    const bool logits = initial.size() == n;
    const int size = logits ? n : n + 1 + vary_temperature;
    require(initial.ndim() == 1 && initial.size() == size && lower.size() == size &&
            upper.size() == size && constants.size() == 7 && controlled < n &&
            (!logits || (!vary_temperature && substitutions == 0)) && limit > 0 && tolerance > 0);
    // Scalar coordinates correct one point. A vector starts at the
    // supplied seed and requests each subsequent point in traversal order.
    const bool trace = coordinates.ndim() == 1;
    require(coordinates.ndim() == 0 || (trace && coordinates.size() >= 2 && !logits));
    double specification = *coordinates.data();
    auto root = [](const std::string& name) {
        if (name == "liquid") return Root::liquid;
        if (name == "vapor") return Root::vapor;
        require(name == "stable");
        return Root::stable;
    };
    const Root first = root(parent_root), second = root(incipient_root);
    const double sign = bubble ? 1. : -1.;
    Vector parent(n), incipient(n);
    for (int i = 0; i < n; ++i) parent[i] = feed.at(i);
    Eigen::VectorXd values(size), lo(size), hi(size);
    for (int i = 0; i < size; ++i) {
        lo[i] = lower.at(i);
        hi[i] = upper.at(i);
        require(lo[i] <= hi[i]);
        values[i] = std::clamp(initial.at(i), lo[i], hi[i]);
    }
    auto evaluate = [&](const Eigen::VectorXd& q, Eigen::MatrixXd* jacobian) {
        const double t = vary_temperature ? std::exp(q[n + 1]) : specification;
        const double p = std::exp(q[logits ? n - 1 : n]);
        require(t > 0 && p > 0);
        Mixture eos(n, t, p, tc, pc, omega, kij, lij, constants);
        for (int i = 0; i < n; ++i)
            incipient[i] = logits ? (i == n - 1 ? 1 : std::exp(q[i]))
                                  : parent[i] * std::exp(sign * q[i]);
        double total = std::accumulate(incipient.begin(), incipient.end(), 0.);
        for (double& fraction : incipient) fraction /= total;
        Phase base = eos.phase(parent, first), trial = eos.phase(incipient, second);
        Eigen::VectorXd residual(size);
        for (int i = 0; i < n; ++i) {
            double difference = base.log_phi[i] - trial.log_phi[i];
            residual[i] = logits ? std::log(parent[i]) - std::log(incipient[i]) + difference
                                 : q[i] - sign * difference;
        }
        if (!logits) residual[n] = total - 1;
        if (vary_temperature) residual[n + 1] = q[controlled] - specification;
        require(residual.allFinite());
        if (trace && jacobian && residual.cwiseAbs().maxCoeff() <= tolerance) {
            // Michelsen (1982), Part I, Eqs. (11)-(12). A short tie line
            // must have positive directional Gibbs curvature at both ends.
            // Equal compositions and zero feeds need the tensor root checks.
            Eigen::VectorXd direction(n - 1);
            for (int j = 0; j < n - 1; ++j) direction[j] = incipient[j] - parent[j];
            const double gap = std::max(direction.cwiseAbs().maxCoeff(),
                                        std::abs(incipient.back() - parent.back()));
            if (gap <= short_tie_line) {
                require(gap > 64 * std::numeric_limits<double>::epsilon());
                for (int i = 0; i < n; ++i) require(parent[i] > 0 && incipient[i] > 0);
                direction /= gap;
                require(direction.dot(eos.curvature(parent, base) * direction) > 0);
                require(direction.dot(eos.curvature(incipient, trial) * direction) > 0);
            }
        }
        if (jacobian && residual.cwiseAbs().maxCoeff() > tolerance) {
            auto a = response(eos, parent, base, false, vary_temperature);
            auto b = response(eos, incipient, trial, true, vary_temperature);
            Eigen::MatrixXd& J = *jacobian;
            J.setZero();
            if (logits) {
                J.leftCols(n - 1) = -b.composition.leftCols(n - 1);
                for (int j = 0; j < n - 1; ++j) J.col(j).array() += incipient[j];
                J.diagonal().head(n - 1).array() -= 1;
                J.col(n - 1) = a.pressure - b.pressure;
            } else {
                J.topLeftCorner(n, n) = b.composition;
                J.diagonal().head(n).array() += 1;
                J.col(n).head(n) = sign * (b.pressure - a.pressure);
                for (int i = 0; i < n; ++i) J(n, i) = sign * total * incipient[i];
                if (vary_temperature) {
                    J.col(n + 1).head(n) = sign * (b.temperature - a.temperature);
                    J(n + 1, controlled) = 1;
                }
            }
            require(J.allFinite());
        }
        return residual;
    };

    auto correct = [&](int initialization_steps) {
        // Use the same physical initialization and backtracking as the tensor
        // solver. Ambiguous roots and singular steps go back to that solver.
        for (int step = 0; step < initialization_steps; ++step) {
            Eigen::VectorXd residual = evaluate(values, nullptr);
            if (residual.cwiseAbs().maxCoeff() <= tolerance) break;
            double total = 0;
            for (int i = 0; i < n; ++i)
                total += parent[i] * std::exp(sign * (values[i] - residual[i]));
            values.head(n) -= 0.5 * residual.head(n);
            values[n] += 0.5 * sign * std::log(total);
            values = values.cwiseMax(lo).cwiseMin(hi);
        }
        Eigen::MatrixXd jacobian(size, size);
        for (int iteration = 0; iteration <= limit; ++iteration) {
            Eigen::VectorXd residual = evaluate(values, &jacobian);
            double norm = residual.cwiseAbs().maxCoeff();
            if (norm <= tolerance) {
                return std::pair{std::move(residual), std::min(iteration + 1, limit)};
            }
            require(iteration < limit);
            Eigen::VectorXd step = jacobian.partialPivLu().solve(-residual);
            require(step.allFinite());
            double factor = 1;
            for (int backtrack = 0; backtrack < 16; ++backtrack) {
                Eigen::VectorXd next = (values + factor * step).cwiseMax(lo).cwiseMin(hi);
                if (evaluate(next, nullptr).cwiseAbs().maxCoeff() < norm) {
                    values.swap(next);
                    break;
                }
                require(backtrack < 15);
                factor *= 0.5;
            }
        }
        throw py::value_error("Unresolved saturation point");
    };

    // Keep the two previous converged points. A failed correction or a
    // collapse toward K=1 hands the trace back to the per-point retries.
    const auto count = trace ? coordinates.size() - 1 : 1;
    Array result({count, static_cast<py::ssize_t>(2 * size + 1)});
    Eigen::VectorXd previous = values;
    double last_coordinate = specification;
    for (py::ssize_t k = 0; k < count; ++k) {
        double target = trace ? coordinates.at(k + 1) : specification;
        Eigen::VectorXd current = values;
        if (k > 0 && specification != last_coordinate) {
            double ratio = (target - specification) / (specification - last_coordinate);
            values += ratio * (current - previous);
            values = values.cwiseMax(lo).cwiseMin(hi);
        }
        last_coordinate = specification;
        specification = target;
        double predicted = values.head(n).cwiseAbs().maxCoeff();
        auto [residual, iterations] = correct(k > 0 && !vary_temperature ? 2 : substitutions);
        if (trace) {
            double scale = values.head(n).cwiseAbs().maxCoeff();
            require(scale > 1e-6 &&
                    (vary_temperature || predicted <= 1e-3 || scale >= 0.1 * predicted));
        }
        double* row = result.mutable_data(k);
        std::copy_n(values.data(), size, row);
        std::copy_n(residual.data(), size, row + size);
        row[2 * size] = iterations;
        previous.swap(current);
    }
    return result;
}
