// Independent fixed-T,P correctors for the grid's three-phase candidates.
// The caller checks material balance, fugacity equality, Gibbs energy,
// phase separation and phase disappearance with the public tensor model.
#pragma once

Eigen::VectorXd refine_three_phase(const Mixture& eos, const Eigen::VectorXd& feed,
                                  Eigen::VectorXd variables, double tolerance, int limit) {
    const int n = eos.n, size = 2 * n + 2;
    using Matrix = Eigen::MatrixXd;
    using Column = Eigen::VectorXd;
    auto evaluate = [&](const Column& q, Matrix* jacobian) {
        // Same split equations as _flash_quantities: K_0i = 1,
        // u_ki = z_i K_ki / sum_j(beta_j K_ji), x_k = u_k / sum_i u_ki.
        Eigen::Vector3d beta(0, q[2 * n], q[2 * n + 1]);
        beta = (beta.array() - beta.maxCoeff()).exp();
        beta /= beta.sum();
        Matrix ratios(n, 3);
        ratios.col(0).setOnes();
        ratios.rightCols(2) = Eigen::Map<const Matrix>(q.data(), n, 2).array().exp();
        const Column denominator = ratios * beta;
        const Column base = feed.cwiseQuotient(denominator);
        Column residual(size), reference(n);
        Matrix reference_jacobian;
        for (int k = 0; k < 3; ++k) {
            const Column raw = ratios.col(k).cwiseProduct(base);
            const double total = raw.sum();
            const Column x = raw / total;
            require(x.allFinite() && x.minCoeff() > 0.);
            const Vector composition(x.data(), x.data() + n);
            const Phase f = eos.phase(composition, Root::stable);
            Column mu = x.array().log().matrix() + Eigen::Map<const Column>(f.log_phi.data(), n);
            if (k == 0) {
                reference = mu;
            } else {
                residual.segment((k - 1) * n, n) = mu - reference;
                residual[2 * n + k - 1] = total - 1;
            }
            if (!jacobian) continue;

            // Differentiate ln(u_ki) with respect to ln(K_mi) and the
            // two fraction logits. The denominator contributes the
            // component allocation beta_m K_mi / sum_j(beta_j K_ji).
            Matrix change = Matrix::Zero(n, size);
            for (int m = 1; m < 3; ++m) {
                const Column allocation = beta[m] * ratios.col(m).cwiseQuotient(denominator);
                change.middleCols((m - 1) * n, n).diagonal().array() =
                    (k == m ? 1. : 0.) - allocation.array();
                change.col(2 * n + m - 1).array() = beta[m] - allocation.array();
            }
            // d(ln(x_i) + ln(phi_i))/d ln(u_j): the response already
            // projects normalized compositions onto the mole simplex.
            Matrix gradient = response(eos, composition, f, true, false).composition;
            gradient.diagonal().array() += 1.;
            gradient.rowwise() -= x.transpose();
            if (k == 0) {
                reference_jacobian.noalias() = gradient * change;
            } else {
                jacobian->middleRows((k - 1) * n, n) = gradient * change - reference_jacobian;
                jacobian->row(2 * n + k - 1) = raw.transpose() * change;
            }
        }
        require(residual.allFinite());
        return residual;
    };

    Matrix jacobian(size, size);
    for (int iteration = 0; iteration < limit; ++iteration) {
        Column residual = evaluate(variables, &jacobian);
        const double norm = residual.cwiseAbs().maxCoeff();
        if (norm <= tolerance) break;
        // Same regularization, trust radius and ordered halvings as the
        // tensor solver. Never treat a rejected direction as convergence.
        jacobian.diagonal().array() += 1e-10;
        require(jacobian.allFinite());
        Column step = jacobian.partialPivLu().solve(-residual);
        require(step.allFinite());
        step *= std::min(1., 8. / std::max(1., step.norm()));
        bool accepted = false;
        for (int half = 0; half < 16; ++half) {
            Column candidate = variables + std::ldexp(1., -half) * step;
            candidate.head(2 * n) = candidate.head(2 * n).cwiseMax(-200.).cwiseMin(200.);
            candidate.tail(2) = candidate.tail(2).cwiseMax(-50.).cwiseMin(50.);
            if (evaluate(candidate, nullptr).cwiseAbs().maxCoeff() < norm) {
                variables.swap(candidate);
                accepted = true;
                break;
            }
        }
        if (!accepted) break;
    }
    return variables;
}

Array refine_grid(const Array& temperatures, const Array& pressures, const Array& feeds,
                  const Array& initial, const Array& tc, const Array& pc, const Array& omega,
                  const Array& kij, const Array& lij, py::tuple constants, double tolerance,
                  int limit) {
    require(feeds.ndim() == 2 && feeds.shape(1) >= 2 &&
            feeds.shape(1) <= std::sqrt(std::numeric_limits<int>::max()));
    const py::ssize_t count = feeds.shape(0), n = feeds.shape(1), size = 2 * n + 2;
    require(temperatures.size() == count && pressures.size() == count &&
            initial.ndim() == 2 && initial.shape(0) == count && initial.shape(1) == size &&
            constants.size() == 7 && tolerance > 0 && limit > 0);
    Array result({count, size});
    auto output = result.mutable_unchecked<2>();
    for (py::ssize_t i = 0; i < count; ++i) {
        auto pairs = [&](const Array& matrix) {
            if (matrix.ndim() == 2) return matrix;
            require(matrix.ndim() == 3 && matrix.shape(0) == count &&
                    matrix.shape(1) == n && matrix.shape(2) == n);
            return Array({n, n}, {matrix.strides(1), matrix.strides(2)}, matrix.data(i), matrix);
        };
        require(temperatures.at(i) > 0 && pressures.at(i) > 0);
        Mixture eos(static_cast<int>(n), temperatures.at(i), pressures.at(i), tc, pc, omega,
                    pairs(kij), pairs(lij), constants);
        Eigen::VectorXd feed(n), q(size);
        for (py::ssize_t j = 0; j < n; ++j) feed[j] = feeds.at(i, j);
        for (py::ssize_t j = 0; j < size; ++j) q[j] = initial.at(i, j);
        require(q.allFinite() && feed.allFinite() && feed.minCoeff() > 0.);
        Eigen::VectorXd solution = refine_three_phase(eos, feed, q, tolerance, limit);
        for (py::ssize_t j = 0; j < size; ++j) output(i, j) = solution[j];
    }
    return result;
}
