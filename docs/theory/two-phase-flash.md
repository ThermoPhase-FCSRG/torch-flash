# Two-Phase Flash

## Problem statement

An isothermal-isobaric two-phase flash specifies
\((T,P,\boldsymbol{z})\) and solves for liquid composition
\(\boldsymbol{x}\), vapor composition \(\boldsymbol{y}\), and vapor fraction
\(\beta\). The component balances are

\[
z_i=(1-\beta)x_i+\beta y_i.
\]

Defining equilibrium ratios \(K_i=y_i/x_i\) gives

\[
x_i=\frac{z_i}{1+\beta(K_i-1)},\qquad
y_i=K_i x_i.
\]

Normalization of both phases produces the Rachford-Rice equation

\[
F(\beta)
=
\sum_i
\frac{z_i(K_i-1)}
     {1+\beta(K_i-1)}
=0.
\]

The material-balance equation originates with
[Rachford and Rice (1952)](https://doi.org/10.2118/952327-G). Its admissible
root must keep all denominators and phase compositions positive.

For a normalized binary feed, clearing the denominators in their Eq. (6)
gives \(\beta=z_1/(1-K_2)+z_2/(1-K_1)\). The solver uses this estimate
only when it lies strictly between the poles. If rounding places it on a
pole, the solver starts at the midpoint. The same residual test and
safeguarded Newton iteration apply to both starting points.

## Coupling material balance and thermodynamics

For a \(\phi\)-\(\phi\) equation-of-state calculation,

\[
f_i^L=x_i\phi_i^L P,\qquad
f_i^V=y_i\phi_i^V P.
\]

The equilibrium condition \(f_i^L=f_i^V\) implies

\[
K_i=\frac{\phi_i^L}{\phi_i^V}.
\]

Because each fugacity coefficient depends on its phase composition, the
phase compositions and the material balance are coupled. The general
tensor solver uses the following steps.

1. Test tangent-plane stability if requested.
2. Use supplied \(K\) values or a Wilson estimate when critical constants are available.
3. Solve the bounded Rachford-Rice equation.
4. Apply damped successive substitution in \(\ln K\).
5. Use an autodifferentiated Newton correction with line search.

This follows the phase-split strategy of
[Michelsen, Part II](https://doi.org/10.1016/0378-3812%2882%2985002-4).
The reported residual is

\[
\max_i\left|
\ln K_i-\left(\ln\phi_i^L-\ln\phi_i^V\right)
\right|,
\]

which is the maximum dimensionless log-fugacity mismatch at the current
split.

### When a trial composition proves instability

For strictly positive float64 feeds, the general solver tests normalized
Wilson trials when available and component-rich trials. With
\(h_i=\ln z_i+\ln\phi_i(\boldsymbol z)\), the dimensionless distance is

\[
g(\boldsymbol y)=\sum_i y_i
  [\ln y_i+\ln\phi_i(\boldsymbol y)-h_i].
\]

By [Michelsen, Part I](https://doi.org/10.1016/0378-3812%2882%2985001-2),
Eqs. (5) and (11), one feasible composition with negative distance
establishes instability. The implementation requires a finite value below
\(-10^{-8}\). For each inconclusive finite trial, one substitution from
Eq. (13) produces a new trial proportional to
\(\exp(h_i-\ln\phi_i(\boldsymbol y))\). The solver evaluates its distance
again. If these tests fail to establish instability, the general solver runs
the full multistart search. The public `tangent_plane_stability` function
still minimizes the distance when called directly.

A negative trial supplies neither phase amounts nor equilibrium
compositions. The material balance and fugacity equations still determine
the split. A local minimum with nonnegative distance cannot rule out all
other minima.

## Scalar binary cubics

For a single CPU state in float64, the binary and multicomponent solvers
share the same cubic equation. They use the constants and acentric-factor
correlation of the selected model. See [Peng and Robinson (1976)](https://doi.org/10.1021/i160057a011),
Eqs. (4) and (17)–(22), and [Soave (1972)](https://doi.org/10.1016/0009-2509%2872%2980096-4),
Eqs. (4), (13), (15) and (21). For PR78, the high-acentric-factor
polynomial is the one supplied by the PR78 parameter set.

With dimensionless attraction \(A\) and covolume \(B\), clearing the
denominators in the pressure equation gives

\[
 (Z-B-1)(Z+\delta_1 B)(Z+\delta_2 B)+A(Z-B)=0.
\]

The two factors use \((1+\sqrt{2},1-\sqrt{2})\) for PR and \((1,0)\)
for SRK. At fixed temperature, constant \(k_{ij}\), the
\(A_{ij}+B_{ij}/T\) correlation, PPR78 and E-PPR78 all give a single
matrix of pair interactions. The solver evaluates this matrix once
before searching over composition. PyTorch retains its dependence on
temperature and fitted coefficients. Activity-based Huron–Vidal mixing
depends on composition and uses the general scalar solver.

For unlike covolumes \(B_{ij}=(B_i+B_j)(1-l_{ij})/2\), set
\(E_{ij}=-(B_i+B_j)l_{ij}/2\). Expanding the quadratic rule on the
composition simplex and differentiating the extensive covolume gives

\[
 B=\boldsymbol x^\mathsf{T}\boldsymbol B_{\rm pure}
    +\boldsymbol x^\mathsf{T} E\boldsymbol x,\qquad
 \overline B_i=B_i+2(E\boldsymbol x)_i-\boldsymbol x^\mathsf{T}E\boldsymbol x.
\]

The fugacity formula uses \(\overline B_i/B\). The projected Hessian
includes the derivative of \(\overline B_i\). An omitted, fixed
\(l_{ij}\) needs no matrix product. Explicit zero interactions keep their
derivatives.

An additive volume translation changes each \(\ln\phi_i\) by
\(Pc_i(T)/(RT)\). This term cancels between compositions at the same
temperature and pressure. Translated splits use the model's property
evaluation at the converged compositions. For a homogeneous flash,
temperature-dependent interactions and translations also require the
full caloric derivative.

The binary flash uses the default initial estimates and iteration budget.
Explicit initial \(K_i\), a different flash budget or unsupported models
use the general flash. The standalone
stability specialization requires the default starts, stable reference
root and default minimizer setting. The solver also falls back when
reconstructing a trace mole fraction loses precision, roots nearly
coalesce or a search cannot resolve a physical solution.

### Stability in one coordinate

Let \(u\) denote the mole fraction of component one in a trial phase,
with \(u_1=u\) and \(u_2=1-u\). Define
\(d_i=\ln u_i+\ln\phi_i(\boldsymbol u)-h_i\). At fixed temperature and
pressure the Gibbs–Duhem relation gives

\[
g(u)=u d_1+(1-u)d_2,\qquad \frac{dg}{du}=d_1-d_2.
\]

The solver searches in \(\ln[u/(1-u)]\), using substitution and
safeguarded secant steps with backtracking. It tests the slope in \(u\)
directly, since multiplying it by \(u(1-u)\) can mask a large residual
near an endpoint. A minimum requires negative and positive slopes on
its left and right, respectively. The standalone search starts at the
feed, both Wilson estimates and two component-rich compositions.
It returns the lowest resolved local minimum. The default slope
tolerance is \(10^{-9}\).

With stability enabled, the binary flash first tests the normalized
Wilson vapor trial and, if needed, one substitution. A distance below
\(-10^{-8}\) suffices to start the split. Otherwise it runs the multistart
search before making a phase decision.

### Phase split and derivatives

For two components, \(x=x_1\) and \(y=y_1\) determine both phase
compositions. The solver drives both log-fugacity mismatches to zero
using secant estimates of the derivative of the chemical-potential
difference in each phase. It limits each step to keep compositions
inside the simplex and preserves the bracket once \(x\) and \(y\)
straddle \(z_1\). The maximum mismatch must be at most the smaller of
the requested tolerance and \(10^{-12}\). The material balance gives
\(\beta=(z_1-x)/(y-x)\). The solver checks the phase fraction, root
ordering and thermodynamic root selection before returning a split.

The derivative calculation uses the converged residual equations
\(F(q,\theta)=0\), with inputs \(\theta\) and two rows of six unknowns
\(q\). Each row contains the mole fraction of the first component,
\(Z\), both \(\ln\phi_i\), \(B=bP/(RT)\) and \(h^R/(RT)\). The cubic,
fugacity, mixing and enthalpy equations supply five conditions per row.
For the equation of state and mixing rules see
[Peng and Robinson (1976)](https://doi.org/10.1021/i160057a011),
Eqs. (4) and (17)–(22). The last two conditions impose component
fugacity equality at a split. For stability, the first row represents
the feed and the second is stationary in \(u\).

For a perturbation \(d\theta\) and a scalar loss \(L\), implicit
differentiation gives

\[
F_q\,dq=-F_\theta\,d\theta,\qquad
F_q^{\mathsf{T}}\lambda=\nabla_q L,\qquad
\nabla_\theta L=\left.\nabla_\theta L\right|_q-F_\theta^{\mathsf{T}}\lambda.
\]

The forward and reverse derivatives use the Jacobians of these equations.
The saved graph size is independent of the number of search iterations.
Derivatives are local to a smooth branch with nonsingular \(F_q\).
A change in phase count, minimum or selected root can break smoothness.

## Scalar multicomponent cubics

For three or more components the scalar CPU solver uses the same
model restrictions as the [binary solver](#scalar-binary-cubics). It
requires strictly positive float64 feeds with every mole fraction above
\(10^{-12}\). It delegates unsupported or unresolved states to the
general solver. `diagnostics["solver"]` identifies a successful
specialization by model, for example `"multicomponent-srk"`.

### Stability decision and minimum

`is_stable_tp(model, state)` reports a Boolean phase decision. With
plain inputs it can stop when a feasible trial has normalized distance
below \(-10^{-8}\). A positive decision requires the multistart search.
`tangent_plane_stability(model, state)` returns the selected local minimum,
its composition and convergence information. Use this function when
differentiating the distance. The sign decision is discrete.

At fixed \(T,P\), let \(w_n=1-\sum_{i<n} w_i\) and
\(d_i=\ln w_i+\ln\phi_i(\boldsymbol w)-h_i\). For the normalized
distance \(g\) in [Michelsen, Part I](https://doi.org/10.1016/0378-3812%2882%2985001-2),
Eqs. (11)–(13), the Gibbs–Duhem relation gives

\[
\frac{\partial g}{\partial w_i}=d_i-d_n,\quad i<n.
\]

The feed is stationary with \(g=0\). The search also uses two normalized
Wilson estimates and one component-rich start per species. Normalized
substitution updates the trial in proportion to
\(\exp(h_i-\ln\phi_i)\). From the fourth iteration, when the maximum
absolute slope drops below 0.2, the solver attempts a Newton step in the
\(n-1\) independent mole fractions. If the Newton direction is uphill,
the search tries an extended substitution step. Backtracking preserves
positive compositions and limits increases in \(g\) to roundoff.
The default slope tolerance is \(10^{-9}\). The selected minimum must
have positive curvature in all independent composition directions.
A local multistart search cannot guarantee a global minimum.

### Phase split

The solver reuses the attraction matrix and covolume terms at fixed
temperature and pressure. Each substitution solves the
[Rachford–Rice equation](https://doi.org/10.2118/952327-G), Eq. (6), by
safeguarded Newton iteration. An intermediate negative flash is allowed
between the poles. At a physical split, \(0<\beta<1\), the phases have
distinct compositions and their ordered roots agree with the stable
roots evaluated at those compositions.

For [Michelsen, Part II](https://doi.org/10.1016/0378-3812%2882%2985002-4),
Eq. (5), the update in \(\ln K_i\) uses the residual
\(r_i=\ln\phi_i^L-\ln\phi_i^V-\ln K_i\). After an ordinary step the
solver estimates a scalar contraction rate from two consecutive residuals,

\[
\rho=\frac{\boldsymbol r_k^{\mathsf{T}}\boldsymbol r_{k-1}}
{\boldsymbol r_{k-1}^{\mathsf{T}}\boldsymbol r_{k-1}}.
\]

For \(0<\rho<1\), the next update multiplies \(\boldsymbol r_k\) by
\(\min(8,1/(1-\rho))\). This bound controls extrapolation. It leaves the
fugacity and material-balance tests unchanged. Acceptance requires
\(\|\boldsymbol r\|_\infty\leq\min(10^{-12},\mathrm{tolerance})\).

### Local curvature of the two phases

The multicomponent scalar specialization checks the Hessian of the
normalized tangent-plane distance at each converged phase. It projects
onto the \(n-1\) directions \(\boldsymbol e_i-\boldsymbol e_n\).
The smaller of the two minimum eigenvalues appears in the diagnostics
as `minimum_phase_curvature`. A value at or below \(10^{-10}\) sets
`stable=False` even when fugacity equality and material balance give
`converged=True`. The threshold is specific to these coordinates.
A positive result is a local check. It cannot exclude another, lower
minimum or establish the global phase count. The binary and general
tensor paths do not report this eigenvalue.

### Differentiating the solution

The implicit equations use the same forward and adjoint solves as in the
binary case. For \(n\) components each of the two rows now contains
\(n\) mole fractions, \(n\) log fugacity coefficients, \(Z\), \(B\),
\(h^R/(RT)\) and one scalar. For a split, the two scalars are the phase
amounts per mole of feed. The residual includes \(n\) fugacity equalities,
\(n\) material balances and both phase normalizations. For stability,
one row represents the feed with unit amount. The other row contains
the normalized trial and the common value \(d_i=g\) at stationarity.
The full set of reported variables has size \(4n+8\). The cubic
adjoint eliminates compressibility by implicit differentiation of the
cubic polynomial and contracts the property derivatives with the requested
output weights. This leaves a system of order \(n+1\) for the stationary
point and \(2n+2\) for the phase split when \(n>2\). The binary system has
order two. Pair parameters enter after the solve, so their derivatives
require quadratic storage even for trainable matrices. Dense factorization
still costs \(O(n^3)\).

For the general TP flash, let \(F(q,\theta)=0\) denote the log-fugacity
residuals with \(q=\log K\). For batched stability, use the stationary
log-mole equations at the selected trial. Each converged row defines an
independent block \(J=F_q\). At a regular solution, freeze this matrix
and consider the map

\[
q \longmapsto q-J^{-1}F(q,\theta).
\]

Its derivative with respect to \(q\) vanishes at the solution. Starting
from the numerical root, the first pass recovers the first derivative.
The second pass also recovers the second derivative because the first
derivative is then correct and the term multiplying the missing second
derivative vanishes. Subtracting the detached residual in each pass
preserves the numerical value and convergence diagnostics. The linearized
equations are accurate to the extent that the root has converged and
the Jacobian is well conditioned. This reasoning is local to one root
and one phase count. A singular or unconverged row has no such guarantee.

## Runnable example

```python
--8<-- "docs/examples/two_phase_flash.py"
```

The explicit `check_stability=False` makes this a solve on a known two-phase
branch. For a general feed state, retain the default stability test:

```python
result = two_phase_flash(
    model,
    state,
    check_stability=True,
    tolerance=1.0e-8,
    raise_on_failure=True,
)
```

If the stability result is homogeneous, `result.nphases == 1`. If a split is
returned, phase fractions are ordered with the liquid-like solver root first
and the vapor-like root second; `result.phase_kinds` contains the separate
physical-identification diagnostic.

## Failure modes and interpretation

- **No Rachford-Rice bracket:** the current \(K\) values do not support two
  positive phases for the specified feed.
- **Trivial solution:** \(K_i\rightarrow1\) and
  \(\boldsymbol{x}\rightarrow\boldsymbol{y}\). Do not interpret this
  algebraic state as coexistence without a dedicated critical calculation.
- **Near-critical ill-conditioning:** phase compositions and roots coalesce,
  so small residuals need not imply well-resolved phase properties.
- **Metastable split:** equality of fugacities can hold even though another
  phase or phase count has lower Gibbs energy.
- **Non-convergence:** use `raise_on_failure=True` for workflows that must not
  continue with an invalid result; otherwise inspect the emitted convergence
  warning and `result.converged`.

For batched states already known to be two phase, use
`batched_two_phase_flash`. It intentionally does not perform per-state phase
discovery.

## Trust-region alternative for difficult states

`two_phase_trust_region_flash` minimizes the two-phase Gibbs energy in direct
component mole amounts. The initially larger phase amount for each component
is dependent, so every accepted iterate satisfies material balance exactly.
The dense trust-region subproblem uses the exact PyTorch-autodifferentiated
gradient and Hessian. `tangent_plane_stability(..., minimizer="trust-region")`
selects the corresponding formal-mole-number TPD minimizer.

At a phase invariant, the local quadratic model can be flat along a
redistribution of phase amounts. When the Hessian is positive semidefinite
within spectral tolerance and the gradient has no resolved component in
the null space, the solver keeps the minimum-norm step if it fits inside
the trust region. Extending that step along a flat direction changes the
phase amounts without reducing the predicted Gibbs energy.

```python
from torch_flash import two_phase_trust_region_flash

result = two_phase_trust_region_flash(
    model,
    state,
    check_stability=True,
    tolerance=1.0e-8,
    raise_on_failure=True,
)
```

The formulation follows Petitfrere and Nichita's restricted-step phase
equilibrium method
([doi:10.1016/j.fluid.2013.08.039](https://doi.org/10.1016/j.fluid.2013.08.039)).
It is an opt-in path, not the default replacement for the \(\ln K\) flash:
exact Hessians cost more than the small linear systems in ordinary
well-conditioned two-phase states.

For a fixed three-or-more-phase hypothesis,
`multiphase_trust_region_flash` applies the paper's per-component reference
phase and direct-mole Gibbs formulation. It returns explicit residual,
material-balance, accepted/rejected-step, and Hessian-curvature diagnostics.
The requested phase count and roots remain scientific inputs; convergence of
this local minimum is not proof of global stability.
