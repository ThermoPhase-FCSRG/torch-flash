# Phase Properties and Their Derivatives

## Homogeneous state before equilibrium

A thermodynamic property at a supplied \((T,P,\boldsymbol{x})\) state is a
different question from the equilibrium phase split of an overall
\((T,P,\boldsymbol{z})\) feed. `phase_properties` evaluates the former
directly and never calls a flash solver.

For a selected equation-of-state root,

\[
Z=\frac{Pv}{RT},\qquad
f_i=x_i\phi_iP,
\]

and, with standard pressure \(p^\circ=1\ \mathrm{bar}\),

\[
\ln\left(\frac{f_i}{p^\circ}\right)
=
\ln x_i+\ln\phi_i+\ln\left(\frac{P}{p^\circ}\right).
\]

The default standard-state convention defines

\[
\mu_i
=
RT\ln\left(\frac{f_i}{p^\circ}\right).
\]

It intentionally does not invent ideal-gas formation terms. Supply an
explicit standard state when absolute chemical potentials are required.

The reference-independent residual Gibbs departure is

\[
\frac{g^R}{RT}=\sum_i x_i\ln\phi_i,
\]

and the corresponding residual Helmholtz departure is

\[
\frac{a^R}{RT}
=
\frac{g^R}{RT}-Z+1+\ln Z.
\]

These relationships follow the partial-molar-property and fugacity treatment
in Michelsen and Mollerup, chapter 1.

The gas constant must match the equation of state. Native multiparameter
models supply their own value for pressure, fugacities, departures and
reduced potentials. For example, the bundled GERG-2008 parameters use
\(R=8.314472\ \mathrm{J\,mol^{-1}\,K^{-1}}\). Substituting the package
default of \(8.31446261815324\) in only the property calculation changes
the relation between the pressure and volume formulations. For this reason,
the same model constant enters both calculations.

## Derivative coordinates

`state_derivatives` returns first derivatives at one scalar-\(T\), scalar-\(P\)
state in three composition coordinate systems:

- **softmax logits:** unconstrained coordinates mapped to normalized
  composition;
- **independent mole fractions:** \(x_1,\ldots,x_{n-1}\), with
  \(x_n=1-\sum_{i=1}^{n-1}x_i\);
- **mole numbers:** evaluated at \(n_i=x_i\) mol on a one-mole basis.

Temperature and pressure derivatives hold composition fixed. Mole-number
derivatives hold \(T\) and \(P\) fixed. Because the differentiated properties
are intensive, a mole-number derivative at another total amount is the
one-mole-basis result divided by that amount in mol.

One differentiation of the homogeneous properties with respect to
\((\boldsymbol n,T,P)\) supplies all three sets of composition derivatives.
Let \(J_j=\partial q/\partial n_j\) denote column \(j\) for an intensive
quantity \(q\), and let \(n_\mathrm{tot}=\sum_i n_i\). Evaluate the
derivatives at \(n_\mathrm{tot}=1\ \mathrm{mol}\) and \(u_j=\ln x_j\).
The chain rule for \(n_j=\exp(u_j)\ \mathrm{mol}\), followed by
normalization, gives

\[
\frac{\partial q}{\partial u_j}=n_\mathrm{tot}x_j J_j. \tag{1}
\]

For an independent mole fraction, increasing \(x_j\) decreases the last
mole fraction by the same amount. Thus, for \(j<C\) and \(C\) components,

\[
\frac{\partial q}{\partial x_j}\bigg|_{\sum_i x_i=1}
=n_\mathrm{tot}(J_j-J_C). \tag{2}
\]

Both transformations use the normalization already included in the
mole-number Jacobian. Multiplying it by another normalization Jacobian
is unnecessary.

The returned families include derivatives of:

- fugacity coefficients and their logarithms;
- fugacities and dimensionless log fugacities;
- chemical potentials and reduced chemical potentials;
- molar volume; and
- molar Gibbs energy with respect to \(T\) and \(P\).

Fugacity derivatives have Pa per coordinate units, chemical-potential
derivatives have J/mol per coordinate units, and molar-volume derivatives
have m3/mol per coordinate units. Composition must be strictly positive
because logarithmic derivatives are singular on the simplex boundary.

## Runnable example

```python
--8<-- "docs/examples/properties_and_derivatives.py"
```

The derivative implementation uses `torch.func` transformations rather than
finite differences. Native model operations remain differentiable with
respect to state variables and trainable model tensors unless the API
explicitly documents a nondifferentiable root-location boundary.

## Caloric properties

For scalar states, `phase_properties(..., caloric=True)` evaluates residual
enthalpy and entropy from temperature derivatives of the residual Gibbs
energy. Absolute enthalpy, entropy, heat capacity, speed of sound, and
Joule-Thomson quantities require an ideal-gas reference model and are exposed
through `thermal_properties`.

For a native cubic, CPA or multiparameter model, the temperature
derivative of residual Gibbs energy retains the root, volume and log
fugacity coefficients from the same evaluation. Thermal properties
use a joint Jacobian of enthalpy and volume with respect to temperature
and pressure. Reuse stays within a call so gradients follow the current
model parameters and the selected root.

```python
from torch_flash import poling_ideal_gas, thermal_properties

ideal = poling_ideal_gas(["methane", "n_butane"])
thermal = thermal_properties(model, state, ideal, phase="stable")
print(thermal.molar_enthalpy)
print(thermal.isobaric_heat_capacity)
print(thermal.speed_of_sound)
```

The source and validity of the ideal-gas polynomial matter just as much as the
residual equation of state. See the [parameter guide](../parameters.md) and
[reference index](../references.md).

## Homogeneous density selection

For GERG and EOS-CG, `model.molar_volume(T, P, x, "stable")` compares
Gibbs energies on admissible outer branches. The default
`model.density_root_policy` is `"outer-branches"`. This policy follows the
pressure slope and curvature along each branch, as described by
[Gernert, Jäger and Span (2014), Sec. 5, Eqs. (46)–(52)](https://doi.org/10.1016/j.fluid.2014.05.012).
It also requires positive total isochoric heat capacity when the ideal
terms are available. If only one root qualifies, `"liquid"` and `"vapor"`
return the same volume. These requests alone cannot identify a phase
or establish coexistence.

The policy applies to scalar and batched states, including trial states
in stability analysis and TP flash. To reproduce the previous Gibbs
comparison, set `model.density_root_policy = "homogeneous-gibbs"`.
See [the low-temperature example](../performance.md#competing-density-roots-at-low-temperature)
for the effect of an interior crossing on the equilibrium calculation.

## Numerical cautions

- The search for a pressure root runs outside the differentiation graph.
  At a simple root, three corrections with the local pressure slope held
  fixed recover derivatives through third order, including sensitivities
  to fitted coefficients.
- Derivatives apply locally to a fixed branch. They can be discontinuous
  at a switch between roots or between local minima.
- Root coalescence and critical conditions can make response functions
  ill-conditioned.
- Float32 is a separate accuracy study, not an interchangeable equilibrium
  reference precision.
- Do not detach tensors or convert them to NumPy inside a differentiable
  objective.
- Validate derivative shape, units, and coordinates before coupling the
  result to an optimizer or simulator.
