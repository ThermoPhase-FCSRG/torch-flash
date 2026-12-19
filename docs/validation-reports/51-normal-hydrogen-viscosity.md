# Normal hydrogen viscosity

**Experimental validation.** Among six `torch-flash` predictions for normal
hydrogen, the [Muzny correlation](../theory/transport-properties.md#normal-hydrogen)
with the [Leachman equation of state](https://doi.org/10.1063/1.3160306)
gave the lowest average absolute relative deviation (AARD) in each of
four experimental series. Across all 195 measurements, the AARD was
**0.271%**. The next lowest AARD was **6.451%** for one-parameter friction theory
with PR76. No coefficients were fitted to these measurements.

## Comparison of viscosity models

We evaluated all six models at the same measured temperatures and absolute
pressures. For correlations that require density, we calculated it at each
measured state. For each row, the signed
relative deviation is \(D=100(\eta_{\rm calc}/\eta_{\rm exp}-1)\) in percent.
Bias is the mean of \(D\) and AARD is the mean of \(\lvert D\rvert\).
Each row has equal weight. The last column counts predictions within the
authors' expanded measurement uncertainty \(U\) at coverage factor \(k=2\).

| Model | Bias (%) | AARD (%) | Max. absolute deviation (%) | Within \(U\) |
|---|---:|---:|---:|---:|
| Muzny | −0.135 | **0.271** | 1.778 | 191/195 |
| Friction theory, PR76 | −6.360 | 6.451 | 12.578 | 27/195 |
| Friction theory, SRK | −6.717 | 6.745 | 12.590 | 24/195 |
| Lohrenz–Bray–Clark (LBC) | −12.872 | 12.872 | 17.763 | 0/195 |
| Pedersen corresponding states | −15.575 | 15.575 | 68.430 | 8/195 |
| Lee–Gonzalez–Eakin | +67.234 | 67.234 | 76.320 | 0/195 |

![Six viscosity models and measurements with expanded uncertainty near 283 and 373 K](../assets/validation/51_hydrogen_viscosity_models.png)

Filled symbols identify the model curves. Open circles with error bars
show the measurements. The lower panels enlarge the region below the Lee
curve. At 283.14 K the two friction curves approach the measurements as
pressure rises. Near 373.15 K both remain below the observations across
the measured pressure range.

### Calculation conditions

Calculations used CPU float64 and SI units. All six predictions were
finite and positive at all 195 states. Only Muzny was developed specifically
for normal hydrogen. The other five calculations test extrapolation of the
[transport models](../theory/transport-properties.md#viscosity) to this fluid.

- **Muzny, LBC and Lee** use the stable Leachman molar volume \(V_m\).
  Muzny and [Lee et al.](https://doi.org/10.2118/1340-PA) use \(M/V_m\) in
  kg/m³. [LBC](https://doi.org/10.2118/915-PA) uses \(1/V_m\) in mol/m³.
  The maximum relative pressure residual was \(3.13\times10^{-14}\).
- **[Friction theory](https://doi.org/10.1016/S0378-3812%2800%2900474-X)**
  uses the stable root of each cubic equation of state and the n-alkane
  estimate of characteristic viscosity in Eq. (21). The pressure residual
  criterion was \(\lvert P_{\rm calc}/P-1\rvert\le10^{-10}\) for both
  cubics and Leachman. The generic hydrogen record lacks a critical volume.
  Both friction models and LBC use \(V_c=1/15508\) m³/mol from
  [Leachman et al., Table 7](https://doi.org/10.1063/1.3160306).
- **[Pedersen et al.](https://doi.org/10.1016/0009-2509%2884%2987009-8)**
  use a methane reference state. The calculation selects its vapor root.
  All mapped temperatures exceed the 423 K upper end of the viscosity data
  used by [Hanley et al., p. 414](https://doi.org/10.1016/0011-2275%2875%2990010-7).
  The heavy-oil blend returns the same values at these temperatures and is
  counted once. The methane-only and stabilized-oil correlations describe
  other fluids. Kinematic viscosity is a conversion of dynamic viscosity.

## Measurements and uncertainty

All four studies postdate the [2013 regression](https://doi.org/10.1021/je301273j).
We assume normal hydrogen for commercial samples whose spin composition was
unspecified. The last column counts Leachman–Muzny predictions within \(U\).

| Experimental series | Rows | Temperature (K) | Pressure (MPa) | Within \(U\) |
|---|---:|---:|---:|---:|
| [Sakoda et al. (2015)](https://trc.nist.gov/ThermoML/10.1016/j.jct.2015.04.028.html), vibrating wire | 20 | 296.26–573.48 | 0.0989–0.7016 | 16 |
| [Betken et al. (2024)](https://doi.org/10.1007/s10765-023-03328-6), Table 10, two capillaries | 21 | 298.15–348.17 | 2.9584–18.4185 | 21 |
| [Owuna et al. (2024)](https://doi.org/10.1007/s10765-024-03394-4), Table 6, capillary | 57 | 213.08–323.13 | 1.19–28.73 | 57 |
| [Betken et al. (2025)](https://doi.org/10.1007/s10765-024-03492-3), Table 8, rotating body | 97 | 253.145–473.15 | 0.1027–20.0481 | 97 |

The table below gives the AARD (%) for each model and study. Friction theory
with PR76 ranked second in all four studies. Pedersen and LBC changed order
between studies.

| Model | Sakoda (2015) | Betken (2024) | Owuna (2024) | Betken (2025) |
|---|---:|---:|---:|---:|
| Muzny | **0.977** | **0.215** | **0.247** | **0.152** |
| Friction theory, PR76 | 10.026 | 6.362 | 4.484 | 6.889 |
| Friction theory, SRK | 10.037 | 6.694 | 4.909 | 7.156 |
| LBC | 15.084 | 12.926 | 11.436 | 13.247 |
| Pedersen | 30.751 | 12.816 | 9.092 | 16.852 |
| Lee | 70.631 | 68.411 | 63.659 | 68.380 |

The Sakoda series comprises all 20 hydrogen measurements in NIST ThermoML
dataset 1, extracted with `thermoml-io` 0.1.3. We used the authors'
1.4% expanded uncertainty. The three Springer tables are adapted under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected pure
hydrogen, converted the data to SI and excluded zero-density extrapolations.
We retained the three rows at 248.26 K and 16.97 MPa in Owuna et al.
and the 11 reproducibility checks in the two Betken studies. Omitting
those 11 checks gives an AARD of 0.277%.

![Muzny viscosity isotherms and all four experimental series with uncertainty bars](../assets/validation/51_hydrogen_viscosity_measurements.png)

Curves use the mean temperature of each nominal isotherm. Deviations use
the temperature and pressure of each individual measurement. In the plot
below, the shaded interval denotes \(\lvert\eta_{\rm calc}-\eta_{\rm exp}\rvert
\le U\). The count within this interval describes agreement with the
reported measurement uncertainties. It does not quantify model uncertainty.

![Signed viscosity deviations divided by the reported expanded uncertainties](../assets/validation/51_hydrogen_viscosity_deviations.png)

All four predictions outside the band fell below the Sakoda measurements,
at 296.26 K (0.5010 and 0.7006 MPa) and 573.48 K (0.5030 and 0.7016 MPa).
The largest deviation was −1.778% at 573.48 K and 0.5030 MPa, where
the calculated viscosity was 14.016 µPa·s and the measured value was
14.27 ± 0.20 µPa·s.

Betken et al. (2024) used a viscosity correlation in the slip correction
(Section 2.1). We used their unstarred values based on the measured
hydrogen-to-helium viscosity ratio. Excluding this partly model-dependent
series gives an AARD of 0.278%. Betken et al. (2025) used correlation
sensitivities to propagate uncertainty (Eq. 12). Nearly half of all rows
come from that study. These measurements do not establish accuracy for
cryogenic liquid, near the critical point or above 28.73 MPa.

## Numerical verification

At 40 K and mass densities of 0, 50 and 100 kg/m³, `torch-flash` reproduces
the three check values in the [2022 erratum](https://doi.org/10.1021/acs.jced.2c00523)
to the published precision, respectively 1.9772, 5.9905 and 49.034 µPa·s.
The correlation omits critical enhancement.

The software comparison uses 276 homogeneous states on 23 isotherms from
15 to 1000 K and pressures from 0.01 to 200 MPa. The upper pressure varies
by isotherm. CoolProp HEOS provides the normal hydrogen mass density.
Both external methods and `torch-flash` use that same density and temperature.
A separate calculation using the stable Leachman root in `torch-flash`
changed the viscosity by less than \(10^{-10}\) in relative terms.

![Normal hydrogen viscosity at matched temperatures and mass densities in three implementations](../assets/validation/50_muzny_hydrogen_isotherms.png)

The first two numerical columns compare `torch-flash` with the indicated software
using \(100(\eta_{\rm torch}/\eta_{\rm software}-1)\). The last two compare
each external prediction directly with the 195 measurements.

| Software | Mean absolute difference (%) | Max. absolute difference (%) | Experimental AARD (%) | Within \(U\) |
|---|---:|---:|---:|---:|
| CoolProp 8.0.0 | 0.00000258 | 0.00001879 | 0.271 | 191/195 |
| NeqSim 3.16.0 | 8.930 | 162.613 | 1.311 | 149/195 |

![Signed relative differences across all 276 states versus mass density, in ppm for CoolProp and percent for NeqSim](../assets/validation/50_muzny_hydrogen_differences.png)

The two panels use different units. The maximum absolute difference
relative to CoolProp is 0.188 parts per million. Both maxima occur at
15 K and 0.1 MPa. The viscosities in µPa·s were
22.691110 for `torch-flash`, 22.691106 for CoolProp and 8.640528 for
NeqSim.

The erratum specifies \(N_A\sigma^3\rho/M\) in the term linear
in density. Using the [CoolProp constant](https://github.com/CoolProp/CoolProp/blob/v8.0.0/src/Backends/Helmholtz/TransportRoutines.cpp#L134)
and [density scale](https://github.com/CoolProp/CoolProp/blob/v8.0.0/src/Backends/Helmholtz/TransportRoutines.cpp#L280)
reproduces CoolProp within a relative tolerance of \(3\times10^{-14}\).
[NeqSim](https://github.com/equinor/neqsim/blob/v3.16.0/src/main/java/neqsim/physicalproperties/methods/commonphasephysicalproperties/viscosity/MuznyViscosityMethod.java#L60-L67)
uses the numerical product of \(\sigma^3\) in nm³ and \(\rho\) in kg/m³.
Accounting for this factor alone reproduces NeqSim to the same tolerance.
All reported deviations use the original software predictions.

## Reproduction

The [verification notebook](https://github.com/ThermoPhase-FCSRG/torch-flash/blob/main/notebooks/verification/50_muzny_hydrogen_viscosity.ipynb)
and [validation notebook](https://github.com/ThermoPhase-FCSRG/torch-flash/blob/main/notebooks/validation/51_normal_hydrogen_viscosity.ipynb)
read the versioned measurements and software results. The
[data guide](https://github.com/ThermoPhase-FCSRG/torch-flash/blob/main/tests/data/README.md)
describes extraction and units. To regenerate the software results and run
the numerical checks from the repository root, use

```bash
pixi run -e benchmarks python scripts/generate_muzny_reference.py
pixi run -e default pytest tests/test_viscosity.py -k muzny
```
