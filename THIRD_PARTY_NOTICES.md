# Third-party notices

`torch-flash` is distributed under the GNU Lesser General Public License
version 2.1. The notices below cover institutional marks, separately licensed
parameter/data sources used by bundled runtime databases, and one optional
integration. External thermodynamic programs used only to generate repository
comparison results are not bundled.

## CPU extensions

The native build uses pybind11 3.0.3 and the MPL-2.0 subset of
[Eigen 3.4.1](https://gitlab.com/libeigen/eigen/-/tree/3.4.1).
The build retrieves unmodified headers through cmeel-eigen. The
main distribution includes `src/native/PYBIND11-LICENSE` and
`src/native/EIGEN-LICENSE`. The Python and C++ implementation of
torch-flash share the project's LGPL-2.1-only license. Builds with
the LibTorch bridge link to the installed PyTorch libraries. These
libraries are supplied by PyTorch.

## External scalar benchmarks

`scripts/benchmark_thermopack.py`, `scripts/benchmark_scalar_flash.py`
and `scripts/verify_binary_pr_flash.py` query
[ThermoPack 2.2.3](https://github.com/thermotools/thermopack) for the
methane and n-butane PR78 parameters, binary interaction coefficients and
reference solutions used in notebooks 31 and 33. The saved JSON files record these
inputs, numerical comparisons and timings. The fixed-equilibrium-ratio
comparison uses `chemicals` 1.5.2, credited below.

Study 34 uses the same ThermoPack version for mixtures of three, five
and eight alkanes. Study 35 adds binary mixtures and compares PR76, PR78
and SRK through `scripts/benchmark_cubic_families.py`.
`scripts/benchmark_multicomponent.py` reads pure
parameters and interactions and records timings and equilibrium results.
`scripts/thermopack_stability.py` calls a native routine in a separate
[build from source](https://github.com/thermotools/thermopack/tree/c8f9c11db1986538f395b9925f6f390227022ccb)
with one additional exported symbol. Neither that library nor any
ThermoPack source code is distributed with `torch-flash`.

Study 49 uses numerical results from ThermoPack 2.2.3 and
[NeqSim 3.16.0](https://github.com/equinor/neqsim/tree/v3.16.0)
to verify GERG-2008 reference conventions. NeqSim is distributed under the
[Apache License 2.0](https://github.com/equinor/neqsim/blob/v3.16.0/LICENSE).
`scripts/verify_gerg_ideal_reference.py` runs the installed libraries.
`scripts/GergReferenceProbe.java` is a project-written caller of the
NeqSim methods. No NeqSim source or bytecode is bundled.

The normal-hydrogen viscosity bank uses [CoolProp 8.0.0](https://github.com/CoolProp/CoolProp/tree/v8.0.0)
([MIT](https://github.com/CoolProp/CoolProp/blob/v8.0.0/LICENSE),
copyright 2012–2018 Ian H. Bell and other CoolProp developers) and the
NeqSim version cited above. `scripts/generate_muzny_reference.py` calls both
packages and `scripts/MuznyReferenceProbe.java` supplies the common mass
densities. The CSV contains project-generated numerical results.

## Institutional marks

The LNCC and UDESC names and logos are included solely to identify the
institutions where `torch-flash` is supported or partially developed. These
institutional marks remain the property of their respective owners and are not
covered by the package's LGPL-2.1 license.

- LNCC: <https://www.gov.br/lncc/pt-br>
- UDESC logo source and usage guidance: <https://www.udesc.br/marcaudesc>

Their inclusion does not imply endorsement of a particular software release
or transfer any trademark rights.

## MIT-licensed parameter and component-data sources

### thermo

`scripts/generate_ppr78_reference.py` calls `thermo` 0.6.1 to compute
methane/n-decane bubble and critical states with PR78 and PPR78. The two
reference files contain calculated pressures and mole fractions.

The original-UNIFAC parameter YAML was mechanically generated from and
cross-checked against `thermo` 0.6.0:

- Project: <https://github.com/CalebBell/thermo>
- License: MIT
- Copyright (C) 2016-2020 Caleb Bell

No `thermo` Python source code is copied into `torch-flash`. The frozen YAML
also cites the original publications and the public DDBST table so that the
scientific provenance is independent of the software provenance.

### chemicals

`chemicals` is a runtime dependency. Selected component and Poling ideal-gas
values in the bundled YAML were obtained from `chemicals` 1.5.2:

- Project: <https://github.com/CalebBell/chemicals>
- License: MIT
- Copyright (C) 2016-2021 Caleb Bell

No `chemicals` Python implementation is copied into `torch-flash`.

### Clapeyron.jl

The EOS-CG-2021 and E-PPR78 coefficient inventories were independently
cross-checked against the Clapeyron.jl database:

- Project: <https://github.com/ClapeyronThermo/Clapeyron.jl>
- License: MIT
- Copyright (c) 2020 Hon Wa Yew and Pierre Walker

No Clapeyron.jl implementation code is translated or bundled. The respective
CC BY 4.0 papers, supplements, and assigned pure-fluid sources remain the
primary scientific references. Differences in the E-PPR78 inventory were
resolved against the defining 2022 supplementary Table S4.

### MIT license text

The following terms apply to the MIT-licensed resources identified above:

> MIT License
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to
> deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
> sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
> FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
> IN THE SOFTWARE.

## E-PPR78 parameter material

The global E-PPR78 article and its supplementary 40-group coefficient table
are licensed under Creative Commons Attribution 4.0 International:

- J.-N. Jaubert, J.-W. Qian, S. Lasala, and R. Privat, "The impressive
  impact of including enthalpy and heat capacity of mixing data when
  parameterising equations of state. Application to the development of the
  E-PPR78 model," *Fluid Phase Equilibria* 560, 113456 (2022),
  <https://doi.org/10.1016/j.fluid.2022.113456>.
- License: <https://creativecommons.org/licenses/by/4.0/>.

`torch-flash` mechanically transcribed the 356 available group-pair
coefficients from supplementary Table S4, converted MPa to Pa, represented
all 424 unavailable pairs explicitly, normalized group identifiers, and
independently checked the inventory. The 2017 E-PPR78 CCS article,
<https://doi.org/10.1016/j.ijggc.2016.11.015>, establishes the CCS scope and
predecessor parameter revision; its separately copyrighted coefficient table
is not bundled. The source authors do not endorse this package.

## EOS-CG-2021 and MDEA parameter material

The EOS-CG-2021 article and supplementary coefficient tables are licensed
under Creative Commons Attribution 4.0 International:

- T. Neumann et al., "EOS-CG-2021: A Mixture Model for the Calculation of
  Thermodynamic Properties of CCS Mixtures," *International Journal of
  Thermophysics* 44, 178 (2023),
  <https://doi.org/10.1007/s10765-023-03263-6>.
- License: <https://creativecommons.org/licenses/by/4.0/>

The MDEA pure-fluid coefficient source used by EOS-CG-2021 is likewise
licensed under CC BY 4.0:

- T. Neumann et al., "Thermodynamic Properties of Methyl Diethanolamine,"
  *International Journal of Thermophysics* 43, 10 (2022),
  <https://doi.org/10.1007/s10765-021-02933-7>.
- License: <https://creativecommons.org/licenses/by/4.0/>

`torch-flash` transcribed the coefficient tables into its versioned YAML
schema, normalized component identifiers, converted metadata to explicit SI
units, and independently checked the numerical inventory. The source authors
do not endorse this package. Third-party material credited separately in the
articles is not relicensed by these notices.

## Repository-only CC BY 4.0 hydrogen data

The following sources support repository research fixtures but are excluded
from Python distributions:

- A. Hassanpouryouzband et al., “Thermodynamic and transport properties of
  hydrogen containing streams,” *Scientific Data* 7, 222 (2020), and the
  associated H2ThermoBank archive,
  <https://doi.org/10.6084/m9.figshare.12063297>.
- Joachim Moortgat, “Vapor-liquid equilibrium of water-hydrogen mixtures,”
  *PLOS ONE* 20, e0332157 (2025),
  <https://doi.org/10.1371/journal.pone.0332157>.
- B. Betken et al., *International Journal of Thermophysics* 45, 60
  (2024), Table 10, <https://doi.org/10.1007/s10765-023-03328-6>.
- B. Betken et al., *International Journal of Thermophysics* 46, 55
  (2025), Table 8, <https://doi.org/10.1007/s10765-024-03492-3>.
- F. J. Owuna et al., *International Journal of Thermophysics* 45, 119
  (2024), Table 6, <https://doi.org/10.1007/s10765-024-03394-4>.
- License: <https://creativecommons.org/licenses/by/4.0/>.

The repository CSV files normalize column names and SI units and select model
validation fields. Attribution, this modification notice, and the CC BY 4.0
license link must remain with redistributed copies.

## Normal hydrogen viscosity

The correlation coefficients follow Muzny, Huber and Kazakov (2013),
<https://doi.org/10.1021/je301273j>, and their 2022 erratum,
<https://doi.org/10.1021/acs.jced.2c00523>. Both publications identify this
work as a NIST contribution outside U.S. copyright. The package stores
the numerical parameters in SI and implements the equations independently.

Data provided by the National Institute of Standards and Technology (NIST).
The [ThermoML archive](https://doi.org/10.18434/mds2-2422) supplies the
[measurements of Sakoda et al.](https://doi.org/10.1016/j.jct.2015.04.028)
under the [NIST data terms](https://www.nist.gov/open/license).
On 2026-12-19 the project selected the 20 hydrogen observations, renamed
columns, converted kPa to Pa and added the authors' expanded uncertainty
alongside the compiler's assessment. The project generated viscosity
predictions and plots at the reported conditions. NIST does not endorse
these modifications or the model.

## NIST teqp

The GERG-2008 coefficient inventory was independently cross-checked against
NIST `teqp` 0.23.2. No teqp implementation code is translated or bundled.

- Project: <https://github.com/usnistgov/teqp>
- License: NIST Disclaimer of Copyright and Warranty

> This software was developed by employees of the National Institute of
> Standards and Technology (NIST), an agency of the Federal Government and is
> being made available as a public service. Pursuant to title 17 United States
> Code Section 105, works of NIST employees are not subject to copyright
> protection in the United States. This software may be subject to foreign
> copyright. Permission in the United States and in foreign countries, to the
> extent that NIST may hold copyright, to use, copy, modify, create derivative
> works, and distribute this software and its documentation without fee is
> hereby granted on a non-exclusive basis, provided that this notice and
> disclaimer of warranty appears in all copies.
>
> THE SOFTWARE IS PROVIDED 'AS IS' WITHOUT ANY WARRANTY OF ANY KIND, EITHER
> EXPRESSED, IMPLIED, OR STATUTORY, INCLUDING, BUT NOT LIMITED TO, ANY WARRANTY
> THAT THE SOFTWARE WILL CONFORM TO SPECIFICATIONS, ANY IMPLIED WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND FREEDOM FROM
> INFRINGEMENT, AND ANY WARRANTY THAT THE DOCUMENTATION WILL CONFORM TO THE
> SOFTWARE, OR ANY WARRANTY THAT THE SOFTWARE WILL BE ERROR FREE. IN NO EVENT
> SHALL NIST BE LIABLE FOR ANY DAMAGES, INCLUDING, BUT NOT LIMITED TO, DIRECT,
> INDIRECT, SPECIAL OR CONSEQUENTIAL DAMAGES, ARISING OUT OF, RESULTING FROM,
> OR IN ANY WAY CONNECTED WITH THIS SOFTWARE, WHETHER OR NOT BASED UPON
> WARRANTY, CONTRACT, TORT, OR OTHERWISE, WHETHER OR NOT INJURY WAS SUSTAINED
> BY PERSONS OR PROPERTY OR OTHERWISE, AND WHETHER OR NOT LOSS WAS SUSTAINED
> FROM, OR AROSE OUT OF THE RESULTS OF, OR USE OF, THE SOFTWARE OR SERVICES
> PROVIDED HEREUNDER.

## Optional ugropy integration

`ugropy` 3.x is an optional runtime dependency used only by
`unifac_groups_from_identifiers`:

- Project: <https://github.com/ipqa-research/ugropy>
- License: MIT
- Copyright (c) 2026 Salvador Eduardo Brandolin

No `ugropy` source code or parameter data is bundled. Users who install the
`groups` extra receive it under its own license and should inspect generated
functional-group assignments before scientific use.
