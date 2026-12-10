# `gow17_infall_stream_1d`

This validation case evolves a 1D gas stream exposed to stellar UV irradiation while the stream front free-falls inward toward the star. The chemistry is advanced with the DiskBridge `Gow17TimeStepper`, and the run produces abundance histories and movies for a density scan.

## Purpose

This setup is a lightweight validation and exploration problem for the Gong et al. (2017) reduced chemistry and thermal network in a geometry that is simpler than a full disk or envelope model. It is intended to answer questions such as:

- How do CO, C, C+, and CHx respond when the incident stellar UV field strengthens during infall?
- How does the response depend on density?
- How sensitive are the results to evolving the gas energy equation versus holding the gas temperature fixed?
- How sensitive are the results to using a fixed dust temperature versus a simple stellar-heating estimate?

## What The Model Does

The shared implementation lives in [driver.py](./driver.py). The paper launcher
[run_bondi_all_stars.py](./run_bondi_all_stars.py) selects the same stellar
sources as the three-dimensional Bondi models.

| Effective temperature (K) | Stellar mass (M☉) | Stellar radius (R☉) | Accretion rate (M☉/yr) | Launch radius (R★) |
| ---: | ---: | ---: | ---: | ---: |
| 3800 | 0.5 | 1.8 | `1.89e-8` | 5 |
| 4500 | 1.0 | 2.0 | `4.12e-8` | 5 |
| 8000 | 2.0 | 2.0 | `7.13e-8` | 2.5 |

The instantaneous mass influx at the 5 au inner boundary of each frame-250
Bondi snapshot sets the accretion rate. Each hotspot covers 1% of the stellar surface.

The paper launcher uses a 5000 au slab with 512 geometrically spaced cells and
densities of `1e5` and `1e6 cm^-3`. The first cell is 1.953125 au wide.
The front moves from 20,000 au to 100 au. The gas temperature
evolves, the dust temperature is fixed at 20 K, and the calculation uses strict
equilibrium tracking at 240 of the 501 stored snapshots.

For each density in `InfallStream1DConfig.nH_list_cm3`, the code:

1. Builds a 1D Cartesian stream of length `stream_length_au` with `n_cells` cells.
2. Sets a uniform hydrogen nuclei density `nH`.
3. Converts `nH` to gas mass density using `1.4 m_H`.
4. Assigns a constant dust cross section per H nucleus:
   `sigma_d_per_H = 1 / (1.086 * 1.87e21) cm^2`.
5. Computes the line-of-sight column from the illuminated front:
   `N_H(x) = nH * x`.
6. Converts that column to visual extinction using:
   `A_V = N_H / 1.87e21`.
7. Initializes the gas temperature to `Tgas_init_K`.
8. Initializes the dust temperature either:
   - to a constant `Tdust_const_K`, or
   - from a simple grey estimate if `estimate_tdust=True`.
9. Computes the stellar UV luminosity in the band
   `912-2067 Angstrom` from the photospheric blackbody and, if `mdot_msun_yr > 0`, an added accretion hotspot component using the same prescription as DiskBridge's broader UV machinery.
10. Converts that UV luminosity into the local incident UV field at each cell:
    `chi = F_UV / (c U_Draine)`.
11. Stores the incident UV field in `rad.chi`; in `draine_scalar` mode only, the scalar field is multiplied by 2 as a model-specific normalization.
12. Builds a fixed output/history cadence with `n_steps + 1` times spanning the start of infall to the stopping radius, biased toward late times by `output_time_power`.
13. Evolves the chemistry and, if enabled, the gas temperature with
    `Gow17TimeStepper` on a separate adaptive substep sequence between those output times.
14. Limits each adaptive chemistry substep so the illuminated front cell changes by at most `max_dlnchi` in `ln(chi)`, with midpoint evaluation of the UV field and optional grey dust temperature during that substep.
15. Recomputes the stellar UV field and optional grey dust temperature at the end of each accepted adaptive step as the front moves inward.
16. Records abundance histories, front temperatures, and diagnostic summaries only on the fixed output grid.
17. Optionally solves a second branch to local chemical/thermal equilibrium at each recorded infall snapshot to compare against the time-dependent solution.

Before the infall evolution, the code can also perform an initial fixed-environment relaxation (`init_relax=True`) to bring the chemistry closer to a local steady state at the starting irradiation level.
Its relaxation timestep is tied to the mean infall output interval, not the smallest late-time output spacing, so changing `output_time_power` does not accidentally collapse the relaxation timespan.
The init-relax movie does not record every chemistry step. It records only a bounded set of snapshots, biased toward early relaxation, so the movie stays within the configured runtime limit without generating thousands of unnecessary frames.

This initial relaxation is distinct from the optional infall-equilibrium tracking described below. `init_relax` changes only the starting point of the time-dependent run, while the equilibrium track re-solves the chemistry at each recorded infall snapshot under the instantaneous local environment.

## Radiation And Temperature Treatment

The UV irradiation model in this validation is intentionally simple and fully prescribed. The star is not represented by a stellar atmosphere model, line spectrum, or observed SED. Instead, the code uses a spherical photospheric blackbody plus an optional simple accretion-hotspot blackbody when `mdot_msun_yr > 0`, and computes the UV field seen by each cell from geometric dilution.

### Stellar UV Field

The stellar radiation source is defined by:

- `teff_K`: the stellar effective temperature
- `mstar_msun`: the stellar mass, which sets the infall trajectory and accretion power
- `rstar_rsun`: the stellar radius
- `mdot_msun_yr`: the accretion rate
- `accretion_fill_factor`: the fractional stellar surface area covered by the hotspot
- `accretion_start_radius_rstar`: the launch radius in stellar radii, with `None` selecting the large-radius limit

The run script supports two radiation modes:

- `draine_scalar`: converts the broad
  stellar `912-2067 Angstrom` energy flux into a single Draine-normalized
  scalar and gives that same Draine-shaped field to all GOW17 photochannels.
- `stellar_products` (default): uses the 1D incident-slab
  columns and dust attenuation, but supplies separate stellar-spectrum UV
  products for CO dissociation, H2 dissociation, C ionization, and CO
  photodesorption.

The temperature sets the spectral shape of the photospheric blackbody, while the radius sets the emitting area and therefore the luminosity normalization. If `mdot_msun_yr > 0`, the model also adds a hotspot UV component whose luminosity scales with accretion power and whose emitting area is set by `accretion_fill_factor`. Changing from one preset to another therefore changes both the hardness of the stellar spectrum and the total UV output in the selected band.

The code converts the stellar radius into cgs units with:

`R_star = rstar_rsun * R_sun`

and then treats the stellar photosphere as a blackbody at temperature `T_star = teff_K`.

If `mdot_msun_yr > 0`, the code also computes an accretion luminosity

`L_acc = (G M_star mdot / R_star) (1 - R_star / R_start)`

assigns it to a hotspot with radius

`R_acc = sqrt(accretion_fill_factor) R_star`

and treats that hotspot as an additional blackbody with

`T_acc = [L_acc / (4 pi sigma_SB R_acc^2)]^(1/4)`.

The UV field used by the chemistry is not the full bolometric luminosity. Instead, the code integrates only over a fixed ultraviolet wavelength interval:

- `uv_lam_min_cm = 9.12e-6 cm` = `912 Angstrom`
- `uv_lam_max_cm = 2.067e-5 cm` = `2067 Angstrom`

This is done with `planck_band_luminosity(R_star, T_star, lam_min, lam_max, n_points=800)`, which returns the stellar luminosity in that wavelength band:

`L_UV = integral_{lambda_min}^{lambda_max} L_lambda d lambda`

for a blackbody emitter of radius `R_star` and temperature `T_star`.

This means the UV source strength depends on all of the following:

- `teff_K`, through the blackbody shape and normalization
- `rstar_rsun`, through the emitting area
- `mstar_msun`, `mdot_msun_yr`, and `accretion_start_radius_rstar`, through the accretion luminosity
- `accretion_fill_factor`, through the hotspot area and temperature
- `uv_lam_min_cm` and `uv_lam_max_cm`, because only radiation inside that band contributes

After the band-limited luminosity is computed, the code assumes the radiation propagates freely from the star with inverse-square dilution. At distance `r` from the star, the band-integrated UV flux is:

`F_UV = L_UV / (4 pi r^2)`

No scattering, limb darkening, shadowing, diffuse re-emission, or frequency-dependent attenuation is included in this step. It is a pure geometric dilution from a point-like central source.

The flux is then converted into the dimensionless UV-field strength `chi` using the Draine interstellar radiation field normalization:

`chi = F_UV / (c U_Draine)`.

Here:

- `c` is the speed of light
- `U_Draine` is the energy density of the Draine (1978) UV field

Since `F = c U` for a freely streaming radiation field, this conversion expresses the local stellar UV flux as a multiple of the standard Draine interstellar UV field. So:

- `chi = 1` means the local UV flux equals the Draine field
- `chi = 10` means it is ten times stronger
- `chi = 1e4` means it is four orders of magnitude stronger

In the current implementation, the computed stellar field is then combined with a configurable ambient Draine-like background:

`chi_used = chi_star + min_chi`

with default `min_chi = 0.1`.

For `stellar_products`, the same additive background is applied to each Draine-normalized UV product:

`G_product_used = G_product_star + min_chi`

and the physical CO photodesorption photon flux receives the matching Draine photon background. This represents a fixed ambient UV field plus the diluted stellar contribution, rather than a subtractive floor that turns off as the stellar broad-band field rises.

### How Distance Is Defined In This Setup

The star is not placed on the grid. Instead, the grid represents a 1D stream segment located some distance away from the star.

Let:

- `r_face_cm` be the distance from the star to the illuminated front of the stream
- `x` be the depth into the stream measured from that front

Then the stellar distance to a cell is:

`r_cell = r_face_cm + x`

This is why the front cell always sees the strongest UV field and deeper cells see weaker direct stellar irradiation even before extinction effects enter the chemistry.

The front position is not fixed. During the run it moves inward from `r_face_start_au` to `r_face_stop_au` according to the prescribed free-fall law. As `r_face_cm` decreases, every cell moves closer to the star, so the geometric UV flux rises with time roughly as `r^-2`.

### What The Chemistry Actually Receives

In `draine_scalar` mode, after computing the cell-by-cell `chi_used`, the code stores:

`rad.chi = 2 * chi_used`

The factor of 2 is part of the present implementation. It is not derived in the README because the driver itself does not document a physical justification for it. For now, it should be treated as a model-specific normalization choice used by this validation setup.

In `stellar_products` mode, `rad.chi` and the process-specific UV products are assigned directly from the additive-background stellar-product calculation; the scalar factor-of-2 path is not used for those products.

The chemistry and shielding routines therefore see a UV field that depends on:

- the stellar temperature `teff_K`
- the stellar radius `rstar_rsun`
- the chosen UV wavelength band
- the current front distance from the star
- the cell depth into the stream
- the ambient Draine-like background `min_chi`
- the factor-of-2 normalization applied before assigning `rad.chi`

### Extinction And Shielding

The geometric stellar UV calculation described above gives the incident field before any local chemistry-dependent attenuation is applied.

Separately, the model assigns each cell a visual extinction:

`A_V(x) = N_H(x) / 1.87e21`

with

`N_H(x) = nH * x`

measured from the illuminated front. This is a simple slab estimate for the column density into the stream.

That `A_V` is then used by the Gow17 chemistry and shielding treatment, and also by the optional heuristic dust-temperature estimate. In other words:

- geometric dilution from the star sets the incident UV field level
- the local `A_V` profile sets how chemistry and the dust-temperature estimate respond to depth inside the stream

### Consequences Of The Blackbody Assumption

Because the stellar source is a blackbody, the model makes several simplifying assumptions:

- The star is characterized only by radius and effective temperature.
- Spectral lines, chromospheric emission, and non-thermal components are ignored.
- Accretion UV excess is represented only through a simple blackbody hotspot, not a detailed shock-spectrum model.
- The UV spectrum is determined entirely by Planck’s law.
- Two stars with the same `teff_K` but different radii have the same spectral shape but different UV luminosities.
- Two stars with the same radius but different `teff_K` can have dramatically different UV luminosities because the short-wavelength tail of the Planck function is highly temperature sensitive.

This matters in practice: the chemistry may respond very strongly to `teff_K`, not just because the total luminosity changes, but because the fraction of stellar power that falls inside the adopted UV band changes rapidly with temperature.

### Dust Temperature Options

If `estimate_tdust=False`, the dust temperature is fixed to `Tdust_const_K`.

If `estimate_tdust=True`, the code uses:

`T_thin = T_star * sqrt(R_star / (2 r))`

followed by an attenuation factor:

`T_dust = T_thin * exp(-tau / 4)`

with `tau = A_V / 1.086`, and finally floors the result at `T_CMB`.

Interpretation:

- The `T_thin` term is a standard grey, optically thin radiative-equilibrium scaling for grains heated by a central source.
- The `exp(-tau / 4)` factor is a heuristic attenuation of the absorbed stellar flux, not a full dust radiative-transfer solution.
- This temperature estimate is appropriate as a simple validation-level prescription, not as a high-fidelity dust thermal model.

## Chemistry And Thermal Evolution

Chemistry is evolved with `diskbridge.chemistry.models.gow17.timestep.Gow17TimeStepper`, which uses the reduced network implemented in `diskbridge.chemistry.models.gow17._gow17`.

Every recorded snapshot archives the complete ordered GOW17 state, not a
selected species subset. The component inventory is `He+`, `OHx`, `CHx`, `CO`,
`C+`, `HCO+`, `H2`, `H+`, `H3+`, `H2+`, `S+`, `Si+`, `O+`, `CO_ice`, and the
thermal-energy state. Neutral H, C, and O plus the electron abundance are also
saved as named derived abundances from the network's elemental and charge
budgets.

The model can be run in two modes:

- `evolve_energy=0`: gas temperature is effectively held fixed.
- `evolve_energy=1`: the Gong et al. thermal balance machinery is allowed to evolve the gas temperature.

The default chemistry options passed into `Gow17TimeStepper` include:

- `shielding_outer_1d = "min"`
- `b_kms = 0.3`
- `ion_rate = "2e-16 s^-1"`
- `Zg = 1.0`
- `enable_co_phase = False`

Cooling and chemistry details beyond this wrapper are determined by the DiskBridge Gow17 implementation.

## Geometry And Dynamics

This is not a self-consistent hydrodynamics calculation. The geometry and motion are prescribed:

- The stream is a 1D slab along `x`.
- The illuminated face is at `x = 0`.
- The star is located outside the grid, at distance `r_face_cm + x`.
- The front position moves inward from `r_face_start_au` to `r_face_stop_au`.
- The motion uses a point-mass free-fall relation around a star of mass `mstar_msun`.

The density inside the stream does not change during the run. The model is therefore best viewed as a chemistry-and-irradiation experiment with prescribed kinematics.

### Infall Timestep Control

During the infall phase, the code now separates the stored output cadence from the actual chemistry timestep.

- `n_steps` sets only the number of recorded output intervals used for `history.npz` and the abundance movie.
- `output_time_power` sets how strongly those recorded outputs are concentrated toward the end of the infall.
- The chemistry solver takes as many internal adaptive substeps as needed between two neighboring output times.

For each adaptive chemistry step, the driver:

1. Uses the current free-fall radius to estimate how fast the illuminated front cell's incident UV field is changing.
2. Chooses a substep so that the front cell changes by at most `max_dlnchi` in natural-log UV field, `ln(chi)`.
3. Chooses the target radius using the additive broad field, `chi_star + min_chi`, so the ambient background does not create an artificial constant-field phase.
4. Evaluates the UV field and optional grey dust temperature at the midpoint of the accepted substep and holds that environment fixed while `Gow17TimeStepper` advances the chemistry.
5. Refreshes the end-of-step environment before starting the next adaptive step or recording output.

With `u` uniformly spaced from 0 to 1, the recorded times are built as

`t_output = t_end * [1 - (1 - u)^(output_time_power)]`.

So:

- `output_time_power = 1` gives uniform spacing in time
- `output_time_power > 1` clusters outputs toward the end of infall
- larger values put progressively more movie/history frames into the fast, high-UV final phase

This means `n_steps` controls how many history and movie samples are recorded, `output_time_power` controls where those samples are concentrated in time, and `max_dlnchi` controls how accurately the time-dependent irradiation is integrated.

### Optional Infall Equilibrium Track

If `track_infall_equilibrium=True`, the code also carries a second chemistry branch during the infall.

- The ordinary branch is the real time-dependent solution, advanced only by the physical elapsed time between snapshots.
- The optional branch takes the same density structure, `A_V`, UV field, dust temperature, and gas-energy configuration at each recorded infall snapshot and solves to local equilibrium instead.
- During this equilibrium solve, shielding is always iterated with the chemistry. There is no frozen-shielding single-pass mode in this validation.
- The tracker uses the GOW17 `astrochem` coupling strategy with convergence control. The strict paper settings require 500 pseudo-time chemistry updates and cap the shielding iteration at 1000, with relative tolerances of `1e-6` for shielding and the solver.
- Only after that shielding-coupled warm-up does it run the final equilibrium solve using the last updated shielding field.
- These shielding refreshes happen once per macro-update. The current CVODE wrapper does not expose or control the solver's internal substep count directly, so this is not expressed as "every 100 internal chemistry timesteps."

This produces a snapshot-by-snapshot comparison between:

- the transient chemistry actually reached during infall
- the chemistry that would be present if the gas had enough time to equilibrate at that same instantaneous irradiation level

The purpose of this branch is diagnostic. It lets you estimate how far from local equilibrium the infalling stream remains as the UV field strengthens.

## Running The Case

Run both densities for each of the three stars with [the adopted paper
configuration](./paper_slabs_adopted.toml) and a 0.1 Draine ambient field.

```bash
python validation/gow17_infall_stream_1d/run_bondi_all_stars.py
```

Run the matched replay with the old accretion prescription under the same
output tree.

```bash
python validation/gow17_infall_stream_1d/run_bondi_all_stars.py \
  --config validation/gow17_infall_stream_1d/paper_slabs_old.toml \
  --output-root validation/gow17_infall_stream_1d/out/paper_slabs/old_accretion
```

Each campaign uses three concurrent stellar workers. Choose `OMP_NUM_THREADS`
and `NUMBA_NUM_THREADS` to fit the available cores across both campaigns. After
both complete, the comparison checks the old run against the published PDF
curves, writes `comparison.md` and `co_comparison.png` under `out/paper_slabs/`,
and renders the two publication PDFs to the selected figure directory if the
old-source replay passes. The PDF curve check uses PyMuPDF.

```bash
python validation/gow17_infall_stream_1d/compare_paper_slabs.py --figure-dir paper/figures
```

The generic `run.py` and `run_convergence.py` launchers use literature-anchored
stellar presets and the default uniform grid. The convergence launcher scans a
specified density over the chosen grid sizes and history cadences.

```bash
python validation/gow17_infall_stream_1d/run_convergence.py \
  --teff-k 6750 --nH-cm3 1e5 --evolve-energy 1 --estimate-tdust 0 \
  --n-cells-list 256 512 1024 --n-steps-list 500 1000
```


## Output Files

Each top-level run directory contains:

- `inputs.json`: full serialized configuration, including the hotspot inputs
- `scan_summary.json`: summary metrics for each density
- `density_scan_co_change.png`: relative CO abundance change versus density

Each density subdirectory contains:

- `history.npz`: output-cadence histories for abundances, front position, `chi`,
  and temperature. `gow17_y_hist` has shape
  `(n_snapshots, n_cells, n_state_components)` and stores every ordered GOW17
  state component; `gow17_state_component_names` and
  `gow17_state_component_indices` define its final axis. The file also stores
  convenient named profiles for CO, C, C+, CHx, HCO+, O, O+, OHx, H2, H, and
  electrons,
  including the full `(n_snapshots, n_cells)` `Tgas_hist` and
  scalar `Tgas_front`, plus internal adaptive-step diagnostics (`t_internal_s`,
  `dt_internal_s`, `r_face_internal_cm`, `chi_face_internal`). If
  `track_infall_equilibrium=True`, `gow17_y_eq_hist` provides the matching full
  equilibrium state, and named equilibrium abundance and temperature histories
  are included; unsampled equilibrium rows remain `NaN`.
- `abundances_init_relax.mp4`: movie of the initial relaxation phase, if enabled
  This movie records only a bounded set of relaxation snapshots and is capped to the configured runtime limit (`20 s` by default).
- `abundances_vs_time.mp4`: movie of the infall evolution
  If `track_infall_equilibrium=True`, the equilibrium branch is overplotted on the same frames with dashed lines while the time-dependent branch remains solid.
  This movie is subsampled as needed at render time so its runtime stays within the configured limit (`20 s` by default).

If the run fails, the top-level output directory receives:

- `error.png`: exception summary and traceback


## Important Assumptions And Limitations

- The model is 1D and does not solve multidimensional radiative transfer.
- The UV field is geometric dilution of a blackbody in a fixed wavelength band.
- In `draine_scalar` mode, the factor of 2 applied to `chi` is part of the current implementation and should be treated as a modeling choice specific to this validation. The `stellar_products` path assigns the process-specific products directly.
- The dust temperature estimate is grey and heuristic.
- The stream density is static while only the front radius changes.
- The model is designed for comparative tests and diagnostics, not precision dust thermal structure predictions.

## Suggested Citations

The following references are relevant to the physics approximations used here.

### Reduced Chemistry And Thermal Network

- Gong, M., Ostriker, E. C., & Wolfire, M. G. 2017, ApJ, 843, 38, doi:10.3847/1538-4357/aa7561

Use this as the primary citation for the reduced carbon-oxygen chemistry and associated thermal treatment behind the `Gow17` implementation.

### Draine UV Field Normalization

- Draine, B. T. 1978, ApJS, 36, 595, doi:10.1086/190513

Use this for the interstellar UV field normalization underlying `chi` and `U_Draine`.

### Column Density To Extinction Conversion

- Bohlin, R. C., Savage, B. D., & Drake, J. F. 1978, ApJ, 224, 132, doi:10.1086/156357

Use this for the standard Milky Way conversion `N_H / A_V = 1.87e21 cm^-2 mag^-1`.

### Grey Optically Thin Dust Temperature Scaling

- Spitzer, L. 1978, *Physical Processes in the Interstellar Medium*, Wiley
- Kuiper, R., Klahr, H., Beuther, H., & Henning, T. 2013, A&A, 555, A81, doi:10.1051/0004-6361/201321404

The Spitzer reference is the classical source for radiative-equilibrium grain heating arguments. The Kuiper et al. discussion is a convenient modern reference for the `T(r) proportional r^-1/2` optically thin grey scaling around a point source.

## Recommended Wording

If you describe this validation in a note, talk, or paper, the most accurate summary is:

"Dust temperatures were either held fixed or estimated with a grey, optically thin radiative-equilibrium scaling relative to the stellar blackbody, with an additional ad hoc extinction attenuation applied to the absorbed stellar flux. The chemistry and optional gas thermal evolution were computed with the Gong et al. reduced network."
