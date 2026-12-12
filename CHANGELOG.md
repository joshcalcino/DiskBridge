# Changelog

All notable DiskBridge changes should be recorded here.

This file is release-facing. Detailed implementation plans and progress logs live in `projects/`.

## Unreleased

### Added

- Composable, Pint-aware `diskbridge.visualization` API modeled after `plonk`:
  pure NumPy/Pint data extraction (`Slice2D`, `Profile1D`, `phi_average`,
  `slice_phi`, `slice_cartesian`, `midplane_slice`, `radial_profile`,
  `vertical_profile`), `Axes`-returning Matplotlib plotters (`plot_rz`,
  `plot_xy`, `plot_contour`, `plot_profile`, `colorbar`), sky-plane FITS
  plotters (`sky_extent_from_header`, `plot_sky_map`, `plot_spectrum`,
  `plot_channel_maps`, `plot_moment_maps`), and shared scientific styling and
  tick helpers (`temperature_cmap`, `field_style`, `format_colorbar_tick`,
  `log_colorbar_ticks`, `apply_log_colorbar_ticks`).
- `Dust.component_density_fields()` returns total dust mass density summed per
  dust component.
- `read_line_fits_cube()` moved to `diskbridge.radmc3d.image` (exported from
  `diskbridge.radmc3d`) and converts FITS `CUNIT3` velocity units via Pint.

- `accretion_start_radius_rstar` sets the hotspot luminosity correction for a
  finite accretion launch radius in radiative transfer and chemistry.

- `Model.set_mask_from_joos_disk` accepts zero Gaussian widths in
  `kinematic_smoothing_bins` to skip velocity smoothing along those axes.

- `DustOpacity.orientation_average` combines crystal-axis absorption/scattering
  cross sections and full scattering matrices into one physical grain species,
  with explicit weights and optical-data provenance.

- Conservative finite-time radial dust surface-density transport helpers with
  pressure drift, turbulent diffusion, absorbing inner outflow, an open outer
  diffusion boundary with no imposed inflow, explicit mass-loss diagnostics,
  and a coherent smoothed radial gas background with bounded negative pressure
  slopes that prevent artificial outer dust traps.
- The standalone 1--500 au DiskBridge disc validation now generates
  chemistry-derived LTE/non-LTE [C I] 1-0 and HCO+ 4-3 channel figures from one
  physical RADMC-3D/GOW17 run, without abundance or collider scaling.
- External HEALPix non-LTE solves now expose spherical inner-boundary
  (`stop` or `vacuum_cavity`) and truncated-theta (`vacuum` or
  `boundary_cell_to_rmax`) policies in `HealpixSEConfig`. Ray-step exhaustion
  returns the truncated result with one aggregated warning.
- External HEALPix non-LTE solves can restrict the iterative solve with an
  optional emitting-species abundance floor relative to hydrogen nuclei.
  Positive-density cells outside the active mask retain local LTE populations
  in final and optional checkpoint level-population files, while manifests and
  checkpoint fingerprints record the selection inputs and cell counts.
- Stable HEALPix shielding validation report under
  `docs/testing/spherical_healpix_shielding.md`, covering the exact Cartesian
  reduction, boundary-screen test, absorption and scattering RADMC-3D
  controls, wavelength and photon convergence, closure sensitivity, spherical
  traversal invariants, and the resolved non-uniform sphere.
- Segmented RADMC-3D diagnostics now include native per-segment plots and a
  `segments_summary.json` manifest whenever segmented RT diagnostics are
  enabled.
- GOW17 now accepts `shielding_ray_average = "weighted" | "uniform"` so
  HEALPix shielding can explicitly use RADMC-derived directional UV weights or
  direct uniform ray averaging.
- Run-provenance API: `diskbridge.write_run_manifest()` writes a deterministic, human-readable JSON manifest recording the complete active parameter set (`Params.to_dict()`), the DiskBridge version, and a best-effort git commit and timestamp, so a run can be reproduced and audited. `Params.to_dict()` serializes every parameter field with Pint quantities rendered as `{"value", "unit"}` in canonical units.
- Sphinx documentation site (myst-parser, autodoc/autosummary, numpydoc, sphinxcontrib-bibtex, pydata-sphinx-theme) with a written documentation standard at `docs/contributing/documentation.md`, a literature bibliography at `docs/refs.bib` with ADS links, a shielding user guide at `docs/guides/shielding.md`, and a generated shielding API reference. Build with `sphinx-build -W -b html docs docs/_build/html`.
- Getting-started documentation under `docs/getting_started/` (overview, installation, quickstart, workflow), covering the FARGO snapshot -> model -> RADMC-3D -> chemistry -> imaging pipeline, verified against the `examples/3d_disk/` example.
- Chemistry, dust, RADMC-3D, and line-transfer user guides (`docs/guides/chemistry.md`, `docs/guides/dust.md`, `docs/guides/radmc3d.md`, `docs/guides/line_transfer.md`) and a chemistry API reference page (`run_chemistry`, `load_chemistry_outputs`, `ChemistryResult`). The guide deep dives document the governing equations verified against the implementation: the disk/ISM dust mask, grain settling and Mie opacities, the radiation sources (stellar + accretion + external field), the GOW17 network and its DiskBridge extensions (spatially varying gas-dust coupling, process-dependent UV bands, multi-phase CO ice), the 3-D HEALPix shielding with effective Doppler widths, and the non-LTE escape-probability line transfer.
- Expanded `docs/refs.bib` with 21 ADS-verified literature references covering the documented physics.

### Changed

- Updated Epstein drag stopping time in `diskbridge.model.dust.stokes_number()`
  to use the Maxwellian mean thermal speed `v_th = sqrt(8/pi) * c_s`, matching
  the standard midplane relation `St_0 = (pi/2) * rho_s * a / Sigma_g` across
  vertical settling and radial dust transport.
- Accelerated 3-D spherical/Cartesian HEALPix multi-field ray tracing (`diskbridge.raytracing.{dda,intersections}`), spherical gradient projection (`diskbridge.model.kinematics`), shielding/UV chunk buffers (`diskbridge.chemistry.shielding`), and GOW17 hybrid CO LVG cooling and OpenMP CVODE batch scheduling (`diskbridge.chemistry.models.gow17`, `external/pdr`) without altering physics behavior: closest-approach event-driven cached-`tau` spherical DDA (`p_ca = d x (p0 x d)`, `b^2 = |p0 x d|^2`), compile-time specialized 1-field and 6-field scalar-register kernels, reusable `out=` chunk buffers and exact IEEE-754 `tau >= 750` early-out (`stop_acc0`), equatorial `abs(c) < 1e-12` plane intersection guard (removing even-`nt` double-root cancellation), precomputed boundary squares/trig tables with contiguous TBB packets, canonical `(*mesh_shape, n_fields)` / `(n_fields, n_cells, n_dirs)` layout, fused parallel Sobolev-limit + diagnostic stats, hoisted `Thermo::CoolingCORCell` CO cooling state with per-ray rate reuse, and `schedule(dynamic, 64)` OpenMP load balancing.
- Extracted pure HEALPix geometry (`SphericalHealpixRayTracer`,
  `CartesianHealpixRayTracer`, `build_healpix_geometry`), spherical surface
  intersections, and multi-field DDA ray integration (`integrate_rays_multi`,
  `integrate_rays_with_pathlength`, `integrate_starward_rays_multi`,
  `SHIELDING_RAY_GEOMETRY`) out of `diskbridge.chemistry.shielding` into a
  lower-level `diskbridge.raytracing` package, and moved the Planck/stellar UV
  luminosity helpers (`planck_band_luminosity`,
  `planck_band_photon_luminosity`, `compute_star_uv_luminosity`,
  `compute_star_uv_source_strength`) into `diskbridge.model.stellar`,
  eliminating all `radmc3d -> chemistry` imports.
- Switched Cartesian DDA stepping in `diskbridge.raytracing.dda` and
  `diskbridge.radmc3d.line_transfer.escape_healpix` to exact edge-based face
  distances so non-uniform Cartesian grids integrate without spacing drift.
- `compute_escape_probabilities_healpix` now uses canonical line-last
  `alpha0_stack` shape `(n0, n1, n2, nlin)` (matching `velocity_xyz`'s
  `(n0, n1, n2, 3)`), skips line accumulation when Doppler `overlap == 0.0`,
  and uses precomputed spherical `cos(theta)`/`cos(phi)`/`sin(phi)` tables and
  inlined `_doppler_overlap` across both velocity-coherent kernels.
- Added vectorized `cell_centers_xyz(candidate_idx)` on
  `SphericalHealpixRayTracer` and `CartesianHealpixRayTracer` (adopted across
  shielding, external non-LTE, and layered-column workflows), hoisted
  `fields_stack` out of the `compute_pdr_shielding_healpix` chunk loop,
  switched `compute_uv_products` to single-pass log-linear interpolation, and
  routed fixed-`b` `VisserShielding.theta()` through parallel Numba kernels
  with cached header parsing.
- Enforced strict binary-only RADMC-3D field I/O across writers, readers, and
  imaging: `RadWriter.{write_dust_density, write_gas_temperature,
  write_number_density, write_gas_velocity}` and `chemistry.io.write_gas_temperature`
  now always write binary files without `binary=` switches,
  `RadData.read_mean_intensity_file` requires `.bout`, `RadWriter.radmc_spherical_phi_edges_rad`
  rejects non-`[0, 2*pi]` spherical phi edges, and `RadImage` drops legacy
  ASCII output/temperature references and the unused `readImage(..., binary=)`
  parameter.
- `coords.cartesian_from_spherical(r_grid, theta_grid, phi_grid)` now uses the
  canonical `(r, theta, phi)` argument order matching `spherical_grids`.
- `model.profiles.compute_cell_volumes` now accepts either a `Model` or a
  `Mesh` directly; segmented-RT uncertainty/split helpers (`weighted_quantile`,
  `paired_radial_uncertainty_metrics`, `find_noise_aware_split`) moved from
  `diskbridge.model.profiles` to `diskbridge.radmc3d.segmented`.
- `setup.py` now declares only the native `_gow17` C++ extension; package
  metadata, dependencies, and package data are sourced solely from
  `pyproject.toml`.
- DiskBridge now uses Pint exclusively for unit handling across `src/diskbridge/`:
  built-in Pint units and constants (`au`, `pc`, `c`, `k_B`, `h`, `G`,
  `planck_constant`, `newtonian_constant_of_gravitation`,
  `stefan_boltzmann_constant`) are used directly and guarded against
  redefinition in `add_units()`, FARGO `code_*` units register symbolically in
  `diskbridge._units.add_units()` rather than on `readers/fargo.py` import,
  `_constants.py` derives CGS floats directly from Pint, and `_config.py`
  parses `config.toml` with Python's stdlib `tomllib`.
- The H2-formation ISM reference area sums all complementary ISM dust
  components using their individual grain densities and size distributions.

- Settled dust densities are spherical-cell volume averages of each grain's
  Gaussian profile, with the physical scale height and cell-wise mask retained.
  Radial reconstruction uses integrated cell masses to conserve each prescribed
  grain--annulus budget, including layers thinner than a grid cell.
- GOW17 chemistry drivers, native bindings, cache context, collider setup, and
  state diagnostics live together in `diskbridge.chemistry.models.gow17`.
- Removed the unused generic run-manifest module and its public exports.

- Dust opacity generation uses the standalone optool executable and native
  RADMC-3D tables. `diskbridge.DustOpacity` attaches material, Mie/DHS, and bulk
  porosity settings to each dust component; its resolved density is shared by
  settling, chemistry, and opacity normalization. Grain bins and wavelength
  settings remain model-owned. The internal Mie generator and its table
  serializers are removed.
- Directional HEALPix shielding uses the external, stellar, and isotropic
  residual contributions at every radius, independently of RT segmentation.
  Removed the split-radius weighting override and `segmented_outer_weight_mode`.
  Chemistry cache and checkpoint identities include the angular prescription.
- Annular coherence in the connected disc classifier applies its smoothed
  azimuthal cap separately at each radius after the first qualifying annulus.
  Radial and vertical weakest-link connectivity are retained.
- The disk-mask axis-selection density `rho_core_min` is now explicit and
  independent of the kinematic material criteria.
- Saved chemistry loading can select an exact set of binary number-density
  fields and now reconstructs their abundances relative to the active model's
  hydrogen-nuclei density.
- Segmented UV transport can optionally recover a failed low-budget scout with
  one independently seeded final-budget monochromatic run. The runner combines
  all scout and retry packets with count weights, recomputes unequal-budget
  uncertainty, and retries boundary selection without wasting the initial
  scout or launching a redundant terminal UV calculation.
- Joos disc weights now evaluate the full loaded mesh and enforce both vertical
  and outward radial connectivity. `r_max_for_axis` is solely the required
  angular-momentum support aperture; the physical `r_max`, implicit
  `fthres_vr_inner` ramp, and unused `weight_delta_bins` arguments were removed.
- The Joos disc classifier now uses one explicit poloidal-Mach limit instead of
  separate orbital-to-radial and orbital-to-vertical velocity thresholds.
  Density-weighted smoothed gas with transonic or slower poloidal motion,
  rotational support seeds the connected disc. The classifier always registers
  the connected continuous weight and its boolean weight-0.5 selection.
- Directional UV-weight construction now ray-integrates one opacity-weighted
  dust-extinction field instead of retaining per-bin ray columns. Parallel
  first-touch and fused source normalization remove redundant ray-sized
  temporaries while preserving the public weights and diagnostic products.
- Supported line species now use a pinned, validated LAMDA snapshot installed
  with DiskBridge, without runtime network access or a user-supplied molecule-
  file path. HCO+ uses the current separate para-H2 and ortho-H2 collision
  tables. Exact molecule-file hashes remain in line-transfer provenance, and
  collision coefficients always use the nearest tabulated temperature endpoint
  outside the table range while the physical gas temperature remains unchanged.
- GOW17 molecular shielding now recomputes the H2 and CO Doppler widths from
  the current gas temperature at each existing non-local update. Directional
  CO cooling consumes the same current CO width during the fused shielding
  traversal; the configured microturbulent field remains fixed.
- Variable-linewidth Visser CO shielding, effective linewidths, H2/C shielding
  algebra, and directional reductions now use parallel array kernels. Fused
  H2*CO reductions and in-place linewidth storage remove ray-sized
  temporaries, GOW17 elemental-budget projection is parallel over cells,
  HEALPix DDA workers receive cyclic spatial work, and directional Omukai
  cooling uses guided OpenMP scheduling.
- Native GOW17 batch solves reuse one SUNDIALS/CVODE solver per OpenMP worker
  and report aggregate failures without emitting per-cell `t+h=t` warning
  floods. Coupled updates also pass their already-projected state directly to
  the solver instead of allocating an immediate duplicate projection.
- GOW17 AstroChem restart state is stored in the compact atomic
  `checkpoint/gow17_state.h5` format. Checkpoints contain chemistry state,
  shielding, status, histories, and mesh provenance rather than a complete
  model snapshot.
- The segmented-UV validation retains 128 radial cells while using a `24 x 24`
  angular grid; its tenfold full-domain reference multiplier now applies only
  to `mcmono`.
- Segmented RADMC-3D UV transport now uses paired seeded scouts, measured
  shell/P99 Monte Carlo uncertainty, conservative stellar screening,
  wavelength-resolved one-pass calibration of inherited UV boundaries that
  preserve the original IR/CMB field, warning-only parent-child join checks,
  and a direct full-budget terminal run without redundant paired scouts.
- Brought the public `diskbridge.chemistry.shielding` docstrings (HEALPix and 1-D shielding, the Draine & Bertoldi H2 function, and the Visser table loader) to the NumPy-style + References standard.

### Fixed

- 2D axisymmetric spherical non-LTE escape-probability and velocity-coherent
  column kernels (`diskbridge.radmc3d.line_transfer.escape_healpix`) now rotate
  `(vx, vy)` azimuthally along each ray segment when `nphi == 1`, preserving
  azimuthal Doppler decoupling in circular Keplerian motion.
- Settling dust density (`diskbridge.model.dust`) now honors tilted-disk
  component masks carrying `disk_axis_cartesian`, sampling midplane gas along
  `z_disk = r . k_hat = 0` and integrating `exp(-z_disk^2 / (2 H_d^2))` over
  spherical cell volumes.
- `compute_escape_probabilities_healpix` in `diskbridge.radmc3d.line_transfer`
  now evaluates `_beta_of_tau(2.0 * tau_ray)` on each one-sided ray's
  line-center optical depth so constant velocity gradients recover the full
  Sobolev escape probability `(1 - exp(-tau_Sob)) / tau_Sob`, and bumps the
  external non-LTE checkpoint fingerprint version to `4`.
- `compute_gradv_nh_weighted` in `diskbridge.chemistry.shielding` now includes
  the azimuthal projection factor `|n . e_phi|` in Keplerian shear
  (`q * Omega * |n . e_R| * |n . e_phi|`).
- `Model._apply_rescaling()` now rescales `gas["pressure"]` by
  `mass_scale**2 / length_scale**4` and rescales `disk.parameters` (`r0`,
  `sigma0`, `cs`, `kinematicviscosity`), while dust settling and radial dust
  transport resolve both `"mstar"` and `"MSTAR"` and fall back to
  `model.mass_scale * solar_mass` with explicit units.
- `DustDistribution._compute_mass_fractions()` now handles the `p = 4.0`
  power-law limit analytically without `0 / 0`, and `downsample_model()` now
  mass-weights `temperature` and rejects non-divisible `phi` downsampling on
  full-`2*pi` azimuthal meshes.
- `abundance_switches.compute_vertical_cd_cm2()` now integrates toward the
  nearest vertical boundary (`+z` or `-z`), and
  `pinte_switches.apply_photodesorption_escape()` smoothly restores abundances
  from complete freeze-out (`eps_frz = 0.0`).
- `Gow17TimeStepper` now evaluates shielding Doppler widths from the evolved
  gas temperature in `temperature.mode = "computed"` and initializes `I_E` on
  warm starts from constant-temperature states; `gow17` thermal diagnostics now
  include negative `GDust` as `thermal_heating_dust`, and
  `validate_chemistry_state()` accepts per-cell or scaled `X_C_tot`.
- 1-D shielding (`compute_pdr_shielding_1d`, `compute_co_shielding_1d`) with
  `outer = "both"` now averages coherent min-side and max-side evaluations.
- Native GOW17 C++ interpolation (`Interp::LinearInterpIndex_`,
  `Shielding::LinearInterpIndex`) no longer returns `-1` at `x == xarr[0]`,
  and Omukai+2010 CO cooling clamps `alpha` at `log10(N_CO_eff) = 19` to
  preserve the high-density LTE plateau.
- `gow17_slab_equilibrium` now enables `ode.IsDustCooling(true)` and
  `ode.SetZgd(Zd)`, keeps the default `abstol[I_E]` energy tolerance, scales
  `NH_grid` by `1 / Zd` and `co_sigma_d_per_H_ref` by `Zd`, and includes dust
  attenuation in `G_*_actual` diagnostics.
- Velocity-coherent spherical column integration
  (`compute_velocity_coherent_columns_healpix`) now checks `r_edges[0]` at
  `ir == 0` and supports explicit `spherical_inner_boundary` (`"vacuum_cavity"`
  or `"stop"`) and `spherical_theta_boundary` (`"boundary_cell_to_rmax"` or
  `"vacuum"`), eliminating spurious opacity across the excised central cavity
  and matching `_integrate_velocity_coherent_spherical`.
- `RadImage._readImageBinary` keeps `wav`, `freq`, and `image` aligned with the
  file's channel order, and `RadImage.writeFits` reverses both frequency and
  image channels when writing ascending-`FREQ` WCS headers (`CRVAL3 = min(freq)`,
  positive `CDELT3`) while fixing the `casa=True` rectangular `(ny, nx)` layout.
- `Gow17TimeStepper` now reads `fHplusgr`, `fCplusgr`, `fHeplusgr`,
  `fSplusgr`, `fSiplusgr`, and `fCplusCR` from resolved GOW17 configuration
  instead of hardcoding `1.0`, matching `run_gow17` and
  `run_gow17_slab_equilibrium`.
- GOW17 chemistry cache contexts now normalize the active merged UV products
  (`G_CO_diss`, `G_H2_diss`, `G_C_ion`) to `"dimensionless"` instead of mapping
  obsolete `chi_{h2,co,c}` keys.
- `run_chemistry` resolves default `line_h2_opr` through `config.toml` rather
  than hardcoding `3.0`, preserves saved `p-h2`/`o-h2` ratios when loading
  existing or cached outputs, and skips rewriting `.binp` and JSON files on
  cache hits or `load_existing=True`.
- FARGO3D snapshot reading now strips 3-cell ghost layers only for axes read
  from `domain_y.dat`/`domain_z.dat` (not ghost-free fallbacks), reindexes
  `gasenergy` using the canonical `phi_order`, and applies the 3D `OMEGAFRAME`
  corotating velocity shift with cylindrical radius `r * sin(theta)`.
- Model HDF5 I/O (`model.io_hdf5`) now persists explicit non-temperature
  `dust._dust_fields` entries (such as `density_bin_*` from radial dust
  transport) under `dust/fields` and sorts `component_*` groups numerically.
- Multi-component and empty `Dust` containers now report `'density' in dust`,
  `keys()`, and `repr()` from `nbin > 0` instead of `distribution is not None`,
  and raise `KeyError` when requesting `'density'` with zero bins.
- Line-transfer collider normalization now shares one canonical helper across
  `config.py` and `lines_inp.py` (fixing `"h_atom"` -> `"h"`), and
  `NonLTELineTransferConfig` keeps `use_gow17_tgas` and `tgas_eq_tdust`
  mutually exclusive across config construction, `radmc3d.inp` writing, and
  staging.

- External optical-constant inputs are staged with a numeric header and rows
  for optool, including sources with blank-separated or interior comments.
  Original optical values and source-file checksums are preserved.

- Visser CO shielding reference tables ship with the package and load offline
  by default, including on compute nodes without network access.
- Multi-angle FITS images and line cubes declare `Jy/pixel`, matching their
  flux-density conversion and stored data.
- GOW17 restart identity includes dust composition, porosity, grain radii,
  bulk density, mass fractions and realized density fields as well as bin
  temperatures. Changed scientific inputs start a fresh solve automatically;
  incompatible meshes and malformed checkpoints remain errors.
- Full-matrix dust opacity files now follow the native RADMC-3D table layout
  and are tracked under their emitted `dustkapscatmat` filenames. Requests
  without scattering-matrix data raise an error.

- Dust-based gas-temperature initialization and gas–dust thermal exchange use
  the local projected-area-weighted temperature of all ordinary grain bins.
  Individual species temperatures are retained through binary reading,
  segmented transfer, saved-output loading, and writing; absent bins contribute
  zero weight. Chemistry cache and checkpoint identities include this
  temperature prescription.
- Spherical HEALPix shielding rays include material reached after crossing an
  empty polar cutout or inner cavity, and use exact outer theta faces. Column,
  directional-weight, chemistry-output, and checkpoint cache identities include
  the boundary integration geometry.

- Connected disk masks propagate smooth gates that saturate at the existing
  passing seed score, then cap the unchanged local kinematic weight. Passing
  radial and vertical links no longer impose an ISM complement. Annular
  coherence uses a bounded cubic with unity at full gate support.
- Segmented RADMC-3D restarts now validate and load compatible terminal
  products before considering the lower-budget scout pass. Terminal photon
  counts, mesh and source identities, wavelength/product metadata, parameter
  snapshots, physical input fingerprints, and exact binary payload sizes are
  checked; `force=True` remains the explicit recomputation path.
- Directional GOW17 CO-cooling reduction now handles shallow non-monotonic
  interpolation cusps by bracketing sorted directional samples and choosing
  the inverse nearest their mean logarithmic column. The normal monotonic
  endpoint path is unchanged, and production diagnostics report how many
  cells required local bracketing.
- Radial dust diffusion no longer reflects from the last connected disc
  annulus. The outer boundary now uses zero exterior settled-dust concentration
  and records the one-way escaped flux, preventing fake outer rings while
  preserving the full mass budget.
- Model-level radial dust transport no longer treats native spherical shells
  as disc annuli or divides evolved columns by negligible unsupported columns.
  Detached outer soft-mask material therefore remains ISM dominated instead of
  being amplified into spurious settled-disc dust blobs.
- Radial maximum-grain-size redistribution now covers the full contiguous soft
  mask tail down to `weight_floor`, rather than stopping at the boolean 0.5
  contour and leaving an unmodified large-grain ring immediately outside it.
- Soft Joos disc weights no longer snap high scores to exactly one. Their
  complementary ISM fractions therefore remain smooth and positive, removing
  artificial sharp changes in settled-disc/ISM dust-density ratio maps.
- Joos disc-axis measurement now always has finite radial support through the
  required `r_max_for_axis`. Empty or degenerate axis selections raise instead
  of silently broadening the density population or choosing positive z.
- The high-level GOW17 equilibrium slab now translates physical incident
  Draine units to the native solver according to radiation geometry: beamed
  slabs retain `G0 = 2 chi`, while one-sided isotropic slabs use `G0 = chi`.
  Its returned actual dissociation and ionization fields use the same
  illuminated-face normalization.
- Native and Python incident-slab GOW17 chemistry now attenuate the external
  CO-photodesorption continuum as `exp(-1.8 A_V)` instead of reusing the much
  broader dust-heating ISRF attenuation. Native slab atomic-carbon shielding
  also excludes carbon locked in CO ice, and its returned diagnostics expose
  the actual photodesorption and C-shielding fields used by the solver.
- The native GOW17 equilibrium slab now receives its actual uniform dust
  temperature separately from the initial gas temperature, so CO freeze-out
  and gas--dust thermal coupling use the configured slab dust field.
- Cartesian RADMC-3D gas temperature, number density, microturbulence,
  velocity, and external level-population products now consistently serialize
  cells with x varying fastest, as required by the RADMC-3D grid contract.
- Spherical HEALPix traversal now rejects the opposite halves of constant-phi
  planes and theta cones, includes the physical inner radial boundary, and
  resolves tied/polar crossings from a stable beyond-boundary probe. Oblique
  spherical columns no longer terminate early or accumulate non-physical path
  lengths.
- HEALPix Cartesian, spherical, and starward DDA columns now include the
  geometric source-center-to-face segment exactly once. Grid-normal rays
  therefore use the same half-cell starting convention as the canonical 1-D
  shielding reducer.
- RADMC-3D thermal and monochromatic cache identity now includes the exact
  `external_source.inp` content hash. Segmented setup writes missing configured
  or inherited spectra, reuses exact matches, and rejects mismatches without
  overwriting them.
- RADMC-3D thermal, monochromatic, and resolved segmented photon counts are now
  rejected before execution when they exceed the signed 32-bit counter range.
- Weighted HEALPix shielding now uses exact cell-to-star H2/C/CO columns for
  the direct stellar contribution, avoiding point-source artifacts from pairing
  stellar UV weights with HEALPix pixel-center boundary columns.
- `examples/3d_disk/run_workflow.py` called the non-existent `chemistry.compute_abundance`; updated it to the real `run_chemistry` entry point.

### Removed

- Removed silent no-op GOW17 configuration keys (`abstol0`,
  `temperature.{max_thermal_iterations, thermal_rtol, thermal_atol}`) and
  legacy fallback aliases (`checkpoint.path`, `rhs_residual_time`,
  `gow17_meta.json`, recursive `dust_temperature.bdat` discovery in
  `ensure_temperature_symlink`, pre-restart segmented manifest compatibility
  shim, unused `RadModel.read_temperature`, and unused `wavelengths.py`
  `wavelength_source='external'` / `n_uv_enforce` / `file_format='standard'`
  branches).
- Merged `diskbridge.radmc3d.line_transfer.external_validation` into
  `diskbridge.radmc3d.line_transfer.validation`.
- Removed dead zero-caller code across `src/diskbridge/`: obsolete `Params`
  keys (`turbvel`, `line_h2_opr`, `co_E_bind_co` on `Params`/`params.txt`),
  unused `Model`/`SubModel`/`Mesh`/`Disk`/`Dust` helpers (`get_variables`,
  `register_lazy`, `anti_mask`, `set_mask_from_geometry`, `Mesh.coords`,
  `Mesh.add_theta_by_scale_height`, `Mesh.clip`, `microturbulence_spatially_constant`,
  `is_known_species`), unused `gow17/constants.py` and `ChemistryResult.get`,
  unused shielding `.npz` column/geometry cache (`cache_dir`/`progress_chunks`,
  `integrate_rays`, `compute_tau_uv_from_dust_columns`, `ds_fraction`), unused
  `RadData`/`RadWriter`/`RadModel`/`RadMolecule`/`uv_products` legacy methods
  (trapezoid partition helpers, `readDustDens`, `readMeanIntensity`,
  `getPartitionFunction`, `getLineInfo`, `getLinesInRange`,
  `write_effective_external_source`), and unused `line_transfer` wrappers
  (`compute_beta_cartesian`, `compute_beta_spherical`, `convergence_error`,
  `expected_lines_inp_content`).
- Removed the unused `yt`/`unyt` visualization stack (`backend.py`,
  `dataset.py`, `fields.py`, `units.py`, `yt_backend.py`), legacy `profiles.py`
  and `nonlte.py` wrappers, hardcoded `diagnostics.py` plot dumpers (and
  `diagnostic_plots`/`plots_dir` parameters on `run_chemistry`, `RadModel`, and
  `SegmentedRadRunner`), and relocated HST-specific `observations.py` into
  `examples/bondi_scattered_light/plots/`.
- Removed unused unit/config scaffolding (`array_units`, `array_quantities`,
  `generate_array_code_units`, `load_config`, `write_config`, duplicate
  `[astronomical]` / `[units.{cgs,mks,defaults}]` / `[arrays.dimensions]`
  config sections, and unused `_constants.py` entries).
- Removed Joos-mask local and midplane density criteria, their arguments and
  score widths, alternate weight modes and aliases, and obsolete hard-mask
  connectivity implementations. The classifier has one saturating-gate path.
- Removed the selectable `HealpixSEConfig.collision_temperature_policy` and
  the legacy effective-H2 HCO+ LAMDA path from DiskBridge, along with
  external-population APIs that accepted local molecule files.
- Retired the exploratory GOW17 Cartesian slab, RADMC-3D scattering-closure,
  3D-PDR/beta, and resolved-sphere validation runners and their raw outputs
  after consolidating their conclusions in the stable shielding testing
  report. None of the empirical angular closures is a supported production
  implementation.
- Removed the unused shielding UV-boundary module and obsolete flat-profile
  `find_r_split` helpers; calibrated noise-aware boundary selection is the sole
  segmented-UV split implementation.
- Removed the GOW17 `checkpoint.include_dust` setting; restart checkpoints do
  not serialize model dust fields.
- Removed superseded segmented RT split controls and output discovery paths;
  `segmented_tol` is the sole scout-uncertainty and join-warning tolerance.
- Relocated historical plan/progress notes out of `docs/` into `projects/`, and retired `docs/healpix_shielding.md` in favor of the verified shielding guide.

### Validation

- Added a gas-phase GOW17 Figure 23 reproduction using the paper's one-sided
  60-degree isotropic approximation, unit incident field, 1000-zone grid, and
  strict `reltol = 1e-4` convergence control at `nH = 100` and
  `1000 cm^-3`. It disables CO phase chemistry, overlays current DiskBridge
  profiles on vector curves extracted from the published figure, and records
  the numerical criterion in its report. The paired CO-only phase comparison
  uses the same strict control; both workflows retain their figures, numerical
  outputs, extracted paper curves, and reports in dedicated artifact folders
  with complete provenance.
- Added a deterministic complete directional UV-weight benchmark that records
  scientific samples, row closure, wall time, CPU occupancy, sampled RSS
  history, and known-array memory estimates for baseline/optimized comparison.
- Added `validation/gow17_fig23`, a two-panel equilibrium slab comparison at
  `nH = 100` and `1000 cm^-3` showing CO, C, C+, HCO+, OHx, CHx, O, and O+
  with CO phase chemistry disabled and enabled. The enabled branch inherits
  the regular fiducial DiskBridge adsorption and desorption settings without
  validation-specific physics overrides, while both branches solve gas
  temperature.
- Added an HCO+ inventory-weighted gas-temperature histogram and cumulative
  distribution to the standalone disc validation, written directly beside the
  channel-map figures.
- Added the standalone `validation/diskbridge_disc` line workflow. It builds a
  240 by 192 by 1 axisymmetric DiskBridge disc from scratch over 1--500 au,
  then compares LTE and non-LTE CO J=6-5 using identical physical H2, CO,
  temperature, velocity, and microturbulence fields. The two maintained
  figures live directly in the validation directory and the reproducibility
  products use one shallow `out/{lte,nonlte,levelpop}` tree. No density or
  collider transform, PRIZMO or GOW17 chemistry product, Tdust comparison,
  cross-chemistry branch, or CSV result table is included.
- Added `validation/nonlte_ray_boundaries`, which compares the two spherical
  theta and inner boundary policies on the saved PRIZMO/GOW17 disk and checks
  boundary-cell extrapolation against an explicitly widened polar grid.
- Calibrated segmented-UV joins reduced shell-mean `chi_broad` offsets from
  0.56-2.15% to 0.04-0.07%. Against the saved full-domain reference, its
  volume-weighted P99 residual improved from 2.89% to 1.35%; the remaining
  few-percent inner radial residual is consistent with the isotropic,
  angle-averaged boundary approximation.
- Simplified `validation/segmented_uv` to one canonical diagnostic layout:
  native per-segment and join diagnostics under `plots/segmented_rt/`, UV
  product comparisons under `plots/uv_products/`, and root summary metrics and
  radial comparison only. Plot regeneration no longer runs RADMC-3D.
- Added `validation/cartesian_wedge_uv_weighting`, a Cartesian sphere-plus-cone
  UV validation comparing no shielding, uniform HEALPix shielding, and
  weighted HEALPix shielding chemistry from one shared RADMC-3D transport run
  with an explicit `2 R_sun`, `10000 K` blackbody source.
- Added a selected-cell point-source benchmark to
  `validation/cartesian_wedge_uv_weighting`. HEALPix figures now expose the
  production direct-star and final weights as per-pixel UV percentages on one
  logarithmic color scale, the linear integrated star/residual split,
  molecular columns, shielding factors, and weighted contributions without
  rerunning the retained RADMC-3D calculation.
- Updated the cube validation workflow for current GOW17/RADMC-3D UV products, mctherm-derived dust temperatures, explicit shielding-off comparisons, and current GOW17 diagnostic plots.
- Adjusted the high-resolution cube validation density setup to use a 100x lower base density with a localized 100x boost of the densest clumps.
- Added a cube validation `--prepare-only` mode that writes RADMC-3D inputs and setup summaries without launching transport or GOW17 chemistry.
- Corrected the cube validation dust setup to scalar `0.01-0.25 micron`,
  `p=3.5` grains and allowed UV product interpolation through exact-zero
  mean-intensity samples in fully shielded cells.
- Added a PPDwind 400 au spherical-model RADMC-3D/GOW17/CO validation with
  normalized `R/R0`, `z/R0` Joos-mask and dust overview plots, depleted
  wind-side small grains, stellar plus accretion UV with the accretion rate
  derived from the selected PPDwind solution, RADMC-3D dust temperature and UV
  products, PRIZMO-style gas-temperature diagnostics, GOW17 CO abundance fields
  using RADMC dust surface areas, and 30 degree LTE CO 3-2 channel maps.

### Internal

- Consolidated RADMC-3D and core model plumbing: unified `mean_intensity.bout`
  header parsing and binary validation plus streaming `read_levelpop_dat` in
  `radmc3d/data.py`, unified scalar flattening and wavelength grid helpers
  across `radmc3d/writer.py` and `radmc3d/wavelengths.py`, moved
  `parse_radmc3d_inp`/`update_key_value_file` into `radmc3d/utils.py`, routed
  `RadImage` through `SymlinkContext` + `run_radmc3d` and `run.organize_outputs`
  through `cache.write_cache_context`, extracted pure `parse_params()` and
  `_broadcast_param_group()` in `_params.py` (removing `_read_params_snapshot`),
  eliminated redundant `gas_velocity.binp` hashing during external-population
  staging, unified `Model._clone_metadata(mesh)` and skipped no-op `(1.0, 1.0)`
  rescaling, and fixed `_warn_if_co_phase_settings_ignored` to check raw user
  overrides.
- Integrated code-map tag guidance into the capability registry, source tags,
  agent workflows, generated indexes, and capability-map tests.
- Consolidated duplicated SHA256 file, array, and RADMC vector binary hashing
  helpers into `diskbridge.utils`.
- Removed the shadowed duplicate `RadData._findDataFile` and
  `RadData.read_mean_intensity_file` definitions (and their dead ASCII reader
  family) in `radmc3d/data.py`, and consolidated the strict `_as_f64` shielding
  coercion into `diskbridge.chemistry.shielding._array_utils`.
- Adopted `write_run_manifest` across the cube and GOW17 validation drivers
  (replacing per-script `_write_inputs`), and consolidated duplicated validation
  helpers: shared JSON I/O and matplotlib setup in
  `validation/gow17_infall_stream_1d/_common.py`, and shared synthetic-field
  generators in `validation/cube_test/_fields.py`.
- Reorganized pytest files into subsystem folders, added a curated public API smoke test, removed validation-driver helper tests from pytest, and updated scoped test helper and repo-map paths.
- Removed stale pytest expectations that Cartesian stellar UV weighting is unsupported, obsolete CO shielding keyword spelling, and LTE line-mode gas-temperature policy.
