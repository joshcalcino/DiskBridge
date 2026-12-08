# AGENTS.md

## Mandatory Directory Organization

- Never include a date in a directory name. Use stable names that describe
  the contents or purpose. This applies to local, cluster, and temporary
  directories, including directories created by scripts.
- Keep each dataset together in one canonical directory. Have downloads,
  reductions, and plots use that location consistently. Reuse it for reruns.
  Do not scatter related data across parallel trees or store figure inputs
  in status or log directories.

## Mandatory Cluster Rules

The user has repeatedly prohibited old OzSTAR access and replacement Python
environments. These rules cover diagnosis, transfers, builds, tests,
preflights, and production; stale scripts and project notes are not exceptions.

- NEVER update DiskBridge project files on a cluster. Only the user updates
  the cluster checkout and deployed copies of DiskBridge code, scripts, and
  configuration. Do not edit, patch, copy, sync, or generate project files
  there, or run Git commands that alter the cluster checkout. Prepare changes
  locally and tell the user which files need to be deployed. Use the files
  already deployed by the user for cluster jobs, and keep job outputs and logs
  outside the checkout.
- NEVER connect to `ozstar.swin.edu.au`, including SSH, SCP, SFTP, rsync,
  tunnels, aliases, IP addresses, or jump-host access. Read-only connections
  are also prohibited. Use only `jcalcino@nt.swin.edu.au` for cluster login.
- NEVER submit, compile, install, test, or run on `skylake` or the old
  `farnarkle*`, `bryan*`, and `john*` nodes. Verify the actual host and target
  partition before cluster execution. If NT is unavailable or the host is
  unexpected, stop; never fall back to old OzSTAR.
- NEVER create, clone, replace, migrate, or delete a cluster Python
  environment. Retain `python-scientific/3.13.1-foss-2025a` and
  `/fred/oz015/jcalcino/python_env`. A failed module lookup does not authorize
  a different module, direct Python binary, or replacement environment.
- Editable installs rebuild native extensions in the shared source checkout.
  They can affect the existing production environment even when invoked from
  a different environment. Only the user may perform rebuilds that write into
  the cluster checkout. Before a rebuild, identify the binary and all
  consumers. Test `diskbridge.chemistry.models.gow17._gow17` directly and run a tiny
  chemistry solve on the intended NT compute architecture before production
  submission; `import diskbridge` alone does not test the chemistry binary.
- Correct forbidden endpoints in scripts before using them. Never reproduce
  old cluster commands from historical notes or execution logs.

## DiskBridge Context

DiskBridge is a scientific astrophysics codebase for post-processing hydrodynamic simulations, RADMC-3D workflows, chemistry, shielding, dust, gas temperature, and line-transfer preparation. It is research code in active development.

## Repository Layout

- `src/diskbridge/model/`: model objects, mesh, fields, dust, masks, and simulation readers.
- `src/diskbridge/chemistry/`: chemistry API, GOW17, abundance models, and shielding.
- `src/diskbridge/chemistry/shielding/`: shielding and HEALPix-related logic.
- `src/diskbridge/radmc3d/`: RADMC-3D writer, runner, UV products, segmented RT, and line-transfer setup.
- `src/diskbridge/visualization/`: plotting and diagnostics helpers.
- `tests/`: fast pytest tests that check code behavior and prevent regressions.
- `validation/`: larger physics validation workflows. These are not pytest tests.
- `projects/`: active project notes and implementation plans.
- `docs/`: stable explanatory documentation.

## General Rules

- Preserve physical meaning before making code prettier.
- Treat DiskBridge as single-user development code. Replace obsolete APIs,
  parameter names, config keys, execution paths, and output formats directly;
  do not add aliases, deprecations, migrations, compatibility loaders, or
  fallback branches unless the user explicitly requests them for a specific
  interface.
- Keep public APIs concise.
- Avoid duplicate code paths and fallback branches unless explicitly requested.
- Do not add unnecessary abstraction.
- Keep Pint quantities at public/user-facing boundaries.
- Keep performance-critical kernels unitless and array-oriented.
- Prefer NumPy/Numba-compatible implementations for heavy per-cell operations.
- Use NumPy-style docstrings for new or modified public functions.
- Documentation should describe current behavior only, not previous corrections or change history.
- Ask for clarification when critical scientific or workflow information is missing.

## Manuscript Authorship And Editing

- The user is the paper's author. Preserve their existing wording, voice,
  terminology, structure, and scope unless they explicitly request a rewrite.
  This applies to suggestions in chat as well as edits to manuscript files.
- Requests for feedback, context, flow, explanations, or missing material do
  NOT authorize replacement paragraphs or rewritten passages. Work with the
  text the user has already written.
- Suggest only the smallest necessary addition or change, and identify its
  exact insertion point. Do not reproduce the user's passage as a polished
  replacement or substitute the agent's preferred phrasing.
- If there is a factual inaccuracy, identify the specific claim, explain the
  issue, and propose the smallest factual correction. Do not use that issue
  to justify rewriting surrounding accurate text.
- Provide a replacement paragraph or passage only when the user explicitly
  asks for one, and restrict it to the requested passage. Never expand a
  sentence- or paragraph-level request into a subsection rewrite.
- Giving advice does not authorize editing the manuscript. Modify manuscript
  files only when the user asks for those edits.

## Mandatory Figure Output Formats

- Paper and publication figures MUST be saved and delivered as PDF only.
- Diagnostic, testing, validation, and exploratory plots MUST be saved and
  delivered as PNG only.
- NEVER export or retain both PDF and PNG versions of the same figure. Choose
  the format by the figure's purpose, regardless of its directory. Do not add
  alternate-format switches or duplicate preview exports.
- Paper PDFs may be rendered to temporary PNGs for visual inspection. Keep
  those renders in temporary storage outside project figure/output directories
  and remove them after inspection; do not deliver them as companion figures.
- When updating a plotter, replace any conflicting export path directly with
  the required single format.

## Git History Safety

- NEVER create a Git commit without the user's explicit permission to commit.
  Requests to implement changes, work on a branch, merge changes, or update
  the main branch do not grant permission to commit. Leave changes uncommitted
  unless the user explicitly authorizes a commit.
- Never rewrite Git history unless the user explicitly authorizes the exact
  history-rewriting operation in the current request.
- By default, do not amend commits, rebase, move branch tips with reset,
  filter history, delete refs to discard history, or force-push.
- Do not infer permission to rewrite history from a cleanup request, a request
  to remove files, or a general Git request. If rewriting appears necessary,
  stop and ask first.
- When a commit is explicitly authorized, use an additive commit unless the
  user separately authorizes history rewriting. Use normal non-force pushes
  unless the user explicitly directs otherwise.

## Project Notes

Projects in progress are tracked in `projects/`. When working on an active project, update the relevant project markdown file before editing code. Keep project notes concise and current, and remove stale information rather than accumulating history.

## Bibliography Policy

- AI agents must not add reference records to any `.bib` file.
- When a needed source is absent from the relevant bibliography, provide the
  user with its NASA ADS abstract link and wait for the user to add the BibTeX
  record and supply or confirm the citation key.
- Do not invent citation keys, placeholder bibliography records, or incomplete
  BibTeX entries. Existing bibliography records may be cited normally.

## Planning, Review, And Documentation Workflow

For any non-trivial change, create or update a project plan before editing code. A non-trivial change includes any change that:

- touches multiple files;
- changes public APIs;
- changes configuration;
- changes physics behavior;
- changes validation behavior;
- changes file outputs;
- affects performance-sensitive code;
- modifies chemistry, shielding, RADMC-3D, dust, gas temperature, masks, or line-transfer workflows.

Project plans live in `projects/active/` while work is ongoing. When complete, move them to `projects/completed/`. If replaced, move them to `projects/superseded/`. If discarded, move them to `projects/abandoned/`.

Stable user-facing documentation belongs in `docs/`. Documentation must describe current behavior only, not the history of corrections or previous implementations. Release-facing summaries belong in `CHANGELOG.md`.

`CHANGELOG.md` covers supported DiskBridge behavior only. Do not put active
research projects, private production campaigns, paper-specific products,
cluster jobs, or project-only parameter choices in it. Keep those records in
`projects/` or the project's ignored working tree unless the user explicitly
promotes the workflow to a supported public example.

The documentation is a Sphinx site (myst-parser, autodoc/autosummary, numpydoc, sphinxcontrib-bibtex, pydata-sphinx-theme). The authoring standard is `docs/contributing/documentation.md`: Markdown guide pages with an Overview / Usage / Deep dive / References structure, NumPy-style docstrings, and literature cited inline as author-year text with per-page ADS links resolved from `docs/refs.bib`. Follow it for any documentation change.

## Skill Usage

When using an AI coding agent that supports skills, use the DiskBridge skills for non-trivial work. Before editing code, state which skill or skills are being used.

Default mapping:

- Planning a change: `diskbridge-planning`
- Reviewing a plan or implementation: `diskbridge-review`
- Adding new code: `diskbridge-implementation`
- Refactoring existing code: `diskbridge-refactor`
- Adding or running fast pytest checks: `diskbridge-tests`
- Creating or running larger physics/workflow checks: `diskbridge-validation`
- Creating, refactoring, or reviewing plotting helpers and diagnostic figures:
  `diskbridge-visualization`
- Updating docs, docstrings, validation READMEs, or release notes: `diskbridge-documenter`

For non-trivial changes, do not skip planning unless the user explicitly says to skip planning.

## Tests Versus Validations

### Mandatory Ban On Example, Problem And Validation Pipeline Tests

- NEVER add or retain pytest tests of example, problem, project, campaign or
  validation pipelines. This ban applies throughout the repository.
- This includes their drivers, configuration/defaults, plotting scripts, cluster
  submission scripts, CLI wrappers, source-text/AST assertions and workflow glue.
  Fast execution, synthetic/tiny inputs, mocks and regression labels do not make
  these tests acceptable.
- Delete prohibited tests. Do not rename, relocate, hide from collection, replace
  or recreate them, and never create `tests/validation/`.
- Test reusable production-package behavior in `src/diskbridge/`, core repository
  tooling and objective physics invariants/reference cases directly. Do not move
  problem-specific helpers into `src/` merely to evade this ban.
- Standalone scientific validation workflows may remain under `validation/`;
  they must not be pytest tests or receive pytest wrappers for their drivers.

Tests belong in `tests/` and should be fast, deterministic, and runnable with pytest on ordinary development changes. Tests should protect meaningful behavior such as public package APIs, regression cases, shape/order guarantees, units, config resolution, file I/O smoke paths, expected errors, and simple objective physics invariants.

Keep import/API smoke coverage curated. Prefer one public API smoke test over many repeated import-only tests. Use it to check that the public package surface imports cleanly and that key public objects are reachable or can be constructed with tiny inputs.

Simple physics checks are appropriate in pytest when they are cheap, deterministic, objective, and based on synthetic or analytic toy inputs. Examples include conservation checks, monotonic shielding trends, valid ranges for mask weights, unit conversion magnitudes, and small-grid budget checks.

Test files should have clear, concise names that describe the contract area, not the full historical bug. Each test file should start with a module docstring explaining what behavior it protects. Non-obvious test functions should have short docstrings or comments explaining the invariant, reference case, or regression.

Use `tests/reference/` for machine-readable reference data consumed by pytest. Use `docs/testing/` for human-readable explanations of analytic cases, benchmark assumptions, literature references, and recurring testing conventions. Keep one-off assertion explanations close to the test instead of creating a separate reference page.

Avoid keeping tiny tests that only inspect one or two private helpers unless they protect a meaningful regression. Temporary local tests are acceptable during development, but remove them once they have served their purpose.

Validations belong in `validation/`. They are for checks that are too slow, broad, data-heavy, interpretive, or workflow-oriented to run on every normal code change. They may run longer pipelines, compare against papers or other codes, generate plots, write output data, and require human interpretation. Validations must not be written as pytest tests.

## Before Editing Code

- Identify which physics or workflow area is affected.
- Check relevant docs and project notes.
- If working on an active project, update the relevant project file before code edits.
- Prefer the smallest coherent change.

## After Editing Code

- Run the smallest relevant pytest tests.
- Report what was tested.
- Clearly separate structural/code cleanup from scientific behavior changes.
