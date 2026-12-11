---
name: diskbridge-refactor
description: Refactor DiskBridge code while preserving scientific behavior. Use when simplifying, reorganizing, de-bloating, moving, merging, deleting duplicate code, improving module boundaries, or cleaning up existing implementation paths.
---

# DiskBridge Refactor Skill

Use this skill when the user asks to refactor, simplify, clean up bloat, remove duplicate code paths, improve module boundaries, or make the codebase easier to maintain.

## Goal

Improve structure without changing scientific behavior unless the user explicitly requests a physics change.

DiskBridge is single-user development code. Refactors must remove superseded
APIs, config keys, output formats, and execution paths rather than preserving
them through aliases, deprecations, migrations, compatibility loaders, or
fallback branches. Add such behavior only when the user explicitly requests it
for a specific interface.

## Before Editing

1. Identify the affected subsystem:
   - model/grid/fields
   - chemistry/GOW17
   - shielding/HEALPix
   - RADMC-3D writing/running
   - UV products
   - line transfer
   - visualization
   - validation/test infrastructure
2. Find public entry points and internal helpers by searching `src/diskbridge/` directly for duplicate or overlapping logic before proposing new helpers.
3. Identify the canonical contract after the refactor:
   - public API signatures
   - output file names
   - array shapes/order
   - units
   - config keys
   - validation expectations
   - tests that protect current behavior
4. Do not delete code only because it has no obvious static caller. Some code may be used by examples, validation drivers, or external workflows.

## Refactor Rules

- Prefer one clear public entry point over many parallel pathways.
- Remove duplicated logic only after identifying the canonical implementation.
- Do not create fallback branches unless the user explicitly requests them.
- Do not mix physics changes with structural cleanup.
- Keep Pint quantities at public boundaries.
- Keep Numba/performance kernels unitless and array-oriented.
- Replace superseded file formats directly and update their writers, readers,
  documentation, and tests together.
- For RADMC-3D I/O, preserve the binary-only policy and one supported internal
  file-backed data representation. Do not introduce ASCII/text fallback paths,
  broad extension discovery, or parallel shape/unit/axis-order representations
  for the same RADMC-3D quantity.
- Keep module boundaries clear:
  - chemistry logic belongs in `src/diskbridge/chemistry/`
  - shielding belongs in `src/diskbridge/chemistry/shielding/`
  - RADMC-3D I/O belongs in `src/diskbridge/radmc3d/`
  - plotting belongs in `src/diskbridge/visualization/`

## After Editing

1. Run the smallest relevant pytest tests.
2. For trivial helper consolidation that only removes duplicate private bodies,
   prefer existing focused tests and import/compile checks over adding a new
   persistent private-helper pytest file.
3. Report what was moved, what was deleted, what public behavior changed, which tests were run, and which validations may need human review.

## Final Report

Separate the final report into:

- Code structure changes
- Scientific behavior changes
- Tests run
- Remaining risks
