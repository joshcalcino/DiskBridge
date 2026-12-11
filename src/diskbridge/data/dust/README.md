# Draine optical constants

These native optool `.lnk` files contain wavelength (micron), refractive index
n and extinction coefficient k. Each header supplies the number of wavelengths
and material density in g/cm3. The files retain the upstream bytes.

Astronomical silicate uses Draine (2003), ApJ 598, 1017, with density 3.3 g/cm3.
Graphite uses Draine (2003), ApJ 598, 1026, with density 2.16 g/cm3.

The graphite x file is parallel to the crystal c-axis (normal to the carbon
sheets). The graphite z file is perpendicular; the equivalent y and z data are
identical. Random-orientation Mie opacities use 1/3 parallel plus 2/3
perpendicular cross sections and dimensional scattering matrices. Their
refractive indices must not be mixed for that approximation.

Source repository: [optool](https://github.com/cdominik/optool), revision
`9cc5a1bd5ff2ea929414c4a6f57845e390461154`, retrieved 2026-11-12.

- `draine2003_astrosilicate.lnk`: [upstream source](https://github.com/cdominik/optool/blob/9cc5a1bd5ff2ea929414c4a6f57845e390461154/lnk_data/astrosil-Draine2003.lnk), SHA256 `89509ccd1a9529745a50f2b5beef3d95303cbd30b4e5f82aa4f8e050eb05dbe2`.
- `draine2003_graphite_parallel.lnk`: [upstream source](https://github.com/cdominik/optool/blob/9cc5a1bd5ff2ea929414c4a6f57845e390461154/lnk_data/ad/c-gra-x-Draine2003.lnk), SHA256 `3910e880ea84cdef3d302e2d088abcdc65d84cb73dc0599890f6b5496b55d9af`.
- `draine2003_graphite_perpendicular.lnk`: [upstream source](https://github.com/cdominik/optool/blob/9cc5a1bd5ff2ea929414c4a6f57845e390461154/lnk_data/ad/c-gra-z-Draine2003.lnk), SHA256 `cf4fd1ec3011f6aff9d1fac280d571162e2119d3bf56d9b4982721980f7ba027`.
