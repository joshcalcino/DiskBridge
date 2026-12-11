"""Lower-level HEALPix mesh geometry, surface intersections, and DDA ray tracing.

This package sits below both ``diskbridge.chemistry`` and ``diskbridge.radmc3d``
so column integration, UV attenuation, and non-LTE escape-probability kernels
share one canonical ray-tracing implementation without circular imports.
"""

from __future__ import annotations

from .dda import (
    SHIELDING_RAY_GEOMETRY,
    integrate_rays_multi,
    integrate_rays_with_pathlength,
    integrate_starward_rays_multi,
)
from .geometry import (
    CartesianHealpixRayTracer,
    SphericalHealpixRayTracer,
    _as_f64,
    build_healpix_geometry,
)
from .intersections import (
    _positive_quadratic_roots,
    _t_to_phi_boundary_from_trig,
    _t_to_radius_boundary,
    _t_to_theta_boundary_from_cos,
)

__all__ = [
    "SHIELDING_RAY_GEOMETRY",
    "SphericalHealpixRayTracer",
    "CartesianHealpixRayTracer",
    "build_healpix_geometry",
    "integrate_rays_multi",
    "integrate_rays_with_pathlength",
    "integrate_starward_rays_multi",
]
