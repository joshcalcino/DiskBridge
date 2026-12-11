from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pybind11
from setuptools import Extension, setup


def _gow17_extension() -> Extension:
    root = Path(__file__).resolve().parent

    sundials_prefix = root / "dependencies" / "sundials" / "install"
    sundials_include = sundials_prefix / "include"
    sundials_lib = sundials_prefix / "lib"

    include_dirs = [
        str(root / "external" / "pdr"),
        str(sundials_include),
        pybind11.get_include(),
        np.get_include(),
    ]

    library_dirs = [str(sundials_lib)]

    libraries = [
        "sundials_cvode",
        "sundials_sunlinsoldense",
        "sundials_sunmatrixdense",
        "sundials_nvecserial",
        "sundials_core",
    ]

    extra_compile_args = ["-O3", "-std=c++17", "-fopenmp"]

    extra_link_args: list[str] = ["-fopenmp"]
    runtime_library_dirs: list[str] = []
    if os.name != "nt":
        runtime_library_dirs = [str(sundials_lib)]

    sources = [
        "src/diskbridge/chemistry/models/gow17/_gow17.cpp",
        "external/pdr/cvodeDense.cpp",
        "external/pdr/gow17.cpp",
        "external/pdr/interp.cpp",
        "external/pdr/ode.cpp",
        "external/pdr/radfield.cpp",
        "external/pdr/shielding.cpp",
        "external/pdr/slab.cpp",
        "external/pdr/sundial.cpp",
        "external/pdr/thermo.cpp",
    ]

    return Extension(
        name="diskbridge.chemistry.models.gow17._gow17",
        sources=sources,
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        language="c++",
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
        runtime_library_dirs=runtime_library_dirs,
    )


def main() -> None:
    setup(
        ext_modules=[_gow17_extension()],
        zip_safe=False,
    )


if __name__ == "__main__":
    main()
