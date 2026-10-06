from setuptools import setup, find_packages
from Cython.Build import cythonize
from setuptools.extension import Extension

extensions = [
    Extension(
        name="visimac.app_core",
        sources=["visimac/app_core.py"],
    ),
]

setup(
    name="visimac",
    packages=find_packages(),
    ext_modules=cythonize(
        extensions,
        compiler_directives={'language_level': "3"},
        annotate=False
    ),
)