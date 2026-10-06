from setuptools import setup, find_packages
from Cython.Build import cythonize
from setuptools.extension import Extension
from setuptools.command.build_py import build_py as _build_py
import os
import glob

# Custom build step to remove raw .py files when C-extensions are compiled
class build_py_exclude_source(_build_py):
    def run(self):
        super().run()
        # Locate the compiled build directory and remove app_core.py
        for build_lib in glob.glob(os.path.join(self.build_lib, "visimac")):
            py_file = os.path.join(build_lib, "app_core.py")
            c_file = os.path.join(build_lib, "app_core.c")
            if os.path.exists(py_file):
                os.remove(py_file)
            if os.path.exists(c_file):
                os.remove(c_file)

extensions = [
    Extension(
        name="visimac.app_core",
        sources=["visimac/app_core.py"],
    ),
]

setup(
    name="visimac",
    version="1.0.1",
    packages=find_packages(),
    ext_modules=cythonize(
        extensions,
        compiler_directives={'language_level': "3"},
        annotate=False
    ),
    cmdclass={
        'build_py': build_py_exclude_source,  # Force exclusion of app_core.py
    },
)
