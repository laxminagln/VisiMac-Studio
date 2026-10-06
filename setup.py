from setuptools import setup, find_packages
from Cython.Build import cythonize
from setuptools.extension import Extension
from setuptools.command.build_py import build_py as _build_py

# Custom build command that strips out raw .py source files from the build step
class build_py_exclude_source(_build_py):
    def run(self):
        super().run()
        # Find and remove any .py file that has a corresponding compiled C-extension (.pyd/.so)
        import glob
        import os
        for build_lib in glob.glob(os.path.join(self.build_lib, "visimac")):
            py_file = os.path.join(build_lib, "app_core.py")
            if os.path.exists(py_file):
                os.remove(py_file)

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
    cmdclass={
        'build_py': build_py_exclude_source,  # Force exclusion of app_core.py
    },
)
