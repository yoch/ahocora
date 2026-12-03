from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildExt(build_ext):
    def build_extensions(self):
        if self.compiler.compiler_type == "msvc":
            args = ["/O2"]
        else:
            args = ["-O3", "-Wall", "-Wextra", "-Wno-unused-parameter"]
            if self.compiler.compiler_type != "mingw32":
                args.append("-fPIC")
        for ext in self.extensions:
            ext.extra_compile_args = args
        super().build_extensions()


setup(
    py_modules=["ahocora"],
    cmdclass={"build_ext": BuildExt},
    ext_modules=[
        Extension(
            "_ahocora",
            sources=["_ahocora.c"],
            optional=True,
        )
    ],
)
