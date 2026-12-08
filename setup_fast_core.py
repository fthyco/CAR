"""Build the unchanged legacy native core using the installed PyTorch ABI.

Run from the repository root:
    MAX_JOBS=2 python setup_fast_core.py build_ext --inplace
"""
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

ROOT = Path(__file__).resolve().parent
SOURCES = [
    "core/bindings.cpp",
    "core/bitboards.cpp",
    "core/chess_env.cpp",
    "core/lookups.cpp",
    "core/self_play_session.cpp",
    "core/state.cpp",
    "core/validator.cpp",
    "core/zobrist.cpp",
    "model/rl/mcts_core/mcts.cpp",
]
missing = [path for path in SOURCES if not (ROOT / path).is_file()]
if missing:
    raise FileNotFoundError(f"Missing native sources: {missing}")

setup(
    name="car-fast-core",
    version="0.1.0",
    ext_modules=[
        CppExtension(
            name="fast_core",
            sources=SOURCES,
            extra_compile_args=["-O2", "-g0", "-std=c++17", "-pthread"],
            extra_link_args=["-pthread"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
