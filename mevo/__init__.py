import os
import shutil

# Triton-XPU JIT-compiles a small C++ helper on first GPU use. Ubuntu's clang++ 18 picks the newest GCC
# dir (14) even when only libstdc++-13-dev is installed, and then fails on <algorithm>. g++ always matches
# its own headers, so prefer it unless the user chose a compiler. (System fix: apt install libstdc++-14-dev.)
if "CXX" not in os.environ and shutil.which("g++"):
    os.environ["CXX"] = "g++"

# Intel Arc (XPU) with compute-runtime 26.x and torch 2.16: with Level Zero immediate command lists, the first
# nonzero()/boolean-mask index on a fresh tensor reads its size before the kernel finishes (returns 0 or a
# garbage size). The Level Zero v2 adapter fixes it and is ~3x faster for generation than the other fix
# (UR_L0_USE_IMMEDIATE_COMMANDLISTS=0). Must be set before torch touches the XPU.
if "SYCL_UR_USE_LEVEL_ZERO_V2" not in os.environ and "UR_L0_USE_IMMEDIATE_COMMANDLISTS" not in os.environ:
    os.environ["SYCL_UR_USE_LEVEL_ZERO_V2"] = "1"
