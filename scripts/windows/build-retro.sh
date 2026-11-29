#!/usr/bin/env bash
# Build stable-retro for Windows (#73): no Windows wheel is published, so we build one with
# MSYS2's MinGW GCC against the regular Windows Python (the one PyTorch's wheels are for).
# Only the NES core is built: it's the only system this project plays.
# Runs in an MSYS2 UCRT64 shell with the Windows Python first on PATH. Output: dist/*.whl
set -euo pipefail

VERSION="${RETRO_VERSION:-1.0.2}"
work="$(pwd)/build/retro"
rm -rf "$work" && mkdir -p "$work" dist
# From the GitHub tag: the source package on PyPI lacks the C++ files (src/*.cpp).
src="$work/stable-retro"
git clone --depth 1 --branch "v${VERSION}" https://github.com/Farama-Foundation/stable-retro.git "$src"

# Newer GCC needs <cstdint> named where int64_t is used (stable-retro's utils.h relies on it
# coming in through other headers).
sed -i 's|^#pragma once|#pragma once\n#include <cstdint>|' "$src/src/utils.h"
grep -n "cstdint" "$src/src/utils.h"

# Every core but the NES one is left out.
python - "$src/CMakeLists.txt" <<'PY'
import re, sys
p = sys.argv[1]
s = open(p).read()
s = re.sub(r"^(\s*)add_core\((?!nes )", r"\1# add_core(", s, flags=re.M)
open(p, "w").write(s)
print([l.strip() for l in s.splitlines() if "add_core(" in l and not l.strip().startswith("#") and "function" not in l])
PY

# The GCC runtime is linked in statically, so the module and the NES core need no MinGW DLLs.
sed -i 's|set(STATIC_LDFLAGS "-static-libstdc++ -Wl,--exclude-libs,ALL")|set(STATIC_LDFLAGS "-static -static-libgcc -static-libstdc++ -Wl,--exclude-libs,ALL")|' "$src/CMakeLists.txt"
grep -n 'set(STATIC_LDFLAGS' "$src/CMakeLists.txt"

# The module links against Windows Python's own DLL (setup.py passes a folder as Python_LIBRARY,
# which MinGW can't link; a later -D wins).
pydll="$(cygpath -m "$(python -c 'import sys, os; print(os.path.join(sys.base_prefix, "python%d%d.dll" % sys.version_info[:2]))')")"
ls -l "$pydll"
export CMAKE_ARGS="-DBUILD_TESTS=OFF -DBUILD_FBNEO=OFF -DBUILD_N64=OFF -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPython_LIBRARY=$pydll"
(cd "$src" && python -m pip wheel . --no-deps --no-build-isolation -w "$(cd - >/dev/null; pwd)/dist" -v)
ls -l dist
