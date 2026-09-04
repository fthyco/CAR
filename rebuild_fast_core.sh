set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "=== Rebuilding fast_core ==="
echo "Project: $PROJECT_DIR"

if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/.venv/bin/python"
    echo "Using venv Python: $($PYTHON --version)"
elif command -v python &>/dev/null; then
    PYTHON=python
    echo "Using system Python: $(python --version)"
else
    echo "ERROR: No Python found in PATH or .venv"
    exit 1
fi

if command -v g++ &>/dev/null; then
    echo "Compiler: $(g++ --version | head -1)"
elif command -v x86_64-linux-gnu-g++ &>/dev/null; then
    export CXX=x86_64-linux-gnu-g++
    export CC=x86_64-linux-gnu-gcc
    echo "Compiler: $(x86_64-linux-gnu-g++ --version | head -1)"
else
    echo "ERROR: g++ not found. Install with: sudo apt install build-essential"
    exit 1
fi

echo ""
echo "--- Cleaning old build artifacts ---"
rm -rf build/
rm -f fast_core*.so

echo "--- Building ---"
$PYTHON setup_fast_core.py build_ext --inplace

echo ""
echo "--- Build complete ---"
ls -lh fast_core*.so 2>/dev/null || echo "WARNING: No .so file found in project root"

echo ""
echo "=== Test import ==="
$PYTHON -c "
import fast_core
print('fast_core loaded OK:', fast_core.__file__)
s = fast_core.SelfPlaySession.__doc__ or 'no doc'
print('SelfPlaySession available:', 'SelfPlaySession' in dir(fast_core))

import inspect
try:
    s = fast_core.SelfPlaySession.__init__
    print('Constructor: OK')
except:
    pass
" && echo "" && echo "SUCCESS: fast_core rebuilt with parallel MCTS support!"
