"""Host checks for the small-batch dispatch format in the W4 panel kernel."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_head_counts_and_reduction_ownership():
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    common = Path(__file__).resolve().parents[1] / "csrc/kernels/mega_moe/quantized/common"
    # A source can send all its tokens to one expert. The seven-bit count
    # bounds that list, while the reduction uses one owner per vector core.
    source = r"""
#include "mega_moe_window_layout.hpp"
using MegaMoePanel::Window;
static_assert(Window::VectorCores == 64);
static_assert(Window::MaxHeadRows == 127);
constexpr bool valid() {
    for (unsigned rows = 1; rows <= Window::Rows; ++rows) {
        if (Window::singleOwner(rows) != (rows <= 64)) return false;
        if (Window::useHeads(rows, false) != (rows <= 64)) return false;
        if (Window::useHeads(rows, true) != (rows <= 127)) return false;
    }
    return true;
}
static_assert(valid());
"""
    subprocess.run(
        [compiler, "-std=c++17", "-fsyntax-only", "-iquote", str(common), "-x", "c++", "-"],
        input=source, text=True, check=True, timeout=90,
    )
