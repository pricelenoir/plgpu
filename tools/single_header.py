#!/usr/bin/env python3
"""Join plgpu.hpp and the plgpu headers it includes into one file: tools/single_header.py > single_include/plgpu.hpp

For places that take one file, such as Compiler Explorer. The runtimes aren't in it: it compiles kernels to shader text.
"""
import pathlib
import re

INCLUDE = pathlib.Path(__file__).resolve().parent.parent / "include"
seen = set()


def expand(name):
    if name in seen:
        return ""
    seen.add(name)
    text = (INCLUDE / name).read_text().replace("#pragma once\n", "")
    return re.sub(r"^#include <(plgpu/[^>]+)>.*\n", lambda m: expand(m[1]), text, flags=re.M)


print("#pragma once\n" + expand("plgpu/plgpu.hpp"), end="")
