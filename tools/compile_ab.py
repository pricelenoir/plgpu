#!/usr/bin/env python3
"""Interleaved compile-time A/B: alternate variants each round, so machine drift hits all equally.

    tools/compile_ab.py <rounds> "label|<g++ args>" ...
    tools/compile_ab.py 5 "old|-I/tmp/old/include -DPLGPU_KERNEL=3 bench/compile_cost/matmul.cpp" \
                          "new|-Iinclude -DPLGPU_KERNEL=3 bench/compile_cost/matmul.cpp"

Uses tools/compile_cost.sh's flags. Prints the median and range of `g++ -c` wall time per variant. Run-to-run drift
is 0.05-0.1 s on the M1 Pro, as large as most effects, which is why one-variant-at-a-time timings mislead.
"""
import statistics
import subprocess
import sys
import time

FLAGS = ['g++-16', '-O2', '-g', '-DNDEBUG', '-std=c++26', '-arch', 'arm64', '-freflection', '-c', '-o', '/dev/null']

rounds = int(sys.argv[1])
cases = [a.split('|', 1) for a in sys.argv[2:]]
times = {label: [] for label, _ in cases}
for _ in range(rounds):
    for label, args in cases:
        t0 = time.perf_counter()
        r = subprocess.run(FLAGS + args.split(), capture_output=True)
        elapsed = time.perf_counter() - t0
        if r.returncode:
            sys.exit(f'{label}: compile failed\n{r.stderr.decode()[:2000]}')
        times[label].append(elapsed)
for label, ts in times.items():
    print(f'{label:<28} median {statistics.median(ts):.3f} s  range {min(ts):.3f}-{max(ts):.3f}')
