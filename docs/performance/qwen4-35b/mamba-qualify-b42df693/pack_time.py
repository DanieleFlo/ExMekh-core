#!/usr/bin/env python3
"""Measure the existing CPU pack read, digest verification and finite-value check."""

import subprocess
import sys
import tempfile
from pathlib import Path

source = Path("ds4_qwen4_mamba_observe.inc").read_text()
start = source.index(
    '    FILE *f = fopen(path, "rb");', source.index("qwen4_mamba_open(")
)
end = source.index("    qwen4_mamba_observer *mamba = calloc", start)
validation = (
    source[start:end]
    .replace(
        "    static const uint8_t expected",
        "    times[1] = now();\n    static const uint8_t expected",
    )
    .replace(
        "    for (size_t i = 0; i < MAMBA_FLOATS;",
        "    times[2] = now();\n    for (size_t i = 0; i < MAMBA_FLOATS;",
    )
)
probe = (
    r"""
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ds4_sha256.h"
#include "ds4_qwen4_mamba_weights.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

static float *load(const char *path, double *times) {
    times[0] = now();
"""
    + validation
    + r"""
    times[3] = now();
    return weights;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    puts("rep,read_ms,digest_ms,finite_ms,total_ms");
    for (int rep = 0; rep <= 5; ++rep) {
        double times[4];
        float *weights = load(argv[1], times);
        if (!weights) return 1;
        printf("%d,%.4f,%.4f,%.4f,%.4f\n", rep, times[1]-times[0],
               times[2]-times[1], times[3]-times[2], times[3]-times[0]);
        free(weights);
    }
    return 0;
}
"""
)

with tempfile.TemporaryDirectory(dir=sys.argv[1]) as tmp:
    path = Path(tmp) / "probe"
    subprocess.run(
        [
            "cc",
            "-I.",
            "-O3",
            "-march=native",
            "-std=c99",
            "-ffp-contract=off",
            "-funsafe-math-optimizations",
            "-fno-finite-math-only",
            "-x",
            "c",
            "-",
            "-o",
            path,
            "-lm",
        ],
        text=True,
        input=probe,
        check=True,
    )
    subprocess.run([path, sys.argv[2]], check=True)
