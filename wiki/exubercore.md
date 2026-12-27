---
title: exubercore
type: project
status: active
created: 2026-12-19
updated: 2026-12-27
sources: []
tags: [project, tool]
verified_commit: 91983092ff7a4ace3fa6fce57fec64a22e630266
files: [CMakeLists.txt, include, src, tests, .github/workflows]
---
# exubercore

C++ library that computes the recursive ADF, SADF, GSADF and BSADF statistics and runs the simulations behind their critical values. It is the numerical core that the R and Python packages share.

## Stack
C++ with Armadillo, BLAS and LAPACK, built with CMake. It has no R or Python dependency.

## Run and test
`cmake -B build -DCMAKE_BUILD_TYPE=Release`, `cmake --build build`, then `ctest --test-dir build --output-on-failure`. Armadillo must be installed first. `.github/workflows/ci.yml` has the exact flags for each operating system.

## Layout
- `include/exubercore/radf.hpp`, `src/radf.cpp` the statistics
- `include/exubercore/sim.hpp`, `src/sim.cpp` the Monte Carlo and bootstrap loops, with their own random numbers in `src/rng.hpp`
- `tests/fixtures/golden/` reference results frozen from the original R code

## Boundaries
- Each replication has its own random-number stream, so a seed gives the same result on any number of threads and in both packages. The repo `CLAUDE.md` has the rules that keep this true.
- Results with `lag > 0` differ slightly between compilers. The tests allow 1e-9 there and 1e-12 for `lag = 0`.
- Argument checks, date-stamping and the bubble simulators belong to the packages that use the library.

## Release
There is no package registry. Each consumer pins a commit or tag: `exuber` copies the source in, and `pyexuber` fetches it at build time. A change to the code means re-pinning both.

Related: [[projects/exuber/exuber]], [[projects/pyexuber/pyexuber]] and [[projects/exubercrit/exubercrit]] use it; [[projects/exuber-project/exuber-project]] has the version policy. [[conventions]].
