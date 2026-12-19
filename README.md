# exubercore

exubercore is a standalone C++ library that computes the recursive
least-squares ADF, SADF, GSADF and BSADF test statistics of Phillips, Shi and
Yu (2015). These are the statistics behind the `exuber` R package. The
library has no R or Python dependency: it takes an Armadillo matrix and
returns an `arma::vec`.

The core routine is `exubercore::radf()` (see
[include/exubercore/radf.hpp](include/exubercore/radf.hpp)), extracted
unchanged from `rls_gsadf()` in `exuber`, together with `radf_nested()` for
the critical-value tables and `radf_gls()`, the no-intercept statistic of
the time-transformed and sign-based tests. [include/exubercore/sim.hpp](include/exubercore/sim.hpp)
runs the simulations behind Monte Carlo and bootstrap critical values:
`radf_mc()` (random walk under the null), `radf_wb()` (wild bootstrap of
Harvey et al. 2016), `radf_wb_ps()` (wild bootstrap of Phillips & Shi 2020)
`radf_sb()` (panel sieve bootstrap of Pavlidis et al. 2016) and
`radf_gls_mc()` (random walk, cumulated signs or demeaned signs, for
`radf_gls()`). Each
replication has its own random-number stream, so a seed gives the same
result on any number of threads and with any compiler. Date-stamping and
the bubble DGP simulators remain in the host language of each binding.

## Build

You need a system installation of Armadillo with BLAS and LAPACK. Install
it with `apt install libarmadillo-dev`, `brew install armadillo`, or the
`armadillo` port in vcpkg.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

## Numerics

For `lag > 0`, `radf()` applies a sequential Sherman-Morrison rank-1 update
across O(n^2) windows. Results therefore cannot be guaranteed bit-identical
across toolchains at 1e-12. The CHANGELOG describes the check showing that
this is floating-point drift from compiler flags and not a correctness
problem. The closed-form `lag == 0` path agrees to 1e-12 across toolchains.
