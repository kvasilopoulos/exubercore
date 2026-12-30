# Changelog

## Unreleased

- `radf()` and `radf_nested()` measure the lagged level from its first
  observation. Every regression has an intercept, so the statistics are the
  same in exact arithmetic, but the sums of squares no longer lose the digits
  that a large level takes up. Adding 1e7 to a random walk of 200
  observations used to move the statistics by up to 0.009 without lags and
  0.027 with five lags, and now leaves them unchanged. Other values change
  in the last digits only, and the golden fixtures agree as before.
- `radf_sb()` reads the order of the sieve autoregression from `coef`, so it
  need not be `lag + 1`, and has a new last argument `center`. The default
  `true` centers each resample of residuals as before. Existing calls return
  the same values. A sieve of order `lag` with `center = false` is the
  bootstrap of Appendix B of Pavlidis et al. (2016).
- `radf()` is about 2 to 5 times faster for lags 0 to 4. The faster loops
  alone return values bit-identical to v0.7.0 with GCC on x86-64. At n = 1000 with
  one lag a call takes 6 ms where it took 28 to 35 ms. Two neighbouring
  window starts advance together (with SSE2 on x86-64, and with plain
  doubles on other processors such as ARM), the number of regressors is
  known at compile time for lags 1 to 4, only the upper triangle of
  (X'X)^-1 is updated, and the matrix of all t-statistics is replaced by
  running maxima. Lags above 4 run one window start at a time and gain about
  20%.
- `radf_nested()` runs on the same loops as `radf()` and its loops
  are also bit-identical to v0.7.0 with GCC on x86-64. It no longer stores a matrix
  of maxima for every distinct minimum window. On 14 threads a path of
  length 4000 is about 2 times faster at lag 0 and 5 to 6 times faster at
  lags 1 to 4.
- `quantile_stat_path()` and `quantile_boundary_boot()` could stop at a line
  that is not the quantile-regression solution when three or more points lie
  on it. Tied first differences cause this, and a bootstrap resample always
  has them. In 57,000 resampled windows, v0.7.0 returned a slope of exactly 1
  with a higher check loss than quantreg's in 9; none changed the maximum of
  a path. The solver now also tests a rotation about every point on the line
  when it stops, which proves optimality, and all 57,000 windows agree with
  `rq.fit()` to 1e-13. The new fixture `quant_qpwy_ties` is one of those
  resamples.

## v0.7.0

- `quantile_stat_path()` computes the QPWY and QPSY monitoring statistics of
  Wu, Shi & Wu (2025) on every window, on several threads. The fit on a
  window is an exact linear quantile regression of y_t on (1, y_{t-1}): the
  solution passes through two data points, and the search rotates the line
  about one of them, then the other, until neither rotation lowers the check
  loss, starting from the solution of the previous window. The density of
  the differences comes from a Gaussian kernel with R's `bw.nrd0()`
  bandwidth. The golden fixtures `tests/fixtures/golden/quant_*`, frozen from
  exuber's R statistic paths (quantreg's `rq.fit(method = "br")` on every
  window) on five series and three quantiles, agree to 1e-14.
- `quantile_boundary_boot()` runs the bootstrap boundary of the same paper
  (Algorithm 1): each replication resamples the demeaned differences,
  cumulates them and returns the largest statistic of its path. `test_sim`
  rebuilds a replication from its own stream.
- At n = 400 a QPSY path takes 2.6 s on one thread, against 30 to 45 s in R.

## v0.6.0

- Added `radf_wls()` in `radf.hpp`: the weighted (WLS) version of
  `radf_gls()`, the feasible BZ statistic of Harvey, Leybourne & Zu (2019),
  whose supremum is their supBZ. Each observation is weighted by the inverse
  of a variance estimate the caller supplies. It is a port of exuber's R
  `wls_dfstat_grid()`, whose output on three series (a random walk, a
  series with a volatility break, and one whose flat start makes the early
  windows invalid) is frozen in `tests/fixtures/golden/wls_*`. The port
  agrees with them to 1e-14.
- Added three simulation loops to `sim.hpp`, with the seeding and threading
  rules of v0.4.0:
  - `radf_wb_wls()`, the wild bootstrap of `radf_wls()` behind the SBZ
    critical values. Its paths are those of `radf_wb()` with normal
    multipliers, the same paths for the same seed, and on request it adds
    the SADF of `radf()` on each path, which the union test of the paper
    needs.
  - `radf_common_mc()`, the Monte Carlo of the common-bubble test of Chen,
    Phillips & Shi (2023): `radf()` on the first principal component of N
    independent random walks. The principal component comes from power
    iteration written as plain loops, because Armadillo hands larger
    products to BLAS and BLAS is not safe on worker threads with every
    build (see v0.5.1).
  - `quantile_boundary_mc()`, the null path suprema behind the QPWY and
    QPSY monitoring boundaries of Wu, Shi & Wu (2025), from prefix sums
    over every window.
  The R and Python versions they replace took seconds to minutes at
  n = 200 to 400. In R the QPSY boundary took 73 s at n = 400.
- The random-number generator moved from `sim.cpp` to the internal header
  `src/rng.hpp`, which is not installed. `test_sim` uses it to regenerate
  the draws of a replication, and checks `quantile_boundary_mc()` against a
  direct fit of every window (to 9e-16) and `radf_common_mc()` against
  `radf()` on LAPACK's principal component (to 2e-13).

## v0.5.2

- `radf.cpp` and `sim.cpp` turn off floating-point contraction with
  `#pragma GCC optimize("fp-contract=off")` at the top of the file, in place
  of the `-ffp-contract=off` compile option of v0.5.1. The option reached
  only CMake builds, and R CMD check rejects it as a non-portable flag in a
  package's Makevars, so exuber's build fused multiply-adds on FMA targets.
  The pragma travels with the source. With it, GCC compiles both files to
  the same machine code as with the option.

## v0.5.1

- `radf()` and `radf_nested()` invert the cross-product matrix of the first
  window with a Cholesky factorisation written out in the library and no
  longer call LAPACK's `inv_sympd()`. The simulation loops call `radf()`
  from several threads at once, and vcpkg's OpenBLAS on Windows is not safe
  for that: it reported well-conditioned matrices as singular, which broke
  `radf_mc()` with lags and the lagged bootstraps on Windows. The golden
  fixtures still agree to 2e-13.
- The library is compiled with `-ffp-contract=off` under GCC and Clang. On
  targets with FMA (Ubuntu's amd64v3 builds default to x86-64-v3) the
  compiler fused multiply-adds on some vectorised code paths and not on
  others, and the choice depended on buffer alignment. The last bit of
  `radf()` then depended on the thread that ran it, and the simulation
  results on the thread count.

## v0.5.0

- Added `radf_gls()` in `radf.hpp`: the recursive Dickey-Fuller statistics
  without an intercept, on a series demeaned by its first observation. It is
  the statistic of the time-transformed test (Kurozumi, Skrobotov & Tsarev
  2024) and, on cumulated signs, of the sign-based tests (Harvey, Leybourne
  & Zu 2020). It returns the layout of `radf()`. It is a port of exuber's R
  `gls_dfstat_grid()`, whose output on four series (a random walk, a sign
  and a demeaned sign series, and a series whose flat start makes the early
  windows invalid) is frozen in `tests/fixtures/golden/gls_*`. The port
  agrees with them to 5e-15.
- Added `radf_gls_mc()` in `sim.hpp`: its Monte Carlo under a random walk,
  on the series itself or on its cumulated or recursively demeaned signs.
  It follows the seeding and threading rules of v0.4.0. At n = 400 the 95%
  SADF quantiles are 2.71 and 2.76, against the asymptotic 2.626
  (Whitehouse 2019) and 2.734 (Harvey, Leybourne & Zu 2020, Table 1).

## v0.4.0

- Added `sim.hpp` with the simulation loops of the Monte Carlo and bootstrap
  critical values, which the bindings used to run in R and Python:
  `radf_mc()` (driftless random walk), `radf_wb()` (wild bootstrap of Harvey,
  Leybourne, Sollis & Taylor 2016, with normal, Rademacher or Hafner 2020
  multipliers), `radf_wb_ps()` (wild bootstrap of Phillips & Shi 2020) and
  `radf_sb()` (panel sieve bootstrap of Pavlidis et al. 2016). Each returns
  one column per replication. The data-generating processes are ports of
  exuber 2.1.0's R code, including its fixes to `radf_wb_ps_cv()` and
  `radf_sb_cv()`.
- Replications run on `std::thread` workers (`nthreads`, where 0 means every
  hardware thread). Replication i draws from its own xoshiro256** generator
  seeded from `(seed, i)`, so the result depends on the seed only. Normal
  and uniform draws are computed by the library and not by `<random>`, so
  the same seed gives the same numbers with every compiler and standard
  library.
- The library now links `Threads::Threads`, and `test_sim` checks thread
  invariance, output shapes, argument errors and the Monte Carlo ADF tail.
- This reverses the v0.1.0 scope note that left these loops in the bindings.

## v0.3.1

- This release fixes a precision problem in the closed-form SSR introduced in
  v0.3.0. `radf()` and `radf_nested()` now regress `dy` instead of `y` on
  the same regressors and take the t-statistic on `gamma = beta - 1`. The
  statistic is identical, but `SSR = dy'dy - b'X'dy` is a well-conditioned
  quantity. With `y` as the regressand, the R^2 of the level regression is
  close to 1, so the two O(y^2) sums nearly cancelled and the `lag > 0` path
  was sensitive, at first order, to Sherman-Morrison drift in `b`. At
  n = 2000 with levels around 500 it differed from `lm()` by about 1e-5,
  whereas v0.2.0 with explicit residuals differed by about 2e-8. The error
  is now about 3e-11 for lag 0 and lag 1 at that size, and the golden
  fixtures agree to 9e-14 (lag 0) and 2e-12 (lag 2). The speed is the same
  as in v0.3.0.

## v0.3.0

- `radf()` is now O(n^2) instead of O(n^3). Both branches keep running
  cross-products across the window grid and use the closed-form
  `SSR = y'y - b'X'y` that `radf_nested()` introduced. Before, the full
  residual vector was formed again for each of the roughly n^2/2 windows.
  With `lag == 0` the per-window pass `u = y - a - b x` is gone. With
  `lag > 0` the code still updates `(X'X)^-1` by Sherman-Morrison, but it no
  longer recomputes `X b` for each window, and it works on plain arrays
  instead of Armadillo temporaries. The output is unchanged: the golden
  fixtures agree to 2e-13 (lag 0) and 1e-11 (lag 2), and the `radf_nested()`
  cross-checks are as before. At n = 400 a path takes a few milliseconds
  instead of about 140 ms. Every Monte Carlo or bootstrap critical-value
  loop downstream pays this cost once per replication.

## v0.2.0

- Added `exubercore::radf_nested()`. It returns the `radf()` statistics for
  every sample size `n` in `[n_min, N]` of one path in a single O(N^2) sweep.
  Every window that a smaller `n` uses is a prefix window of the full path,
  so one pass over the (start, end) triangle serves all `n`. The pass keeps
  running sufficient statistics (`SSR = y'y - b'X'y`) and does not re-form
  residuals. The function returns the `badf` row (`W(0, e)` for every end
  `e`) and `gsadf` for each `n`. It does not return the `bsadf` sequences,
  because the critical values in exuber use only `cummax(badf)`. It was built
  to simulate critical-value tables for a whole grid of `n` at once. For
  N = 4000 a path costs about 0.2 s (lag 0) to 4 s (lag 4), where summing
  per-`n` calls to `radf()` takes hours.
- A new test compares `radf_nested()` with `radf()` on every prefix of a
  fixed-seed random walk for lags 0, 1, 2 and 4. The two agree to about
  1e-11, against a tolerance of 1e-7.
- `radf()` itself is unchanged.

## v0.1.0

- Initial extraction of `exubercore::radf()`, the recursive least-squares
  ADF, SADF, GSADF and BSADF statistic (Phillips, Shi & Yu 2015). It was
  ported unchanged from `rls_gsadf()` in `exuber` (the source before the
  refactor) and uses Armadillo only, with no Rcpp or R dependency.
- This release contains only the costly numerical routine. Critical-value
  generation by Monte Carlo, wild bootstrap and sieve bootstrap,
  date-stamping and the bubble DGP simulators stay in the R code of
  `exuber` for now. They are driven by random number generators and call
  this routine repeatedly, and porting them is deferred.
- The golden fixtures in `tests/fixtures/golden/` were frozen from the
  `exuber` R package, by running `rls_gsadf()` on fixed-seed inputs at lags
  0, 1 and 2 and two sample sizes. The test tolerance is `1e-12` for the
  closed-form `lag == 0` path and `1e-9` for `lag > 0`. The `lag > 0` path
  is an O(n^2) sequential Sherman-Morrison update that accumulates
  floating-point drift across toolchains beyond 1e-12, even for identical
  source. We checked this by compiling the unmodified pre-extraction source
  with the same toolchain: it showed the same drift against the same golden
  output.
