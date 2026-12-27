# exubercore

A standalone C++ library around one routine, `exubercore::radf()`, the
recursive least-squares ADF, SADF, GSADF and BSADF statistic (Phillips, Shi
& Yu 2015). `radf_nested()` serves the critical-value tables, `radf_gls()`
is the no-intercept statistic of the time-transformed and sign-based tests
(since v0.5.0), `radf_wls()` is its weighted version for the SBZ test (since
v0.6.0), and `sim.hpp` holds the simulation loops behind the Monte Carlo and
bootstrap critical values. It uses Armadillo and the standard library only and has no R or
Python dependency.
[exuber](../exuber) calls it through Rcpp, and [pyexuber](../pyexuber) calls
it through pybind11, fetching it with CMake `FetchContent` at a pinned tag.
It is the shared numerical core of the two packages and is not meant to be
used on its own.

## Build

You need a system Armadillo with BLAS and LAPACK. Install it with
`apt install libarmadillo-dev`, `brew install armadillo`, or vcpkg's
`armadillo` port. `.github/workflows/ci.yml` has the exact invocation for
each operating system, including the Windows vcpkg toolchain-file flags.
Use those flags locally and do not invent new ones.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Numerics: read this before tightening a tolerance

For `lag > 0`, `radf()` applies a sequential Sherman-Morrison rank-1 update
across O(n^2) windows, so results cannot be guaranteed bit-identical across
toolchains at 1e-12. We checked that this is not a bug. Compiling the
unmodified pre-extraction source with the same toolchain reproduces the
identical drift, so it comes from compiler-flag floating-point behaviour.
The tests use 1e-9 for `lag > 0` and 1e-12 for the closed-form `lag == 0`
path. The golden fixtures are in `tests/fixtures/golden/`, frozen from
`rls_gsadf()` in `exuber`, and CHANGELOG.md records where they came from.

## Scope

Since v0.4.0 (2026-12-19) the library also runs the simulation loops of the
Monte Carlo, wild bootstrap and sieve bootstrap critical values
(`sim.hpp`): `radf_mc()`, `radf_wb()`, `radf_wb_ps()` and `radf_sb()`. The
v0.1.0 scope note had deferred them. They moved here because the per-path
overhead of R and Python dominated at small n, and because threads in C++
start in microseconds where R's future workers take seconds. Both
bindings now share one implementation and, given the same seed here,
give the same numbers. v0.5.0 added `radf_gls()` and its Monte Carlo
`radf_gls_mc()` for the same reason: the R and Python versions built the
whole (start, end) grid as n x n matrices for every replication, and the
critical values of the sign-based and time-transformed tests took minutes
at n = 800. v0.6.0 added `radf_wls()` and its bootstrap `radf_wb_wls()`
(the SBZ test), the common-bubble Monte Carlo `radf_common_mc()` and the
quantile monitoring boundary `quantile_boundary_mc()`, again because the R
and Python loops were slow: at n = 400 the R simulation of the QPSY boundary
took 24 s for 500 replications, and takes 0.1 s here on 8 threads. v0.7.0
added the QPWY/QPSY statistic itself, `quantile_stat_path()`, and its
bootstrap boundary, `quantile_boundary_boot()`: the R statistic called
`quantreg::rq.fit()` once for each of the about n^2/2 windows and took 30 to
45 s at n = 400, against 2.6 s here on one thread.

What a binding still does itself: argument checks and defaults, the
deterministic fits that feed a bootstrap (the null AR fit of
`radf_wb_ps()`, the sieve regressions of `radf_sb()`, lag selection),
turning its own seed into the `uint64` seed passed here, and the quantiles.
Date-stamping and the bubble DGP simulators stay in the host language.

Rules for the simulation code:
- Each replication draws from its own generator, seeded from
  `(seed, replication)`. Never share a generator across replications, or the
  result starts to depend on the thread count. `test_sim` checks this.
- Use the `Rng` class in `src/rng.hpp`, never `<random>` distributions:
  their output differs across standard libraries, which would break the
  match between exuber and pyexuber.
- Nothing inside a worker may call into R or Python, print, or touch shared
  state. Exceptions are caught per thread and rethrown on the caller.
- Nothing inside a worker may call BLAS or LAPACK, directly or through an
  Armadillo product, inverse or decomposition: some builds (vcpkg's OpenBLAS
  on Windows) are not safe on several threads. Write the linear algebra as
  loops, as `radf()` and `first_pc()` in `sim.cpp` do.

## Methodology record: `../docs/`

`../docs/` holds the provenance of the statistic (Phillips, Shi & Yu 2015
and the literature around it), every downstream method built on `radf()`,
and the binding that ships each one. `README.md` there is the map, and
`parity.md` is the per-method table. The validation record of this library
is the golden-fixture suite described above. If `radf()` ever gains a second
routine, verify its numbers in `../docs/replication/` first and freeze them
into `tests/fixtures/golden/` afterwards.

## Release mechanism

The library is not distributed through a package registry such as CRAN, PyPI
or the vcpkg registry. A release is a version in `CHANGELOG.md` plus a git
tag, and each downstream binding consumes it by pinning that tag in its
`CMakeLists.txt` (`FetchContent_Declare`). A change to the signature or the
behaviour of `radf()` means bumping the pin in both `exuber/src/` (Rcpp glue)
and `pyexuber/` (pybind11 glue), so check both before treating a core change
as finished, as the root `CLAUDE.md` says. There is no deprecation cycle yet.
The library is pre-1.0 and has no consumers
outside the two bindings in this workspace, so a breaking change needs only
the pin bumped everywhere and no compatibility shim.

## Writing style (all user-facing text)

Applies to READMEs, vignettes, the website, `docs/`, NEWS/CHANGELOG,
roxygen and docstrings, and any prose a reader sees. Code comments and
CLAUDE.md files follow it too.

**Voice.** An applied economist writing for colleagues who also want
ordinary readers to be able to run the test. Precise, sober, a little
plain-spoken. Define a term at first use (what "explosive" means, what a
critical value is for) and give the idea in words before the formula.

**Rewrite, do not substitute.** Swapping an em dash for a comma, colon or
hyphen keeps the machine-written rhythm and is not acceptable. If a
sentence needed a dash, it was carrying two thoughts: split it into two
sentences, or fold the aside into the grammar (a relative clause, a
parenthesis only for a true aside, or a separate sentence). No U+2014 and
no spaced hyphen standing in for one. En dashes stay for numeric ranges
and joint names (Phillips–Shi–Yu).

**Patterns to remove at the sentence level.**
- Fragments stacked for effect, and "X, not Y" or "not just X, but Y"
  framings. State the claim directly.
- Triplets used for rhythm, and sentences that announce what they are about
  to say ("Importantly,", "It is worth noting that", "In essence").
- Telegraphic notes (dropped articles, arrows, semicolon chains, "confirmed,
  zero new code"). Write full sentences with a subject and a verb.
- Status-report voice: "genuinely", "confirmed", "now done", "picked
  clean", "the most topical candidate". Say what is true and give the date
  if it matters.
- Marketing and filler words: seamlessly, robust (unless a statistical
  sense is stated), leverage, delve, comprehensive, powerful, crucial,
  landscape, journey, "under the hood", "a rich set of".
- Hedge stacks, and bold used as emphasis inside running prose.
- Self-reference to the writing process ("this resolves the question this
  file flagged", "an earlier pass"). Keep history in dated notes, not in
  the body of explanations.

**Do keep.** Formulas, numbers, citations, function names and every fact.
This is a change of language, not of content. Vary sentence length. Prefer
"we" or the imperative to the passive, and say what a function does and

<!-- knowledge:start -->
## Knowledge wiki
This repo's wiki lives in `./wiki` (committed with the code; overview: `wiki/exubercore.md`). It is linked into the
shared vault at `./knowledge` (-> C:\Users\User\knowledge), where `knowledge/CLAUDE.md` holds the rules (frontmatter, wikilinks, INGEST/QUERY/LINT).
- Open work: skill `task`, board `knowledge/tasks/exubercore/BOARD.md`. No other task or todo list. Work for another repo: `python knowledge/scripts/tasks.py add --repo <name> --group Triage "..."`.
- Write the wiki to the repo wiki standard: `knowledge/REPO-WIKI.md` (layout, page types, frontmatter, links). Scaffold pages with `python knowledge/scripts/new_page.py exubercore architecture|decision|runbook|integration|concept "<Title>"`.
- Update the wiki page that describes a behaviour in the same change that alters it; then run `python knowledge/scripts/reindex.py` and `python knowledge/scripts/lint.py`.
- Find things with `python knowledge/scripts/search.py "<terms>"` before browsing `knowledge/wiki/INDEX.md`. Never edit `knowledge/raw/`.
<!-- knowledge:end -->
