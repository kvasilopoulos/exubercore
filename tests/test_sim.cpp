// Checks of the simulation routines in sim.hpp: the result depends on the
// seed only (not on the number of threads), the output has the documented
// shape, bad arguments throw, and the Monte Carlo ADF distribution has the
// known right tail. The distributions themselves are checked against the R
// implementations in exuber's test suite.
#include "exubercore/radf.hpp"
#include "exubercore/sim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include <thread>
#include <cfenv>
#include <cstring>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[%s] %s\n", ok ? " OK " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

bool same(const arma::mat& a, const arma::mat& b) {
  if (a.n_rows != b.n_rows || a.n_cols != b.n_cols) return false;
  for (arma::uword i = 0; i < a.n_elem; ++i) {
    const bool both_nan = std::isnan(a(i)) && std::isnan(b(i));
    if (!both_nan && a(i) != b(i)) {
      std::printf("       first difference at element %u (row %u, column %u): %.17g vs %.17g\n",
                  static_cast<unsigned>(i), static_cast<unsigned>(i % a.n_rows),
                  static_cast<unsigned>(i / a.n_rows), a(i), b(i));
      return false;
    }
  }
  return true;
}

bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// A deterministic trending series, so the bootstraps have data to work on.
arma::vec walk(int n, double drift) {
  arma::vec y(n);
  double level = 10.0;
  for (int t = 0; t < n; ++t) {
    level += drift + std::sin(0.7 * t) + 0.01 * t;
    y(t) = level;
  }
  return y;
}

// TEMPORARY probe: the first window of radf() written out, with every intermediate.
__attribute__((noinline)) void first_window(const arma::mat& m, int start, double* o) {
  const double* y = m.colptr(0);
  const double* x = m.colptr(1);
  double sx = 0, sd = 0, sxx = 0, sxd = 0, sdd = 0;
  for (int e = 0; e < start; ++e) {
    const double d = y[e] - x[e];
    sx += x[e]; sd += d; sxx += x[e] * x[e]; sxd += x[e] * d; sdd += d * d;
  }
  const int T = start;
  o[0] = sx; o[1] = sd; o[2] = sxx; o[3] = sxd; o[4] = sdd;
  o[5] = sxx - sx * sx / T;
  o[6] = sxd - sx * sd / T;
  o[7] = sdd - sd * sd / T;
  o[8] = o[6] / o[5];
  o[9] = o[7] - o[8] * o[6];
  o[10] = o[8] / std::sqrt(o[9] / (T - 2) / o[5]);
}

}  // namespace

int run() {
  using namespace exubercore;
  const int n = 80, minw = 15;

  // Monte Carlo
  {
    const arma::mat a = radf_mc(n, minw, 40, 0, 1, 1);
    const arma::mat b = radf_mc(n, minw, 40, 0, 1, 4);
    const arma::mat c = radf_mc(n, minw, 40, 0, 2, 1);
    check(a.n_rows == 2u * (n - minw) + 3 && a.n_cols == 40u, "radf_mc shape");
    check(same(a, b), "radf_mc: 1 and 4 threads give the same result");
    check(!same(a, c), "radf_mc: another seed gives another result");
    const arma::mat d = radf_mc(n, minw, 40, 2, 1, 3);
    check(d.n_rows == 2u * (n - minw - 2) + 3 && same(d, radf_mc(n, minw, 40, 2, 1, 1)),
          "radf_mc with lag 2: shape and thread invariance");

    // The 95% quantile of the full-sample ADF statistic under the null is
    // -0.08 asymptotically (Phillips, Wu & Yu 2011). With 4000 paths of
    // length 400 its standard error is about 0.02.
    const int big_n = 400, reps = 4000;
    const arma::mat mc = radf_mc(big_n, 40, reps, 0, 2026, 0);
    arma::vec adf = mc.row(big_n - 40).t();
    adf = arma::sort(adf);
    const double q95 = adf(static_cast<arma::uword>(0.95 * reps));
    std::printf("       ADF 95%% quantile: %.3f\n", q95);
    check(std::abs(q95 - (-0.08)) < 0.12, "radf_mc: ADF 95% quantile near -0.08");
  }

  const arma::vec y = walk(n, 0.3);

  // Wild bootstrap (Harvey et al. 2016)
  for (int dist = 0; dist <= 2; ++dist) {
    const arma::mat a = radf_wb(y, minw, 30, dist, 5, 1);
    const arma::mat b = radf_wb(y, minw, 30, dist, 5, 3);
    check(a.n_rows == 2u * (n - minw) + 3 && same(a, b),
          "radf_wb dist " + std::to_string(dist) + ": shape and thread invariance");
  }

  // Wild bootstrap (Phillips & Shi 2020)
  {
    const arma::vec phi = {0.4, -0.1};
    const arma::vec dy = arma::diff(y);
    const arma::vec eps = dy.head(n - 3) - 0.3;
    const arma::mat a = radf_wb_ps(y, phi, eps, 0, minw, 2, 30, 8, 1);
    const arma::mat b = radf_wb_ps(y, phi, eps, 0, minw, 2, 30, 8, 4);
    check(a.n_rows == 2u * (n - minw - 2) + 3 && same(a, b),
          "radf_wb_ps: shape and thread invariance");
    const arma::mat c = radf_wb_ps(y, arma::vec(), eps, 50, minw, 0, 30, 8, 2);
    check(c.n_rows == 2u * (50 - minw) + 3, "radf_wb_ps with tb = 50 and no lags: shape");
  }

  // Panel sieve bootstrap (Pavlidis et al. 2016)
  {
    const int lag = 1, nc = 3, nres = n - 2 - lag;
    arma::mat panel(n, nc);
    for (int j = 0; j < nc; ++j) panel.col(j) = walk(n, 0.1 * (j + 1));
    arma::mat res(nres, nc), coef(nc, lag + 2), init(nc, lag + 1);
    for (int j = 0; j < nc; ++j) {
      const arma::vec dy = arma::diff(panel.col(j));
      res.col(j) = dy.tail(nres) - arma::mean(dy);
      coef.row(j) = arma::rowvec({arma::mean(dy), 0.2, -0.05});
      init(j, 0) = dy(1);  // most recent first
      init(j, 1) = dy(0);
    }
    const arma::mat a = radf_sb(panel, res, coef, init, minw, lag, 30, 3, 1);
    const arma::mat b = radf_sb(panel, res, coef, init, minw, lag, 30, 3, 4);
    check(a.n_rows == static_cast<arma::uword>(n - minw - lag) && a.n_cols == 30u && same(a, b),
          "radf_sb: shape and thread invariance");
    check(throws([&] { radf_sb(panel, res.rows(1, nres - 1), coef, init, minw, lag, 30, 3, 1); }),
          "radf_sb: wrong residual length throws");
  }

  {  // radf_gls_mc: thread invariance, shape, and the published right tails
    for (int tr = 0; tr <= 2; ++tr) {
      const arma::mat a = radf_gls_mc(n, minw, 40, tr, 5, 1);
      const arma::mat b = radf_gls_mc(n, minw, 40, tr, 5, 4);
      check(a.n_rows == 2u * (n - minw) + 3 && a.n_cols == 40u && same(a, b),
            "radf_gls_mc transform " + std::to_string(tr) + ": shape and thread invariance");
    }
    // SADF 95% quantiles at minw/n = 0.1 against the asymptotic values:
    // 2.626 for the GLS-demeaned statistic (Whitehouse 2019) and 2.734 for
    // sPWY (Harvey, Leybourne & Zu 2020, Table 1). n = 400 is finite, so the
    // bounds are loose.
    const int nn = 400, mw = 40, reps = 2000;
    const double asy[] = {2.626, 2.734};
    for (int tr = 0; tr <= 1; ++tr) {
      const arma::mat m = radf_gls_mc(nn, mw, reps, tr, 11, 0);
      arma::rowvec sadf = m.row(nn - mw + 1);
      const double q95 = arma::as_scalar(arma::quantile(sadf, arma::vec{0.95}));
      check(std::abs(q95 - asy[tr]) < 0.25,
            "radf_gls_mc transform " + std::to_string(tr) + ": SADF 95% quantile " +
                std::to_string(q95) + " near " + std::to_string(asy[tr]));
    }
    check(throws([&] { radf_gls_mc(n, minw, 5, 3, 1, 1); }), "radf_gls_mc: an unknown transform throws");
    check(throws([&] { radf_gls_mc(20, 19, 5, 0, 1, 1); }), "radf_gls_mc: min_win >= n - 1 throws");
  }

  check(throws([&] { radf_mc(n, minw, 0, 0, 1, 1); }), "zero replications throw");
  check(throws([&] { radf_mc(20, 20, 5, 0, 1, 1); }), "a series too short for min_win throws");
  check(throws([&] { radf_wb(y, minw, 5, 3, 1, 1); }), "an unknown multiplier throws");

  std::printf("%s\n", failures == 0 ? "all simulation checks passed" : "simulation checks FAILED");
  return failures == 0 ? 0 : 1;
}

int main() {
  // Unbuffered, so that a crash still shows how far the checks got.
  std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(__x86_64__) || defined(_M_X64)
  {  // TEMPORARY probe: floating-point control word on the main thread and a new thread
    unsigned w = 0;
    std::thread t([&] { w = _mm_getcsr(); });
    t.join();
    std::printf("MXCSR main %#x, new thread %#x, fegetround %d\n", _mm_getcsr(), w, std::fegetround());
  }
#endif
  {  // TEMPORARY probe: thread or call order?
    using namespace exubercore;
    const arma::vec y = walk(80, 0.3);
    const arma::mat a1 = radf_wb(y, 15, 30, 1, 5, 1), a2 = radf_wb(y, 15, 30, 1, 5, 1);
    const arma::mat b1 = radf_wb(y, 15, 30, 1, 5, 3), b2 = radf_wb(y, 15, 30, 1, 5, 3);
    std::printf("probe a1==a2 %d, b1==b2 %d, a1==b1 %d\n", same(a1, a2), same(b1, b2), same(a1, b1));
    arma::mat m(79, 2);
    for (int t = 1; t < 80; ++t) { m(t - 1, 0) = y(t); m(t - 1, 1) = y(t - 1); }
    const arma::vec r_main = radf(m, 15, 0);
    arma::vec r_thr;
    std::thread t([&] { r_thr = radf(m, 15, 0); });
    t.join();
    std::printf("probe radf main==thread %d\n", same(r_main, r_thr));
#if defined(__linux__)
    std::printf("probe compiler %s\n", __VERSION__);
    if (FILE* f = std::fopen("/proc/cpuinfo", "r")) {
      char line[512];
      while (std::fgets(line, sizeof line, f)) {
        if (std::strncmp(line, "model name", 10) == 0 || std::strncmp(line, "processor", 9) == 0 ||
            std::strncmp(line, "microcode", 9) == 0)
          std::printf("probe %s", line);
      }
      std::fclose(f);
    }
    {
      auto dump = [](const char* who, const std::fenv_t& e) {
        const unsigned char* b = reinterpret_cast<const unsigned char*>(&e);
        std::printf("probe fenv %s:", who);
        for (unsigned k = 0; k < sizeof e; ++k) std::printf(" %02x", b[k]);
        std::printf("\n");
      };
      std::fenv_t em, et;
      std::fegetenv(&em);
      dump("main", em);
      unsigned short cw_main = 0, cw_thr = 0;
      __asm__ volatile("fnstcw %0" : "=m"(cw_main));
      arma::vec r_dfl, r_copy;
      std::thread t1([&] {
        std::fegetenv(&et);
        __asm__ volatile("fnstcw %0" : "=m"(cw_thr));
        std::fesetenv(FE_DFL_ENV);
        r_dfl = radf(m, 15, 0);
        std::fesetenv(&em);
        r_copy = radf(m, 15, 0);
      });
      t1.join();
      dump("thread", et);
      std::printf("probe x87 cw main %#x thread %#x; thread after FE_DFL_ENV same %d, after main env same %d\n",
                  cw_main, cw_thr, same(r_dfl, r_main), same(r_copy, r_main));
    }
    {
      double om[11], ot[11];
      first_window(m, 15, om);
      std::thread t2([&] { first_window(m, 15, ot); });
      t2.join();
      const char* nm[11] = {"sx", "sd", "sxx", "sxd", "sdd", "sxx_c", "sxd_c", "sdd_c", "gamma", "ssr", "t"};
      for (int k = 0; k < 11; ++k)
        std::printf("probe step %-6s main %a thread %a %s\n", nm[k], om[k], ot[k], om[k] == ot[k] ? "" : "<<");
    }
    {
      auto build = [&](arma::vec& x, arma::vec& d, arma::vec& draw) {
        x = m.col(1);
        d = m.col(0) - x;
        draw.set_size(m.n_rows);
        for (arma::uword e = 0; e < m.n_rows; ++e) draw(e) = m(e, 0) - m(e, 1);
      };
      arma::vec xm, dm, rm, xt, dt, rt;
      build(xm, dm, rm);
      std::thread t3([&] { build(xt, dt, rt); });
      t3.join();
      std::printf("probe arma x same %d, d same %d, raw d same %d, main d==raw %d, thread d==raw %d\n",
                  same(xm, xt), same(dm, dt), same(rm, rt), same(dm, rm), same(dt, rt));
      for (arma::uword e = 0; e < dm.n_elem; ++e)
        if (dm(e) != dt(e) || dt(e) != rt(e)) {
          std::printf("probe d[%u] main %a thread %a raw %a\n", static_cast<unsigned>(e), dm(e), dt(e), rt(e));
          break;
        }
    }
    const int ncpu = static_cast<int>(std::thread::hardware_concurrency());
    for (int cpu = 0; cpu < ncpu; ++cpu) {
      for (int rep = 0; rep < 2; ++rep) {
        arma::vec r;
        int ran_on = -1;
        std::thread th([&] {
          cpu_set_t set;
          CPU_ZERO(&set);
          CPU_SET(cpu, &set);
          pthread_setaffinity_np(pthread_self(), sizeof set, &set);
          ran_on = sched_getcpu();
          r = radf(m, 15, 0);
        });
        th.join();
        std::printf("probe pinned cpu %d (ran on %d) rep %d: same as main %d, r(0) %.17g\n", cpu,
                    ran_on, rep, same(r, r_main), r(0));
      }
    }
#endif
    for (int k = 0; k < 4; ++k) {
      std::printf("probe col %d: a1 %.17g b1 %.17g\n", k, a1(0, k), b1(0, k));
    }
  }
  try {
    return run();
  } catch (const std::exception& e) {
    std::printf("uncaught exception: %s\n", e.what());
    return 1;
  }
}
