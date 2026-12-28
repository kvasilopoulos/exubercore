// Checks of the simulation routines in sim.hpp: the result depends on the
// seed only (not on the number of threads), the output has the documented
// shape, bad arguments throw, and the Monte Carlo ADF distribution has the
// known right tail. The distributions themselves are checked against the R
// implementations in exuber's test suite.
#include "exubercore/radf.hpp"
#include "exubercore/sim.hpp"
#include "../src/rng.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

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

std::string sci(double x) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2e", x);
  return buf;
}

// exuber's unroot() with lag 0: the levels and their first lag.
arma::mat unroot0(const arma::vec& y) {
  arma::mat m(y.n_elem - 1, 2);
  for (arma::uword t = 1; t < y.n_elem; ++t) {
    m(t - 1, 0) = y(t);
    m(t - 1, 1) = y(t - 1);
  }
  return m;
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

    // Sieve of order 0 without centring: each path is a walk of drawn steps
    const arma::mat steps(n - 1, nc, arma::fill::ones);
    const arma::mat s0 = radf_sb(panel, steps, arma::zeros(nc, 1), arma::mat(nc, 0), minw, lag, 5,
                                 3, 1, false);
    check(s0.n_rows == static_cast<arma::uword>(n - minw - lag), "radf_sb: sieve order 0");
    const arma::mat u = radf_sb(panel, res, coef, init, minw, lag, 30, 3, 1, false);
    check(!same(a, u), "radf_sb: center = false changes the paths");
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

  {  // radf_wb_wls: shape, thread invariance, and the paths of radf_wb()
    arma::vec sigma2(n - 1);
    for (int t = 0; t < n - 1; ++t) sigma2(t) = 1.0 + 0.5 * std::sin(0.1 * t) + (t > n / 2 ? 2.0 : 0.0);
    const int rows = 2 * (n - minw) + 3;
    const arma::mat a = radf_wb_wls(y, sigma2, minw, 30, false, 5, 1);
    const arma::mat b = radf_wb_wls(y, sigma2, minw, 30, false, 5, 4);
    const arma::mat c = radf_wb_wls(y, sigma2, minw, 30, true, 5, 3);
    check(a.n_rows == static_cast<arma::uword>(rows) && a.n_cols == 30u && same(a, b),
          "radf_wb_wls: shape and thread invariance");
    check(c.n_rows == a.n_rows + 1 && same(c.rows(0, rows - 1), a),
          "radf_wb_wls with_sadf: one more row, the others unchanged");
    const arma::mat wb = radf_wb(y, minw, 30, 0, 5, 1);
    check(same(c.row(rows), wb.row(n - minw + 1)),
          "radf_wb_wls with_sadf: the extra row is radf_wb()'s SADF for the same seed");
    check(throws([&] { radf_wb_wls(y, sigma2.head(n - 2), minw, 5, false, 1, 1); }),
          "radf_wb_wls: wrong sigma2 length throws");
  }

  {  // radf_common_mc: shape and thread invariance
    const arma::mat a = radf_common_mc(n, 4, minw, 30, 9, 1);
    const arma::mat b = radf_common_mc(n, 4, minw, 30, 9, 4);
    check(a.n_rows == 2u * (n - minw) + 3 && a.n_cols == 30u && same(a, b),
          "radf_common_mc: shape and thread invariance");
    check(a.is_finite(), "radf_common_mc: finite statistics");
    check(throws([&] { radf_common_mc(n, 1, minw, 5, 1, 1); }), "radf_common_mc: N < 2 throws");
  }

  {  // quantile_boundary_mc against a brute-force fit of every window,
     // on the draws of the same replications
    const int nn = 30, mw = 8;
    const arma::vec delta = {0.3, 0.9};
    for (int qpsy = 0; qpsy <= 1; ++qpsy) {
      const arma::mat sim = quantile_boundary_mc(nn, mw, 3, delta, qpsy == 1, 11, 2);
      double worst = 0.0;
      for (int i = 0; i < 3; ++i) {
        detail::Rng rng(11, i);
        arma::vec e(nn - 1), v(nn - 1), x(nn - 1);
        for (auto& z : e) z = rng.normal();
        for (auto& z : v) z = rng.normal();
        x(0) = 0.0;
        for (int k = 1; k < nn - 1; ++k) x(k) = x(k - 1) + e(k - 1);
        arma::vec best(2);
        best.fill(-arma::datum::inf);
        for (int hi = mw; hi <= nn - 1; ++hi) {
          for (int lo = 0; lo <= (qpsy ? hi - mw : 0); ++lo) {
            const arma::vec xb = x.subvec(lo, hi - 1) - arma::mean(x.subvec(lo, hi - 1));
            const double s = std::sqrt(arma::dot(xb, xb));
            const double q = arma::dot(xb, e.subvec(lo, hi - 1)) / s;
            const double z = arma::dot(xb, v.subvec(lo, hi - 1)) / s;
            for (int j = 0; j < 2; ++j) {
              best(j) = std::max(best(j), delta(j) * q + std::sqrt(1 - delta(j) * delta(j)) * z);
            }
          }
        }
        worst = std::max(worst, arma::abs(best - sim.col(i)).max());
      }
      check(worst < 1e-10, std::string("quantile_boundary_mc ") + (qpsy ? "QPSY" : "QPWY") +
                               " matches a brute-force fit of every window (max diff " +
                               sci(worst) + ")");
    }
  }

  {  // radf_common_mc against LAPACK's eigenvectors on the same panels
    const int nn = 60, nc = 4, mw = 12;
    const arma::mat sim = radf_common_mc(nn, nc, mw, 3, 21, 2);
    double worst = 0.0;
    for (int i = 0; i < 3; ++i) {
      detail::Rng rng(21, i);
      arma::mat panel(nn, nc);
      for (int j = 0; j < nc; ++j) {
        double level = 0.0;
        for (int t = 0; t < nn; ++t) panel(t, j) = level += rng.normal();
      }
      const arma::mat xc = panel.each_row() - arma::mean(panel, 0);
      arma::vec eigval;
      arma::mat eigvec;
      arma::eig_sym(eigval, eigvec, xc.t() * xc);
      const arma::vec f = xc * eigvec.col(nc - 1);
      const arma::vec plus = radf(unroot0(f), mw, 0), minus = radf(unroot0(-f), mw, 0);
      worst = std::max(worst, std::min(arma::abs(plus - sim.col(i)).max(),
                                       arma::abs(minus - sim.col(i)).max()));
    }
    check(worst < 1e-8, "radf_common_mc matches radf() on the LAPACK principal component (max diff " +
                            sci(worst) + ")");
  }

  {  // quantile_boundary_mc
    const arma::vec delta = {0.2, 0.5, 0.8, 1.0};
    const arma::mat a = quantile_boundary_mc(n, minw, 40, delta, false, 4, 1);
    const arma::mat b = quantile_boundary_mc(n, minw, 40, delta, false, 4, 4);
    const arma::mat s = quantile_boundary_mc(n, minw, 40, delta, true, 4, 3);
    check(a.n_rows == 4u && a.n_cols == 40u && same(a, b),
          "quantile_boundary_mc QPWY: shape and thread invariance");
    check(same(s, quantile_boundary_mc(n, minw, 40, delta, true, 4, 1)),
          "quantile_boundary_mc QPSY: thread invariance");
    check(arma::all(arma::vectorise(s >= a)),
          "quantile_boundary_mc: QPSY's windows include QPWY's, so its supremum is no smaller");
    // With delta = 1, U is the Dickey-Fuller functional Q alone, and QPWY's
    // supremum over expanding windows is a sup-DF statistic: its 95%
    // quantile at r0 = 0.1 is about 1.49 asymptotically (Phillips, Wu & Yu
    // 2011). The bound is loose for n = 400.
    const arma::mat big = quantile_boundary_mc(400, 40, 2000, arma::vec{1.0}, false, 12, 0);
    const double q95 = arma::as_scalar(arma::quantile(big.row(0), arma::vec{0.95}));
    check(std::abs(q95 - 1.49) < 0.25,
          "quantile_boundary_mc: sup-DF 95% quantile " + std::to_string(q95) + " near 1.49");
    check(throws([&] { quantile_boundary_mc(n, minw, 5, arma::vec{1.5}, false, 1, 1); }),
          "quantile_boundary_mc: delta outside [-1, 1] throws");
    check(throws([&] { quantile_boundary_mc(n, n, 5, delta, true, 1, 1); }),
          "quantile_boundary_mc: min_win > n - 1 throws");
  }

  {  // quantile_stat_path and quantile_boundary_boot; the statistic itself
     // is checked against R's rq.fit() in test_radf.
    const int qn = 60, qw = 10;
    const arma::vec qy = y.head(qn);
    check(same(quantile_stat_path(qy, 0.3, qw, true, 1), quantile_stat_path(qy, 0.3, qw, true, 4)),
          "quantile_stat_path QPSY: thread invariance");
    for (int qpsy = 0; qpsy <= 1; ++qpsy) {
      const std::string lab = qpsy ? "QPSY" : "QPWY";
      const arma::vec a = quantile_boundary_boot(qy, 0.5, qw, 12, qpsy == 1, 7, 1);
      const arma::vec b = quantile_boundary_boot(qy, 0.5, qw, 12, qpsy == 1, 7, 4);
      check(a.n_elem == 12u && same(a, b), "quantile_boundary_boot " + lab + ": shape and thread invariance");
      // Rebuild replication 5 from its own stream.
      arma::vec u = arma::diff(qy);
      u -= arma::mean(u);
      detail::Rng rng(7, 5);
      arma::vec ystar(qn, arma::fill::zeros);
      for (int t = 1; t < qn; ++t) ystar(t) = ystar(t - 1) + u(static_cast<int>(rng.unif() * (qn - 1)));
      const double expect = quantile_stat_path(ystar, 0.5, qw, qpsy == 1, 1).max();
      check(a(5) == expect, "quantile_boundary_boot " + lab + ": replication 5 is the largest statistic of its path");
    }
    check(arma::all(quantile_boundary_boot(qy, 0.5, qw, 12, true, 7, 2) >=
                    quantile_boundary_boot(qy, 0.5, qw, 12, false, 7, 2)),
          "quantile_boundary_boot: QPSY's windows include QPWY's, so its largest value is no smaller");
    check(quantile_boundary_boot(arma::vec(qn, arma::fill::ones), 0.5, qw, 3, false, 1, 1).has_nan(),
          "quantile_boundary_boot: a flat series gives NaN");
    check(throws([&] { quantile_stat_path(qy, 1.0, qw, false, 1); }), "quantile_stat_path: tau = 1 throws");
    check(throws([&] { quantile_stat_path(qy, 0.5, 1, false, 1); }), "quantile_stat_path: min_win < 2 throws");
    check(throws([&] { quantile_boundary_boot(qy, 0.5, qn, 5, false, 1, 1); }),
          "quantile_boundary_boot: min_win > n - 1 throws");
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
  try {
    return run();
  } catch (const std::exception& e) {
    std::printf("uncaught exception: %s\n", e.what());
    return 1;
  }
}
