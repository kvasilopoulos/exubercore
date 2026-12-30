// Compares exubercore::radf() against golden fixtures frozen from the
// current (pre-extraction) exuber R package's rls_gsadf(). Fixture format:
// <name>_input.csv (yxmat, header row + numeric rows), <name>_params.csv
// (min_win,lag,n_rows,n_cols header + one row), <name>_output.csv (value
// header + one column of expected results).
//
// The gls_* fixtures freeze exuber's R gls_dfstat_grid() for radf_gls():
// <name>_input.csv is the series y, <name>_params.csv holds min_win and n,
// and the output, in the layout of radf(), spells invalid entries NaN and
// -Inf.
//
// The quant_* fixtures freeze the statistic paths of exuber's R
// monitor_quantile() (quantreg's rq.fit(method = "br") on every window) for
// quantile_stat_path(): <name>_params.csv holds min_win, tau and qpsy.
// quant_qpwy_ties is a bootstrap resample, whose repeated differences put
// three or more points on one line; v0.7.0 stopped early on four windows.
#include "exubercore/radf.hpp"
#include "exubercore/sim.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<std::vector<double>> read_csv_matrix(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::string line;
  std::getline(f, line); // header
  std::vector<std::vector<double>> rows;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::vector<double> row;
    std::string cell;
    while (std::getline(ss, cell, ',')) row.push_back(std::stod(cell));
    rows.push_back(row);
  }
  return rows;
}

arma::mat to_arma(const std::vector<std::vector<double>>& rows) {
  if (rows.empty()) return arma::mat();
  arma::mat m(rows.size(), rows[0].size());
  for (size_t i = 0; i < rows.size(); ++i)
    for (size_t j = 0; j < rows[i].size(); ++j) m(i, j) = rows[i][j];
  return m;
}

bool run_case(const std::string& fixtures_dir, const std::string& name) {
  auto input_rows = read_csv_matrix(fixtures_dir + "/" + name + "_input.csv");
  auto params_rows = read_csv_matrix(fixtures_dir + "/" + name + "_params.csv");
  auto output_rows = read_csv_matrix(fixtures_dir + "/" + name + "_output.csv");

  arma::mat yxmat = to_arma(input_rows);
  int min_win = static_cast<int>(params_rows[0][0]);
  int lag = static_cast<int>(params_rows[0][1]);

  arma::vec expected(output_rows.size());
  for (size_t i = 0; i < output_rows.size(); ++i) expected(i) = output_rows[i][0];

  arma::vec actual = exubercore::radf(yxmat, min_win, lag);

  if (actual.n_elem != expected.n_elem) {
    std::printf("[FAIL] %s: length mismatch actual=%zu expected=%zu\n",
                name.c_str(), (size_t)actual.n_elem, (size_t)expected.n_elem);
    return false;
  }

  double max_abs_diff = 0.0;
  for (arma::uword i = 0; i < actual.n_elem; ++i) {
    double a = actual(i), e = expected(i);
    double diff = (std::isnan(a) && std::isnan(e)) ? 0.0 : std::fabs(a - e);
    max_abs_diff = std::max(max_abs_diff, diff);
  }

  // The lag > 0 path performs O(total^2) sequential rank-1 (Sherman-Morrison)
  // updates; floating-point non-associativity across compilers/flags can
  // accumulate past 1e-12 even for identical source. We checked this by
  // compiling the unmodified pre-extraction exuber source with this same
  // toolchain and diffing against the same golden output, which showed the
  // same drift. The closed-form lag == 0 path holds 1e-12. The lag > 0 path
  // gets a looser bound that would still catch a real translation bug.
  double tol = lag == 0 ? 1e-12 : 1e-9;
  bool ok = max_abs_diff < tol;
  std::printf("[%s] %s: max_abs_diff=%.3e (n=%zu, min_win=%d, lag=%d)\n",
              ok ? "PASS" : "FAIL", name.c_str(), max_abs_diff,
              (size_t)actual.n_elem, min_win, lag);
  return ok;
}

// radf_gls() against its gls_* fixtures. A NaN must meet a NaN and an
// infinity the same infinity. The tolerance allows for R's cumsum(), which
// accumulates in long double where this code uses double.
bool run_gls_case(const std::string& fixtures_dir, const std::string& name) {
  auto input_rows = read_csv_matrix(fixtures_dir + "/" + name + "_input.csv");
  auto params_rows = read_csv_matrix(fixtures_dir + "/" + name + "_params.csv");
  auto output_rows = read_csv_matrix(fixtures_dir + "/" + name + "_output.csv");
  arma::vec y(input_rows.size());
  for (size_t i = 0; i < input_rows.size(); ++i) y(i) = input_rows[i][0];
  const int min_win = static_cast<int>(params_rows[0][0]);
  arma::vec actual = exubercore::radf_gls(y, min_win);

  bool ok = actual.n_elem == output_rows.size();
  double worst = 0.0;
  for (arma::uword i = 0; ok && i < actual.n_elem; ++i) {
    const double a = actual(i), e = output_rows[i][0];
    if (std::isnan(e) || std::isinf(e)) {
      ok = std::isnan(e) ? std::isnan(a) : a == e;
    } else {
      worst = std::max(worst, std::fabs(a - e));
    }
  }
  ok = ok && worst < 1e-9;
  std::printf("[%s] %s: max_abs_diff=%.3e (n=%zu, min_win=%d)\n", ok ? "PASS" : "FAIL",
              name.c_str(), worst, (size_t)y.n_elem, min_win);
  return ok;
}

// radf_wls() against its wls_* fixtures, frozen from exuber's R
// wls_dfstat_grid() with sigma2 from its kernel_spot_vol().
bool run_wls_case(const std::string& fixtures_dir, const std::string& name) {
  auto input_rows = read_csv_matrix(fixtures_dir + "/" + name + "_input.csv");
  auto sigma2_rows = read_csv_matrix(fixtures_dir + "/" + name + "_sigma2.csv");
  auto params_rows = read_csv_matrix(fixtures_dir + "/" + name + "_params.csv");
  auto output_rows = read_csv_matrix(fixtures_dir + "/" + name + "_output.csv");
  arma::vec y(input_rows.size()), sigma2(sigma2_rows.size());
  for (size_t i = 0; i < input_rows.size(); ++i) y(i) = input_rows[i][0];
  for (size_t i = 0; i < sigma2_rows.size(); ++i) sigma2(i) = sigma2_rows[i][0];
  const int min_win = static_cast<int>(params_rows[0][0]);
  arma::vec actual = exubercore::radf_wls(y, sigma2, min_win);

  bool ok = actual.n_elem == output_rows.size();
  double worst = 0.0;
  for (arma::uword i = 0; ok && i < actual.n_elem; ++i) {
    const double a = actual(i), e = output_rows[i][0];
    if (std::isnan(e) || std::isinf(e)) {
      ok = std::isnan(e) ? std::isnan(a) : a == e;
    } else {
      worst = std::max(worst, std::fabs(a - e));
    }
  }
  ok = ok && worst < 1e-9;
  std::printf("[%s] %s: max_abs_diff=%.3e (n=%zu, min_win=%d)\n", ok ? "PASS" : "FAIL",
              name.c_str(), worst, (size_t)y.n_elem, min_win);
  return ok;
}

bool run_quant_case(const std::string& fixtures_dir, const std::string& name) {
  auto input_rows = read_csv_matrix(fixtures_dir + "/" + name + "_input.csv");
  auto params_rows = read_csv_matrix(fixtures_dir + "/" + name + "_params.csv");
  auto output_rows = read_csv_matrix(fixtures_dir + "/" + name + "_output.csv");
  arma::vec y(input_rows.size());
  for (size_t i = 0; i < input_rows.size(); ++i) y(i) = input_rows[i][0];
  const int min_win = static_cast<int>(params_rows[0][0]);
  const double tau = params_rows[0][1];
  const bool qpsy = params_rows[0][2] != 0.0;
  arma::vec actual = exubercore::quantile_stat_path(y, tau, min_win, qpsy, 2);

  bool ok = actual.n_elem == output_rows.size();
  double worst = 0.0;
  for (arma::uword i = 0; ok && i < actual.n_elem; ++i) {
    worst = std::max(worst, std::fabs(actual(i) - output_rows[i][0]));
  }
  ok = ok && worst < 1e-9;
  std::printf("[%s] %s: max_abs_diff=%.3e (n=%zu, min_win=%d, tau=%.2f)\n", ok ? "PASS" : "FAIL",
              name.c_str(), worst, (size_t)y.n_elem, min_win, tau);
  return ok;
}

// The statistics do not depend on the level of the series. The path is a
// random walk on a grid of 1/1024, so adding 1e7 is exact and any difference
// comes from radf() itself.
bool run_level_case(int lag) {
  arma::arma_rng::set_seed(1);
  const int n = 200;
  const arma::vec y = arma::round(arma::cumsum(arma::randn<arma::vec>(n)) * 1024.0) / 1024.0;
  const auto regressors = [&](double level) {
    const int rows = n - 1 - lag;
    arma::mat m(rows, lag == 0 ? 2 : 3 + lag, arma::fill::ones);
    for (int r = 0; r < rows; ++r) {
      const int t = r + lag + 1;
      m(r, 0) = y(t) + level;
      m(r, lag == 0 ? 1 : 2) = y(t - 1) + level;
      for (int k = 1; k <= lag; ++k) m(r, 2 + k) = y(t - k) - y(t - k - 1);
    }
    return m;
  };
  const arma::vec a = exubercore::radf(regressors(0), 30, lag);
  const arma::vec b = exubercore::radf(regressors(1e7), 30, lag);
  const double worst = arma::abs(a - b).max();
  const bool ok = worst < 1e-9;
  std::printf("[%s] level shift lag %d: max_abs_diff=%.3e\n", ok ? "PASS" : "FAIL", lag, worst);
  return ok;
}

} // namespace

// radf_nested() must agree with radf() run separately on every prefix of
// the same path. There is no fixture. The test uses a fixed-seed random
// walk, exuber's psy_minw() for each n, and both lag paths. The tolerance is
// somewhat loose because the nested sweep uses running sufficient statistics
// and not explicit residuals.
arma::mat unroot(const arma::vec& y, int lag) {
  const int n = static_cast<int>(y.n_elem);
  const int rows = n - 1 - lag;
  arma::mat m(rows, lag == 0 ? 2 : lag + 3);
  for (int r = 0; r < rows; ++r) {
    const int t = r + lag + 1;
    if (lag == 0) {
      m(r, 0) = y(t); m(r, 1) = y(t - 1);
    } else {
      m(r, 0) = y(t); m(r, 1) = 1.0; m(r, 2) = y(t - 1);
      for (int k = 1; k <= lag; ++k) m(r, 2 + k) = y(t - k) - y(t - k - 1);
    }
  }
  return m;
}

int psy_minw(int n) { return static_cast<int>(std::floor((0.01 + 1.8 / std::sqrt(n)) * n)); }

bool run_nested_case(int lag, int n_min, int N) {
  arma::vec y(N);
  unsigned long long s = 12345 + lag;  // tiny LCG, deterministic across platforms
  double acc = 0;
  for (int t = 0; t < N; ++t) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    acc += ((s >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
    y(t) = acc;
  }
  const int K = N - n_min + 1;
  arma::ivec minw(K);
  for (int k = 0; k < K; ++k) minw(k) = psy_minw(n_min + k);
  arma::vec nested = exubercore::radf_nested(unroot(y, lag), minw, n_min, lag);
  const int R = N - 1 - lag;

  double worst = 0;
  for (int k = 0; k < K; ++k) {
    const int n = n_min + k, m = minw(k), Rn = n - 1 - lag, total = Rn - m + 1;
    arma::vec ref = exubercore::radf(unroot(y.head(n), lag), m, lag);
    arma::vec badf = nested.subvec(m - 1, Rn - 1);
    double d = 0;
    d = std::max(d, arma::abs(badf - ref.head(total)).max());
    d = std::max(d, std::fabs(badf(total - 1) - ref(total)));          // adf
    d = std::max(d, std::fabs(badf.max() - ref(total + 1)));            // sadf
    d = std::max(d, std::fabs(nested(R + k) - ref(total + 2)));         // gsadf
    worst = std::max(worst, d);
  }
  const double tol = 1e-7;
  std::printf("[%s] nested lag=%d n=%d..%d: max |diff| = %.3g (tol %.0e)\n",
              worst <= tol ? "OK" : "FAIL", lag, n_min, N, worst, tol);
  return worst <= tol;
}

int main(int argc, char** argv) {
  std::string fixtures_dir = argc > 1 ? argv[1] : "tests/fixtures/golden";
  const char* cases[] = {"small_lag0", "small_lag1", "medium_lag0", "medium_lag2"};

  bool all_ok = true;
  for (const char* c : cases) {
    all_ok &= run_case(fixtures_dir, c);
  }

  for (const char* c : {"gls_rw", "gls_sign", "gls_sign_dm", "gls_flat"}) {
    all_ok &= run_gls_case(fixtures_dir, c);
  }

  for (const char* c : {"wls_rw", "wls_break", "wls_flat"}) {
    all_ok &= run_wls_case(fixtures_dir, c);
  }

  for (const char* c : {"quant_qpwy_rw", "quant_qpsy_rw", "quant_qpsy_bubble", "quant_qpwy_t3",
                        "quant_qpsy_t3", "quant_qpwy_ties"}) {
    all_ok &= run_quant_case(fixtures_dir, c);
  }

  all_ok &= run_nested_case(0, 6, 200);
  all_ok &= run_nested_case(1, 8, 200);
  all_ok &= run_nested_case(2, 10, 150);
  all_ok &= run_nested_case(4, 16, 150);

  for (int lag : {0, 1, 2, 5}) all_ok &= run_level_case(lag);

  return all_ok ? 0 : 1;
}
