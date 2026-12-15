#include "py_common.h"
#include <zx.h>

static double *read_doubles(zx_value iterable, size_t *out_n) {
  zx_value arr = py_to_array(iterable);
  size_t n = (size_t)zxv_length(arr);
  if (n == 0) {
    py_throw("StatisticsError", "statistics requires at least one data point");
  }
  double *buf = (double *)malloc(n * sizeof(double));
  for (size_t i = 0; i < n; i++) {
    buf[i] = zxv_as_number(zxv_get(arr, zxv_number((double)i)));
  }
  *out_n = n;
  return buf;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static zx_value st_mean(zx_value ctx, zx_value args) {
  (void)ctx;
  size_t n = 0;
  double *xs = read_doubles(zxv_get(args, zxv_number(0)), &n);
  double s = 0.0;
  for (size_t i = 0; i < n; i++) {
    s += xs[i];
  }
  free(xs);
  return zxv_number(s / (double)n);
}

static zx_value st_geometric_mean(zx_value ctx, zx_value args) {
  (void)ctx;
  size_t n = 0;
  double *xs = read_doubles(zxv_get(args, zxv_number(0)), &n);
  double s = 0.0;
  for (size_t i = 0; i < n; i++) {
    if (xs[i] <= 0.0) {
      free(xs);
      py_throw("StatisticsError", "geometric mean requires a non-empty dataset "
                                  "containing positive numbers");
    }
    s += log(xs[i]);
  }
  free(xs);
  return zxv_number(exp(s / (double)n));
}

static zx_value st_median_kind(zx_value args, int kind) {
  size_t n = 0;
  double *xs = read_doubles(zxv_get(args, zxv_number(0)), &n);
  qsort(xs, n, sizeof(double), cmp_double);
  double res;
  if (n % 2 == 1) {
    res = xs[n / 2];
  } else if (kind < 0) {
    res = xs[n / 2 - 1];
  } else if (kind > 0) {
    res = xs[n / 2];
  } else {
    res = 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
  }
  free(xs);
  return zxv_number(res);
}

static zx_value st_median(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_median_kind(args, 0);
}

static zx_value st_median_low(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_median_kind(args, -1);
}

static zx_value st_median_high(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_median_kind(args, 1);
}

static zx_value st_multimode(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value arr = py_to_array(zxv_get(args, zxv_number(0)));
  size_t n = (size_t)zxv_length(arr);
  if (n == 0) {
    return zxv_array();
  }
  zx_value uniq = zxv_array();
  size_t *counts = (size_t *)calloc(n, sizeof(size_t));
  size_t ulen = 0, best = 0;
  for (size_t i = 0; i < n; i++) {
    zx_value v = zxv_get(arr, zxv_number((double)i));
    size_t idx = ulen;
    for (size_t j = 0; j < ulen; j++) {
      if (zxv_equal(zxv_get(uniq, zxv_number((double)j)), v)) {
        idx = j;
        break;
      }
    }
    if (idx == ulen) {
      zxv_set(uniq, zxv_number((double)ulen), v);
      ulen++;
    }
    counts[idx]++;
    if (counts[idx] > best) {
      best = counts[idx];
    }
  }
  zx_value out = zxv_array();
  size_t oidx = 0;
  for (size_t i = 0; i < ulen; i++) {
    if (counts[i] == best) {
      zxv_set(out, zxv_number((double)oidx++), zxv_get(uniq, zxv_number((double)i)));
    }
  }
  free(counts);
  return out;
}

static zx_value st_mode(zx_value ctx, zx_value args) {
  zx_value modes = st_multimode(ctx, args);
  if (zxv_length(modes) == 0) {
    py_throw("StatisticsError", "no mode for empty data");
  }
  return zxv_get(modes, zxv_number(0));
}

static double calc_var(const double *xs, size_t n, int ddof, double center,
                       int has_center) {
  double mu = center;
  if (!has_center) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) {
      s += xs[i];
    }
    mu = s / (double)n;
  }
  double ss = 0.0;
  for (size_t i = 0; i < n; i++) {
    double d = xs[i] - mu;
    ss += d * d;
  }
  return ss / (double)(n - (size_t)ddof);
}

static zx_value st_var_impl(zx_value args, int ddof, int do_sqrt) {
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  size_t n = 0;
  double *xs = read_doubles(py_require_arg(args, argc, 0, kw, "data"), &n);
  if (n <= (size_t)ddof) {
    free(xs);
    py_throw("StatisticsError", "variance requires more data points");
  }
  zx_value cval = py_arg(args, argc, 1, kw, ddof ? "xbar" : "mu", zxv_null());
  int has_c = !py_absent(cval);
  double v = calc_var(xs, n, ddof, has_c ? zxv_as_number(cval) : 0.0, has_c);
  free(xs);
  return zxv_number(do_sqrt ? sqrt(v) : v);
}

static zx_value st_pvariance(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_var_impl(args, 0, 0);
}

static zx_value st_pstdev(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_var_impl(args, 0, 1);
}

static zx_value st_variance(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_var_impl(args, 1, 0);
}

static zx_value st_stdev(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_var_impl(args, 1, 1);
}

static zx_value st_quantiles(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  size_t len = 0;
  double *xs = read_doubles(py_require_arg(args, argc, 0, kw, "data"), &len);
  int q = (int)zxv_as_number(py_arg(args, argc, 1, kw, "n", zxv_number(4)));
  if (q < 1) {
    free(xs);
    py_throw("StatisticsError", "n must be at least 1");
  }
  qsort(xs, len, sizeof(double), cmp_double);
  Value method = py_arg(args, argc, 2, kw, "method", zx("exclusive"));
  int inclusive = zx_equal(method, "inclusive");
  if (len > 1 && !inclusive && !zx_equal(method, "exclusive")) {
    free(xs);
    py_throw("ValueError", "unknown quantile method");
  }
  Value out = zx_array();
  for (int i = 1; i < q; i++) {
    double result = xs[0];
    if (len > 1) {
      // Exclusive cuts extrapolate beyond the sample. Clamp the interval,
      // keeping the signed interpolation fraction even outside [0, 1].
      double position =
          inclusive ? (double)i * (len - 1) / q : (double)i * (len + 1) / q - 1;
      size_t left = position <= 0                   ? 0
                    : position >= (double)(len - 1) ? len - 2
                                                    : (size_t)position;
      result = xs[left] + (xs[left + 1] - xs[left]) * (position - left);
    }
    zx_set(out, i - 1, result);
  }
  free(xs);
  return out;
}

static zx_value st_covariance(zx_value ctx, zx_value args) {
  (void)ctx;
  size_t nx = 0, ny = 0;
  double *xs = read_doubles(zxv_get(args, zxv_number(0)), &nx);
  double *ys = read_doubles(zxv_get(args, zxv_number(1)), &ny);
  if (nx != ny || nx < 2) {
    free(xs);
    free(ys);
    py_throw("StatisticsError",
             "covariance requires two equal-length inputs with >= 2 elements");
  }
  double mx = 0.0, my = 0.0;
  for (size_t i = 0; i < nx; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= (double)nx;
  my /= (double)nx;
  double sxy = 0.0;
  for (size_t i = 0; i < nx; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my);
  }
  free(xs);
  free(ys);
  return zxv_number(sxy / (double)(nx - 1));
}

static zx_value st_correlation(zx_value ctx, zx_value args) {
  (void)ctx;
  size_t nx = 0, ny = 0;
  double *xs = read_doubles(zxv_get(args, zxv_number(0)), &nx);
  double *ys = read_doubles(zxv_get(args, zxv_number(1)), &ny);
  if (nx != ny || nx < 2) {
    free(xs);
    free(ys);
    py_throw("StatisticsError",
             "correlation requires two equal-length inputs with >= 2 elements");
  }
  double mx = 0.0, my = 0.0;
  for (size_t i = 0; i < nx; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= (double)nx;
  my /= (double)nx;
  double sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (size_t i = 0; i < nx; i++) {
    double dx = xs[i] - mx, dy = ys[i] - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }
  free(xs);
  free(ys);
  if (sxx == 0.0 || syy == 0.0) {
    py_throw("StatisticsError", "at least one of the inputs is constant");
  }
  return zxv_number(sxy / sqrt(sxx * syy));
}

static zx_value st_linear_regression(zx_value ctx, zx_value args) {
  (void)ctx;
  size_t nx = 0, ny = 0;
  double *xs = read_doubles(zxv_get(args, zxv_number(0)), &nx);
  double *ys = read_doubles(zxv_get(args, zxv_number(1)), &ny);
  if (nx != ny || nx < 2) {
    free(xs);
    free(ys);
    py_throw("StatisticsError",
             "linear_regression requires equal-length inputs with >= 2 elements");
  }
  double mx = 0.0, my = 0.0;
  for (size_t i = 0; i < nx; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= (double)nx;
  my /= (double)nx;
  double sxx = 0.0, sxy = 0.0;
  for (size_t i = 0; i < nx; i++) {
    double dx = xs[i] - mx;
    sxx += dx * dx;
    sxy += dx * (ys[i] - my);
  }
  free(xs);
  free(ys);
  if (sxx == 0.0) {
    py_throw("StatisticsError", "x is constant");
  }
  double slope = sxy / sxx;
  double intercept = my - slope * mx;
  zx_value tup =
      zxv_record("slope", zxv_number(slope), "intercept", zxv_number(intercept));
  zxv_set(tup, zxv_number(0), zxv_number(slope));
  zxv_set(tup, zxv_number(1), zxv_number(intercept));
  return tup;
}

static Value statistics_error(Value type, Value args) {
  Value values = py_tuple_from_array(py_to_array(args));
  return zx_props("kind", "StatisticsError", "args", values, "message",
                  zx_length(values) ? zx_get(values, 0) : zx(""), "$type",
                  zx_get(type, "cls"));
}

static Value st_median_grouped(Value ctx, Value args) {
  (void)ctx;
  Value kw;
  size_t argc = py_split_args(args, &kw), n = 0;
  double interval = zx_number(py_arg(args, argc, 1, kw, "interval", zx(1)));
  double *xs = read_doubles(py_require_arg(args, argc, 0, kw, "data"), &n);
  qsort(xs, n, sizeof(double), cmp_double);
  size_t first = n / 2, last = first + 1;
  double middle = xs[first];
  while (first > 0 && xs[first - 1] == middle) {
    first--;
  }
  while (last < n && xs[last] == middle) {
    last++;
  }
  free(xs);
  return zx(middle - interval / 2 + interval * (n * .5 - first) / (last - first));
}

static Value st_weighted(Value harmonic, Value args) {
  Value kw;
  size_t argc = py_split_args(args, &kw);
  Value data = py_to_array(py_require_arg(args, argc, 0, kw, "data"));
  Value weights = py_arg(args, argc, 1, kw, "weights", zx_null());
  int n = (int)zx_length(data);
  if (!n) {
    py_throw("StatisticsError", "mean requires at least one data point");
  }
  if (!py_absent(weights)) {
    weights = py_to_array(weights);
    if (zx_length(weights) != n) {
      py_throw("StatisticsError", "data and weights must be the same length");
    }
  }
  double total = 0, sum = 0, correction = 0;
  for (int i = 0; i < n; i++) {
    double w = py_absent(weights) ? 1 : zx_number(zx_get(weights, i));
    double x = zx_number(zx_get(data, i));
    if (zx_truth(harmonic)) {
      if (x < 0 || w < 0) {
        py_throw("StatisticsError", "harmonic mean does not support negative values");
      }
      if (w == 0) {
        continue;
      }
      if (x == 0) {
        return zx(0);
      }
      x = 1 / x;
    }
    total += w;
    // Neumaier compensated sum keeps small contributions lost to cancellation.
    double term = w * x, next = sum + term;
    correction += fabs(sum) >= fabs(term) ? (sum - next) + term : (term - next) + sum;
    sum = next;
  }
  if (total == 0) {
    py_throw("StatisticsError", "sum of weights must be non-zero");
  }
  sum += correction;
  return zx(zx_truth(harmonic) ? total / sum : sum / total);
}

enum Kernel {
  GAUSSIAN,
  LOGISTIC,
  SIGMOID,
  RECTANGULAR,
  TRIANGULAR,
  PARABOLIC,
  QUARTIC,
  TRIWEIGHT,
  COSINE
};

static int read_kernel(Value name) {
  if (zx_equal(name, "normal") || zx_equal(name, "gauss")) {
    return GAUSSIAN;
  }
  if (zx_equal(name, "logistic")) {
    return LOGISTIC;
  }
  if (zx_equal(name, "sigmoid")) {
    return SIGMOID;
  }
  if (zx_equal(name, "rectangular") || zx_equal(name, "uniform")) {
    return RECTANGULAR;
  }
  if (zx_equal(name, "triangular")) {
    return TRIANGULAR;
  }
  if (zx_equal(name, "parabolic") || zx_equal(name, "epanechnikov")) {
    return PARABOLIC;
  }
  if (zx_equal(name, "quartic") || zx_equal(name, "biweight")) {
    return QUARTIC;
  }
  if (zx_equal(name, "triweight")) {
    return TRIWEIGHT;
  }
  if (zx_equal(name, "cosine")) {
    return COSINE;
  }
  py_throw("StatisticsError", "unknown kernel name");
  return -1;
}

// Each density and its antiderivative share the same support. Values outside
// a bounded kernel contribute exactly zero or one to the cumulative estimate.
static double kernel_value(int kind, double x, int cdf) {
  double t = x * x;
  if (kind == GAUSSIAN) {
    return cdf ? .5 * erfc(-x / sqrt(2)) : exp(-.5 * t) / sqrt(2 * M_PI);
  }
  if (kind == LOGISTIC) {
    double e = exp(-fabs(x));
    return cdf ? (x < 0 ? e : 1) / (1 + e) : e / ((1 + e) * (1 + e));
  }
  if (kind == SIGMOID) {
    return cdf ? 2 * atan(exp(x)) / M_PI : 1 / (M_PI * cosh(x));
  }
  if (fabs(x) > 1) {
    return cdf && x > 0;
  }
  switch (kind) {
  case RECTANGULAR:
    return cdf ? .5 * (1 + x) : .5;
  case TRIANGULAR:
    return cdf ? .5 + x * (1 - .5 * fabs(x)) : 1 - fabs(x);
  case PARABOLIC:
    return cdf ? .5 + x * (.75 - .25 * t) : .75 * (1 - t);
  case QUARTIC:
    return cdf ? .5 + x * (15. / 16 + t * (-5. / 8 + t * 3. / 16))
               : 15. / 16 * (1 - t) * (1 - t);
  case TRIWEIGHT:
    return cdf ? .5 + 35. / 32 * x * (1 + t * (-1 + t * (.6 - t / 7)))
               : 35. / 32 * (1 - t) * (1 - t) * (1 - t);
  default:
    return cdf ? .5 * (1 + sin(M_PI_2 * x)) : M_PI_4 * cos(M_PI_2 * x);
  }
}

static double kernel_inverse(int kind, double p) {
  if (!(p > 0 && p < 1)) {
    py_throw("StatisticsError", "p must be in the range 0.0 < p < 1.0");
  }
  if (kind == LOGISTIC) {
    return log(p / (1 - p));
  }
  if (kind == SIGMOID) {
    return log(tan(M_PI_2 * p));
  }
  if (p == .5) {
    return 0;
  }
  // Invert the lower tail to avoid cancellation as p approaches one. Forty
  // standard deviations covers even the smallest positive binary64 probability.
  double target = p > .5 ? 1 - p : p, lo = kind == GAUSSIAN ? -40 : -1, hi = 0;
  for (int i = 0; i < 80; i++) {
    double mid = (lo + hi) * .5;
    if (mid == lo || mid == hi) {
      break;
    }
    if (kernel_value(kind, mid, 1) < target) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return (p > .5 ? -.5 : .5) * (lo + hi);
}

static Value kde_eval(Value ctx, Value args) {
  Value data = zx_get(ctx, "data"), rng = zx_get(ctx, "rng");
  int kind = (int)zx_number(zx_get(ctx, "kernel")), cdf = zx_truth(zx_get(ctx, "cdf"));
  double h = zx_number(zx_get(ctx, "bandwidth"));
  if (!py_absent(rng)) {
    double x = zx_number(zx_method(rng, "choice", data));
    return zx(x + h * kernel_inverse(kind, zx_number(zx_method(rng, "random"))));
  }
  int n = (int)zx_length(data);
  if (!n) {
    py_throw("StatisticsError", "empty data sequence");
  }
  double x = zx_number(zx_get(args, 0)), sum = 0;
  for (int i = 0; i < n; i++) {
    sum += kernel_value(kind, (x - zx_number(zx_get(data, i))) / h, cdf);
  }
  return zx(sum / (cdf ? n : n * h));
}

static Value st_kde(Value sampling, Value args) {
  Value kw;
  size_t argc = py_split_args(args, &kw);
  Value data = py_require_arg(args, argc, 0, kw, "data");
  double h = zx_number(py_require_arg(args, argc, 1, kw, "h"));
  if (!zx_length(data)) {
    py_throw("StatisticsError", "empty data sequence");
  }
  if (!zxv_is_number(zx_get(data, 0))) {
    py_throw("TypeError", "data sequence must contain ints or floats");
  }
  if (h <= 0) {
    py_throw("StatisticsError", "bandwidth must be positive");
  }
  int kind = read_kernel(py_arg(args, argc, 2, kw, "kernel", zx("normal")));
  Value ctx = zx_props("data", data, "kernel", kind, "bandwidth", h);
  if (zx_truth(sampling)) {
    Value seed = py_arg(args, argc, 3, kw, "seed", zx_null());
    zx_set(ctx, "rng", zx_call(zxv_import("./random.c", "Random"), seed));
  } else {
    zx_set(ctx, "cdf", py_arg(args, argc, 3, kw, "cumulative", zx_bool(0)));
  }
  return zxv_bind(kde_eval, ctx);
}

static double normal_overlap(double m, double s, Value other) {
  if (py_absent(zx_get(other, "stdev"))) {
    py_throw("TypeError", "expected another NormalDist instance");
  }
  double u = zx_number(zx_get(other, "mean")), v = zx_number(zx_get(other, "stdev"));
  if (v == 0 || s == 0) {
    py_throw("StatisticsError", "overlap requires nonzero standard deviations");
  }
  if (s == v) {
    return erfc(fabs(m - u) / (2 * sqrt(2) * s));
  }
  double dv = v * v - s * s, a = m * v * v - u * s * s,
         b = s * v * sqrt((m - u) * (m - u) + dv * log((v * v) / (s * s)));
  double overlap = 1;
  for (int sign = -1; sign <= 1; sign += 2) {
    double x = (a + sign * b) / dv;
    overlap -= fabs(kernel_value(GAUSSIAN, (x - m) / s, 1) -
                    kernel_value(GAUSSIAN, (x - u) / v, 1));
  }
  return overlap;
}

static Value normal_method(Value ctx, Value args) {
  Value self = zx_get(ctx, 0), method = zx_get(ctx, 1), kw;
  size_t argc = py_split_args(args, &kw);
  double mu = zx_number(zx_get(self, "mean")), sigma = zx_number(zx_get(self, "stdev"));
  if (zx_equal(method, "overlap")) {
    return zx(normal_overlap(mu, sigma, py_require_arg(args, argc, 0, kw, "other")));
  }
  if (zx_equal(method, "samples") || zx_equal(method, "quantiles")) {
    int samples = zx_equal(method, "samples");
    int n = (int)zx_number(samples ? py_require_arg(args, argc, 0, kw, "n")
                                   : py_arg(args, argc, 0, kw, "n", zx(4)));
    Value draw = zx_null(), out = zx_array();
    if (samples) {
      Value seed = py_arg(args, argc, 1, kw, "seed", zx_null());
      draw = py_absent(seed)
                 ? zxv_import("./random.c", "random")
                 : zx_get(zx_call(zxv_import("./random.c", "Random"), seed), "random");
    }
    for (int i = samples ? 0 : 1; i < n; i++) {
      double p = samples ? zx_number(zx_call(draw)) : (double)i / n;
      zx_set(out, zx_length(out), mu + sigma * kernel_inverse(GAUSSIAN, p));
    }
    return out;
  }
  if (zx_equal(method, "inv_cdf")) {
    return zx(mu + sigma * kernel_inverse(GAUSSIAN, zx_number(py_require_arg(
                                                        args, argc, 0, kw, "p"))));
  }
  if (sigma == 0) {
    py_throw("StatisticsError", "standard deviation must be non-zero");
  }
  double z = (zx_number(py_require_arg(args, argc, 0, kw, "x")) - mu) / sigma;
  if (zx_equal(method, "zscore")) {
    return zx(z);
  }
  int cdf = zx_equal(method, "cdf");
  return zx(kernel_value(GAUSSIAN, z, cdf) / (cdf ? 1 : sigma));
}

static Value normal_ctor(Value from_samples, Value args) {
  Value kw;
  size_t argc = py_split_args(args, &kw);
  double mu, sigma;
  if (zx_truth(from_samples)) {
    Value data = zx_list(py_to_array(py_require_arg(args, argc, 0, kw, "data")));
    mu = zx_number(st_mean(zx_null(), data));
    sigma = zx_number(st_stdev(zx_null(), data));
  } else {
    mu = zx_number(py_arg(args, argc, 0, kw, "mu", zx(0)));
    sigma = zx_number(py_arg(args, argc, 1, kw, "sigma", zx(1)));
  }
  if (sigma < 0) {
    py_throw("StatisticsError", "sigma must be non-negative");
  }
  Value self = zx_props("mean", mu, "median", mu, "mode", mu, "stdev", sigma,
                        "variance", sigma * sigma);
  zx_set(self, "from_samples", zxv_bind(normal_ctor, zx_bool(1)));
  const char *methods[] = {"pdf",     "cdf",       "zscore", "inv_cdf",
                           "samples", "quantiles", "overlap"};
  for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); i++) {
    zx_set(self, methods[i], zxv_bind(normal_method, zx_list(self, methods[i])));
  }
  return self;
}

static void zx_module_init(void) {
  Value type = zx_object(), error = zxv_bind(statistics_error, type);
  zx_set(type, "cls", error);
  zx_set(error, "kind", "StatisticsError");
  zx_set(error, "__name__", "StatisticsError");
  zx_set(error, "__base__",
         zx_get(zxv_import("./exceptions.c", "types"), "ValueError"));
  zxv_export("StatisticsError", error, "(message?: string) => any");
  Value dist = zxv_bind(normal_ctor, zx_bool(0));
  zx_set(dist, "from_samples", zxv_bind(normal_ctor, zx_bool(1)));
  zxv_export("NormalDist", dist,
             "{ (mu?: number, sigma?: number): any; from_samples(data: any): any }");
  zxv_export("median_grouped", zxv_bind(st_median_grouped, zx_null()),
             "(data: any, interval?: number) => number");
  zxv_export("kde", zxv_bind(st_kde, zx_bool(0)),
             "(data: any, h: number, kernel?: string, cumulative?: boolean) => "
             "(x: number) => number");
  zxv_export("kde_random", zxv_bind(st_kde, zx_bool(1)),
             "(data: any, h: number, kernel?: string, seed?: any) => () => number");
  zxv_export("mean", zxv_bind(st_mean, zxv_undefined()), "(data: any) => number");
  zxv_export("fmean", zxv_bind(st_weighted, zx_bool(0)),
             "(data: any, weights?: any) => number");
  zxv_export("geometric_mean", zxv_bind(st_geometric_mean, zxv_undefined()),
             "(data: any) => number");
  zxv_export("harmonic_mean", zxv_bind(st_weighted, zx_bool(1)),
             "(data: any, weights?: any) => number");
  zxv_export("median", zxv_bind(st_median, zxv_undefined()), "(data: any) => number");
  zxv_export("median_low", zxv_bind(st_median_low, zxv_undefined()),
             "(data: any) => number");
  zxv_export("median_high", zxv_bind(st_median_high, zxv_undefined()),
             "(data: any) => number");
  zxv_export("mode", zxv_bind(st_mode, zxv_undefined()), "(data: any) => any");
  zxv_export("multimode", zxv_bind(st_multimode, zxv_undefined()),
             "(data: any) => any[]");
  zxv_export("pvariance", zxv_bind(st_pvariance, zxv_undefined()),
             "(data: any, mu?: number) => number");
  zxv_export("pstdev", zxv_bind(st_pstdev, zxv_undefined()),
             "(data: any, mu?: number) => number");
  zxv_export("variance", zxv_bind(st_variance, zxv_undefined()),
             "(data: any, xbar?: number) => number");
  zxv_export("stdev", zxv_bind(st_stdev, zxv_undefined()),
             "(data: any, xbar?: number) => number");
  zxv_export("quantiles", zxv_bind(st_quantiles, zxv_undefined()),
             "(data: any, n?: number, method?: string) => number[]");
  zxv_export("covariance", zxv_bind(st_covariance, zxv_undefined()),
             "(x: any, y: any) => number");
  zxv_export("correlation", zxv_bind(st_correlation, zxv_undefined()),
             "(x: any, y: any) => number");
  zxv_export("linear_regression", zxv_bind(st_linear_regression, zxv_undefined()),
             "(x: any, y: any) => any");
}
