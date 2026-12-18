#include "../statistics/density.h"
#include "../statistics/moments.h"
#include "../python/py_common.h"
#include <zx.h>

static double *read_doubles(zx_value iterable, size_t *out_n) {
  /* The C buffer below is already an independent copy. Reading a Python
   * list directly avoids allocating and entering a redundant array snapshot. */
  zx_value arr = zxv_is_array(iterable) ? iterable : py_to_array(iterable);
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
  zx_value data = py_to_array(zxv_get(args, zxv_number(0)));
  double *xs = read_doubles(data, &n);
  int floating = 0;
  for (size_t i = 0; i < n; i++) {
    floating |= py_is_float(zxv_get(data, zxv_number((double)i)));
  }
  double mean = ziran_mean(xs, n);
  free(xs);
  return floating || !isfinite(mean) || floor(mean) != mean ? py_float(ctx, mean)
                                                            : zxv_number(mean);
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
  return py_float(ctx, exp(s / (double)n));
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

static zx_value st_var_impl(zx_value ctx, zx_value args, int ddof, int do_sqrt) {
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  size_t n = 0;
  zx_value data = py_to_array(py_require_arg(args, argc, 0, kw, "data"));
  double *xs = read_doubles(data, &n);
  int floating = do_sqrt;
  for (size_t i = 0; i < n; i++) {
    floating |= py_is_float(zxv_get(data, zxv_number((double)i)));
  }
  if (n <= (size_t)ddof) {
    free(xs);
    py_throw("StatisticsError", "variance requires more data points");
  }
  zx_value cval = py_arg(args, argc, 1, kw, ddof ? "xbar" : "mu", zxv_null());
  int has_c = !py_absent(cval);
  double mean = has_c ? zxv_as_number(cval) : ziran_mean(xs, n);
  double v = ziran_centered_product(xs, xs, n, mean, mean) / (n - ddof);
  free(xs);
  double result = do_sqrt ? sqrt(v) : v;
  return floating || !isfinite(result) || floor(result) != result
             ? py_float(ctx, result)
             : zxv_number(result);
}

static zx_value st_pvariance(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_var_impl(ctx, args, 0, 0);
}

static zx_value st_pstdev(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_var_impl(ctx, args, 0, 1);
}

static zx_value st_variance(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_var_impl(ctx, args, 1, 0);
}

static zx_value st_stdev(zx_value ctx, zx_value args) {
  (void)ctx;
  return st_var_impl(ctx, args, 1, 1);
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
  double mx = ziran_mean(xs, nx), my = ziran_mean(ys, ny);
  double sxy = ziran_centered_product(xs, ys, nx, mx, my);
  free(xs);
  free(ys);
  return py_float(ctx, sxy / (double)(nx - 1));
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
  double mx = ziran_mean(xs, nx), my = ziran_mean(ys, ny);
  double sxy = ziran_centered_product(xs, ys, nx, mx, my);
  double sxx = ziran_centered_product(xs, xs, nx, mx, mx);
  double syy = ziran_centered_product(ys, ys, ny, my, my);
  free(xs);
  free(ys);
  if (sxx == 0.0 || syy == 0.0) {
    py_throw("StatisticsError", "at least one of the inputs is constant");
  }
  return py_float(ctx, sxy / sqrt(sxx * syy));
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
  double mx = ziran_mean(xs, nx), my = ziran_mean(ys, ny);
  double sxy = ziran_centered_product(xs, ys, nx, mx, my);
  double sxx = ziran_centered_product(xs, xs, nx, mx, mx);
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
  return py_float(ctx,
                  middle - interval / 2 + interval * (n * .5 - first) / (last - first));
}

static Value st_weighted(Value ctx, Value args) {
  Value harmonic = py_numeric_payload(ctx);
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
  return py_float(ctx, zx_truth(harmonic) ? total / sum : sum / total);
}

static int read_kernel(Value name) {
  if (zx_equal(name, "normal") || zx_equal(name, "gauss")) {
    return ZIRAN_KERNEL_GAUSSIAN;
  }
  if (zx_equal(name, "logistic")) {
    return ZIRAN_KERNEL_LOGISTIC;
  }
  if (zx_equal(name, "sigmoid")) {
    return ZIRAN_KERNEL_SIGMOID;
  }
  if (zx_equal(name, "rectangular") || zx_equal(name, "uniform")) {
    return ZIRAN_KERNEL_RECTANGULAR;
  }
  if (zx_equal(name, "triangular")) {
    return ZIRAN_KERNEL_TRIANGULAR;
  }
  if (zx_equal(name, "parabolic") || zx_equal(name, "epanechnikov")) {
    return ZIRAN_KERNEL_PARABOLIC;
  }
  if (zx_equal(name, "quartic") || zx_equal(name, "biweight")) {
    return ZIRAN_KERNEL_QUARTIC;
  }
  if (zx_equal(name, "triweight")) {
    return ZIRAN_KERNEL_TRIWEIGHT;
  }
  if (zx_equal(name, "cosine")) {
    return ZIRAN_KERNEL_COSINE;
  }
  py_throw("StatisticsError", "unknown kernel name");
  return -1;
}

static double kernel_inverse(int kind, double p) {
  if (!(p > 0 && p < 1)) {
    py_throw("StatisticsError", "p must be in the range 0.0 < p < 1.0");
  }
  return ziran_kernel_quantile(kind, p);
}

static Value kde_eval(Value ctx, Value args) {
  Value data = zx_get(ctx, "data"), rng = zx_get(ctx, "rng");
  int kind = (int)zx_number(zx_get(ctx, "kernel")), cdf = zx_truth(zx_get(ctx, "cdf"));
  double h = zx_number(zx_get(ctx, "bandwidth"));
  if (!py_absent(rng)) {
    double x = zx_number(zx_method(rng, "choice", data));
    return py_float(ctx,
                    x + h * kernel_inverse(kind, zx_number(zx_method(rng, "random"))));
  }
  int n = (int)zx_length(data);
  if (!n) {
    py_throw("StatisticsError", "empty data sequence");
  }
  double x = zx_number(zx_get(args, 0)), sum = 0;
  for (int i = 0; i < n; i++) {
    sum += ziran_kernel_value(kind, (x - zx_number(zx_get(data, i))) / h, cdf);
  }
  return py_float(ctx, sum / (cdf ? n : n * h));
}

static Value st_kde(Value context, Value args) {
  Value sampling = py_numeric_payload(context);
  Value kw;
  size_t argc = py_split_args(args, &kw);
  Value data = py_require_arg(args, argc, 0, kw, "data");
  double h = zx_number(py_require_arg(args, argc, 1, kw, "h"));
  if (!zx_length(data)) {
    py_throw("StatisticsError", "empty data sequence");
  }
  if (!py_is_real(zx_get(data, 0))) {
    py_throw("TypeError", "data sequence must contain ints or floats");
  }
  if (h <= 0) {
    py_throw("StatisticsError", "bandwidth must be positive");
  }
  int kind = read_kernel(py_arg(args, argc, 2, kw, "kernel", zx("normal")));
  Value ctx = zx_props("data", data, "kernel", kind, "bandwidth", h, "$float",
                       py_numeric_factory(context));
  if (zx_truth(sampling)) {
    Value seed = py_arg(args, argc, 3, kw, "seed", zx_null());
    zx_set(ctx, "rng",
           zx_call(zxv_import("ziran/python-random/random.c", "Random"), seed));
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
  return ziran_normal_overlap(m, s, u, v);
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
      draw =
          py_absent(seed)
              ? zxv_import("ziran/python-random/random.c", "random")
              : zx_get(zx_call(zxv_import("ziran/python-random/random.c", "Random"), seed),
                       "random");
    }
    for (int i = samples ? 0 : 1; i < n; i++) {
      double p = samples ? zx_number(zx_call(draw)) : (double)i / n;
      zx_set(out, zx_length(out),
             mu + sigma * kernel_inverse(ZIRAN_KERNEL_GAUSSIAN, p));
    }
    return out;
  }
  if (zx_equal(method, "inv_cdf")) {
    return zx(
        mu + sigma * kernel_inverse(ZIRAN_KERNEL_GAUSSIAN,
                                    zx_number(py_require_arg(args, argc, 0, kw, "p"))));
  }
  if (sigma == 0) {
    py_throw("StatisticsError", "standard deviation must be non-zero");
  }
  double z = (zx_number(py_require_arg(args, argc, 0, kw, "x")) - mu) / sigma;
  if (zx_equal(method, "zscore")) {
    return zx(z);
  }
  int cdf = zx_equal(method, "cdf");
  return zx(ziran_kernel_value(ZIRAN_KERNEL_GAUSSIAN, z, cdf) / (cdf ? 1 : sigma));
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

static Value python_numeric(Value unused, Value args) {
  (void)unused;
  Value factory = zx_get(args, 0), ctx = py_numeric_context(factory, zx_undefined());
  Value result = zx_object();
  zx_set(result, "mean", zxv_bind(st_mean, ctx));
  zx_set(result, "geometric_mean", zxv_bind(st_geometric_mean, ctx));
  zx_set(result, "pvariance", zxv_bind(st_pvariance, ctx));
  zx_set(result, "pstdev", zxv_bind(st_pstdev, ctx));
  zx_set(result, "variance", zxv_bind(st_variance, ctx));
  zx_set(result, "stdev", zxv_bind(st_stdev, ctx));
  zx_set(result, "covariance", zxv_bind(st_covariance, ctx));
  zx_set(result, "correlation", zxv_bind(st_correlation, ctx));
  zx_set(result, "median_grouped", zxv_bind(st_median_grouped, ctx));
  zx_set(result, "fmean",
         zxv_bind(st_weighted, py_numeric_context(factory, zx_bool(0))));
  zx_set(result, "harmonic_mean",
         zxv_bind(st_weighted, py_numeric_context(factory, zx_bool(1))));
  zx_set(result, "kde", zxv_bind(st_kde, py_numeric_context(factory, zx_bool(0))));
  zx_set(result, "kde_random",
         zxv_bind(st_kde, py_numeric_context(factory, zx_bool(1))));
  return result;
}

static void zx_module_init(void) {
  zxv_export("_python_numeric", zxv_bind(python_numeric, zx_undefined()),
             "(wrap: (value: number) => any) => any");
  Value type = zx_object(), error = zxv_bind(statistics_error, type);
  zx_set(type, "cls", error);
  zx_set(error, "kind", "StatisticsError");
  zx_set(error, "__name__", "StatisticsError");
  zx_set(error, "__base__",
         zx_get(zxv_import("ziran/python/exceptions.c", "types"), "ValueError"));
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
