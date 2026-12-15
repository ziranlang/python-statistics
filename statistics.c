#include "py_common.h"

static double *read_doubles(zx_value iterable, size_t *out_n) {
  zx_value arr = py_to_array(iterable);
  size_t n = (size_t)zxv_length(arr);
  if (n == 0) {
    py_throw("ValueError", "statistics requires at least one data point");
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
      py_throw(
          "ValueError",
          "geometric mean requires a non-empty dataset containing positive numbers");
    }
    s += log(xs[i]);
  }
  free(xs);
  return zxv_number(exp(s / (double)n));
}

static zx_value st_harmonic_mean(zx_value ctx, zx_value args) {
  (void)ctx;
  size_t n = 0;
  double *xs = read_doubles(zxv_get(args, zxv_number(0)), &n);
  double s = 0.0;
  for (size_t i = 0; i < n; i++) {
    if (xs[i] < 0.0) {
      free(xs);
      py_throw("ValueError", "harmonic mean does not support negative values");
    }
    if (xs[i] == 0.0) {
      free(xs);
      return zxv_number(0.0);
    }
    s += 1.0 / xs[i];
  }
  free(xs);
  return zxv_number((double)n / s);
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
    py_throw("ValueError", "no mode for empty data");
  }
  return zxv_get(modes, zxv_number(0));
}

static double calc_var(const double *xs, size_t n, int ddof, double center,
                       int has_center) {
  if (n <= (size_t)ddof) {
    py_throw("ValueError", "variance requires more data points");
  }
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
    py_throw("ValueError", "n must be at least 1");
  }
  qsort(xs, len, sizeof(double), cmp_double);
  size_t m = len + 1;
  zx_value out = zxv_array();
  for (int i = 1; i < q; i++) {
    size_t idx = (size_t)i * m / (size_t)q;
    double j = (double)idx;
    if (j < 1.0) {
      j = 1.0;
    }
    if (j > (double)(len - 1)) {
      zxv_set(out, zxv_number((double)(i - 1)), zxv_number(xs[len - 1]));
    } else {
      size_t lo = (size_t)j - 1;
      size_t delta = (size_t)i * m - (size_t)q * (lo + 1);
      double val = xs[lo] + (xs[lo + 1] - xs[lo]) * ((double)delta / (double)q);
      zxv_set(out, zxv_number((double)(i - 1)), zxv_number(val));
    }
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
    py_throw("ValueError",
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
    py_throw("ValueError",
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
    py_throw("ValueError", "at least one of the inputs is constant");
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
    py_throw("ValueError",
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
    py_throw("ValueError", "x is constant");
  }
  double slope = sxy / sxx;
  double intercept = my - slope * mx;
  zx_value tup =
      zxv_record("slope", zxv_number(slope), "intercept", zxv_number(intercept));
  zxv_set(tup, zxv_number(0), zxv_number(slope));
  zxv_set(tup, zxv_number(1), zxv_number(intercept));
  return tup;
}

static void zx_module_init(void) {
  zxv_export("mean", zxv_bind(st_mean, zxv_undefined()), "(data: any) => number");
  zxv_export("fmean", zxv_bind(st_mean, zxv_undefined()), "(data: any) => number");
  zxv_export("geometric_mean", zxv_bind(st_geometric_mean, zxv_undefined()),
             "(data: any) => number");
  zxv_export("harmonic_mean", zxv_bind(st_harmonic_mean, zxv_undefined()),
             "(data: any) => number");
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
             "(data: any, n?: number) => number[]");
  zxv_export("covariance", zxv_bind(st_covariance, zxv_undefined()),
             "(x: any, y: any) => number");
  zxv_export("correlation", zxv_bind(st_correlation, zxv_undefined()),
             "(x: any, y: any) => number");
  zxv_export("linear_regression", zxv_bind(st_linear_regression, zxv_undefined()),
             "(x: any, y: any) => any");
}
