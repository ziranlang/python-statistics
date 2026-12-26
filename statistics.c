#include "../statistics/density.h"
#include "../statistics/exact.h"
#include "../python/py_equal.h"
#include <zx.h>

static Value error_type(void);

static Value add_note(Value self, Value args) {
  Value note = zx_get(args, 0);
  if (zx_length(args) != 1 || !zxv_is_string(note)) {
    py_throw("TypeError", "add_note() requires one string argument");
  }
  Value notes = zx_get(self, "__notes__");
  if (py_absent(notes)) {
    notes = zx_array();
    zx_set(self, "__notes__", notes);
  }
  zxv_append(notes, note);
  return zx_null();
}

static Value with_traceback(Value self, Value args) {
  Value tb = zx_get(args, 0);
  if (zx_length(args) != 1 ||
      (!py_absent(tb) && !zx_equal(zx_get(tb, "kind"), zx("traceback")))) {
    py_throw("TypeError", "__traceback__ must be a traceback or None");
  }
  zx_set(self, "__traceback__", tb);
  return self;
}

static Value make_error(Value unused, Value args) {
  (void)unused;
  Value values = py_tuple_from_array(py_to_array(args));
  Value self =
      zx_props("$type", error_type(), "kind", "StatisticsError", "args", values,
               "message", zx_length(values) ? zx_get(values, 0) : zx(""));
  zx_set(self, "__traceback__", zx_null());
  zx_set(self, "add_note", zxv_bind(add_note, self));
  zx_set(self, "with_traceback", zxv_bind(with_traceback, self));
  return self;
}

static Value error_type(void) {
  static Value type;
  if (!zx_equal(zxv_typeof(type), "function")) {
    type = zxv_bind(make_error, zx_undefined());
    zx_set(type, "kind", "StatisticsError");
    zx_set(type, "__name__", "StatisticsError");
    zx_set(type, "__module__", "statistics");
    zx_set(type, "__base__",
           zx_get(zxv_import("ziran/python/exceptions.c", "types"), "ValueError"));
  }
  return type;
}

static void fail(const char *message) {
  zxv_throw(make_error(zx_undefined(), zx_list(message)));
}

static double *read_doubles(zx_value iterable, size_t *out_n, const char *empty) {
  /* The C buffer below is already an independent copy. Reading a Python
   * list directly avoids allocating and entering a redundant array snapshot. */
  zx_value arr = zxv_is_array(iterable) ? iterable : py_to_array(iterable);
  size_t n = (size_t)zxv_length(arr);
  if (n == 0) {
    fail(empty);
  }
  double *buf = (double *)malloc(n * sizeof(double));
  for (size_t i = 0; i < n; i++) {
    zx_value item = zxv_get(arr, zxv_number((double)i));
    if (!zxv_is_number(item) && !py_is_real(item)) {
      free(buf);
      py_throw_val("TypeError", zx_join("can't convert type '", py_type_name(item),
                                        "' to numerator/denominator"));
    }
    buf[i] = zxv_as_number(item);
  }
  *out_n = n;
  return buf;
}

/* A float as Python writes it. */
static Value number_text(Value number) {
  return zx_call(zxv_import("ziran/python/floats.c", "repr"), zx_number(number));
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* Fractions and decimals bring their own arithmetic. */
static int has_own_numbers(Value data) {
  Value first = zx_get(data, 0);
  return zx_length(data) && !py_is_real(first) &&
         zx_equal(zxv_typeof(first), "object") &&
         !py_absent(zx_get(first, "__add__")) &&
         !py_absent(zx_get(first, "__truediv__"));
}

static Value own_mean(Value data) {
  Value sum = zx_get(data, 0);
  for (int i = 1; i < zx_length(data); i++) {
    sum = zx_method(sum, "__add__", zx_get(data, i));
  }
  return zx_method(sum, "__truediv__", zx_length(data));
}

static zx_value st_mean(zx_value ctx, zx_value args) {
  size_t n = 0;
  Value kw;
  size_t argc = py_split_args(args, &kw);
  zx_value data = py_to_array(py_require_arg(args, argc, 0, kw, "data"));
  if (has_own_numbers(data)) {
    return own_mean(data);
  }
  double *xs = read_doubles(data, &n, "mean requires at least one data point");
  int floating = 0;
  for (size_t i = 0; i < n; i++) {
    floating |= py_is_float(zxv_get(data, zxv_number((double)i)));
  }
  double mean = ziran_exact_mean(xs, n).high;
  free(xs);
  return floating || !isfinite(mean) || floor(mean) != mean ? py_float(ctx, mean)
                                                            : zxv_number(mean);
}

static zx_value st_geometric_mean(zx_value ctx, zx_value args) {
  size_t n = 0;
  double *xs =
      read_doubles(zxv_get(args, zxv_number(0)), &n, "Must have a non-empty dataset");
  int zero = 0, negative = 0;
  for (size_t i = 0; i < n; i++) {
    zero |= xs[i] == 0;
    negative |= xs[i] < 0;
    xs[i] = xs[i] > 0 ? log(xs[i]) : xs[i];
  }
  double total = ziran_exact_sum(xs, n).high;
  free(xs);
  if (negative) {
    fail("No negative inputs allowed");
  }
  return py_float(ctx, zero ? 0 : exp(total / (double)n));
}

typedef struct {
  double value;
  size_t at;
} Sample;

static int compare_samples(const void *a, const void *b) {
  const Sample *x = a, *y = b;
  return x->value != y->value ? (x->value > y->value) - (x->value < y->value)
                              : (x->at > y->at) - (x->at < y->at);
}

static Value own_median(Value data, int kind) {
  Value order = zx_array();
  for (int i = 0; i < zx_length(data); i++) {
    int at = i;
    while (at > 0 &&
           py_truth(zx_method(zx_get(data, i), "__lt__", zx_get(order, at - 1)))) {
      zx_set(order, at, zx_get(order, at - 1));
      at--;
    }
    zx_set(order, at, zx_get(data, i));
  }
  int n = (int)zx_length(order);
  Value low = zx_get(order, (n - 1) / 2), high = zx_get(order, n / 2);
  return n % 2 || kind < 0 ? low
         : kind > 0        ? high
                    : zx_method(zx_method(low, "__add__", high), "__truediv__", 2);
}

/* The middle of the data keeps its own type. Between two values it is a float. */
/* The generic median: data sorted with the program's own `<`, the middle value,
   and the two middles combined with `+` and `/` as CPython's does. The sort and
   the operators come from the adapter ($numericModule), which links them only
   when a program reaches median with data that is not a plain number list. */
static Value py_sort, py_binary;

static Value generic_median(Value data, int kind) {
  Value work = py_to_array(data);
  zxv_call(py_sort, zx_list(work, zxv_null(), zxv_boolean(0)));
  size_t n = (size_t)zxv_length(work);
  if (n % 2 || kind) {
    return zxv_get(work, zxv_number((double)(kind > 0 ? n / 2 : (n - 1) / 2)));
  }
  Value a = zxv_get(work, zxv_number((double)((n - 1) / 2))),
        b = zxv_get(work, zxv_number((double)(n / 2)));
  return zxv_call(py_binary,
                  zx_list(zx("/"), zxv_call(py_binary, zx_list(zx("+"), a, b)), zx(2)));
}

static Value st_median_kind(Value ctx, Value args, int kind) {
  Value kw, data;
  size_t argc = py_split_args(args, &kw), n = 0;
  data = py_to_array(py_require_arg(args, argc, 0, kw, "data"));
  if (!zx_length(data)) {
    fail("no median for empty data");
  }
  if (has_own_numbers(data)) {
    return own_median(data, kind);
  }
  int plain = 1;
  for (size_t i = 0; i < (size_t)zx_length(data) && plain; i++) {
    plain = py_is_real(zxv_get(data, zxv_number((double)i)));
  }
  if (!plain) {
    return generic_median(data, kind);
  }
  double *xs = read_doubles(data, &n, "");
  Sample *samples = malloc(n * sizeof *samples);
  for (size_t i = 0; i < n; i++) {
    samples[i] = (Sample){xs[i], i};
  }
  free(xs);
  qsort(samples, n, sizeof *samples, compare_samples);
  Sample low = samples[(n - 1) / 2], high = samples[n / 2];
  free(samples);
  if (n % 2 || kind) {
    return zx_get(data, kind > 0 ? high.at : low.at);
  }
  return py_float(ctx, (low.value + high.value) / 2);
}

static zx_value st_median(zx_value ctx, zx_value args) {
  return st_median_kind(ctx, args, 0);
}

static zx_value st_median_low(zx_value ctx, zx_value args) {
  return st_median_kind(ctx, args, -1);
}

static zx_value st_median_high(zx_value ctx, zx_value args) {
  return st_median_kind(ctx, args, 1);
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
    int found = py_index(uniq, v, 0, (int)ulen);
    size_t idx = found < 0 ? ulen : (size_t)found;
    if (found < 0) {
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
    fail("no mode for empty data");
  }
  return zxv_get(modes, zxv_number(0));
}

static zx_value st_var_impl(zx_value ctx, zx_value args, int ddof, int do_sqrt) {
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  size_t n = 0;
  zx_value data = py_to_array(py_require_arg(args, argc, 0, kw, "data"));
  zx_value cval = py_arg(args, argc, 1, kw, ddof ? "xbar" : "mu", zxv_null());
  if ((size_t)zx_length(data) <= (size_t)ddof) {
    fail(ddof      ? do_sqrt ? "stdev requires at least two data points"
                             : "variance requires at least two data points"
         : do_sqrt ? "pstdev requires at least one data point"
                   : "pvariance requires at least one data point");
  }
  if (has_own_numbers(data) && !do_sqrt) {
    Value mean = py_absent(cval) ? own_mean(data) : cval, sum = zx_null();
    for (int i = 0; i < zx_length(data); i++) {
      Value away = zx_method(zx_get(data, i), "__sub__", mean),
            square = zx_method(away, "__mul__", away);
      sum = i ? zx_method(sum, "__add__", square) : square;
    }
    return zx_method(sum, "__truediv__", zx_length(data) - ddof);
  }
  double *xs = read_doubles(data, &n, "");
  int floating = do_sqrt || (!py_absent(cval) && py_is_float(cval));
  for (size_t i = 0; i < n; i++) {
    floating |= py_is_float(zxv_get(data, zxv_number((double)i)));
  }
  ZiranPair mean =
      py_absent(cval) ? ziran_exact_mean(xs, n) : (ZiranPair){zxv_as_number(cval), 0};
  ZiranPair spread =
      ziran_pair_divide(ziran_exact_product(xs, xs, n, mean, mean), (double)(n - ddof));
  free(xs);
  double result = do_sqrt ? ziran_pair_sqrt(spread) : spread.high;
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
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  size_t len = 0;
  Value data = py_to_array(py_require_arg(args, argc, 0, kw, "data"));
  double *xs = read_doubles(data, &len, "must have at least one data point");
  int q = (int)zxv_as_number(py_arg(args, argc, 1, kw, "n", zxv_number(4)));
  if (q < 1) {
    free(xs);
    fail("n must be at least 1");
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
    if (len == 1) {
      zx_set(out, i - 1, zx_get(data, 0));
      continue;
    }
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
    zx_set(out, i - 1, py_float(ctx, result));
  }
  free(xs);
  return out;
}

/* The deviations of two samples from their means, multiplied and summed. */
typedef struct {
  double mx, my, xy, xx, yy;
  size_t n;
} Relation;

static Relation relate(Value x, Value y, const char *name, int through_origin,
                       int squares) {
  size_t nx = 0, ny = 0;
  double *xs = read_doubles(x, &nx, ""), *ys = read_doubles(y, &ny, "");
  if (nx != ny || nx < 2) {
    free(xs);
    free(ys);
    char text[128];
    snprintf(text, sizeof text,
             nx != ny ? "%s requires that both inputs have same number of data points"
                      : "%s requires at least two data points",
             name);
    fail(text);
  }
  ZiranPair none = {0, 0};
  Relation r = {0, 0, 0, 0, 0, nx};
  if (!through_origin) {
    r.mx = ziran_exact_sum(xs, nx).high / (double)nx;
    r.my = ziran_exact_sum(ys, nx).high / (double)nx;
    for (size_t i = 0; i < nx; i++) {
      xs[i] -= r.mx;
      ys[i] -= r.my;
    }
  }
  r.xy = ziran_exact_product(xs, ys, nx, none, none).high;
  if (squares >= 1) {
    r.xx = ziran_exact_product(xs, xs, nx, none, none).high;
  }
  if (squares >= 2) {
    r.yy = ziran_exact_product(ys, ys, nx, none, none).high;
  }
  free(xs);
  free(ys);
  return r;
}

static zx_value st_covariance(zx_value ctx, zx_value args) {
  Relation r = relate(zx_get(args, 0), zx_get(args, 1), "covariance", 0, 0);
  return py_float(ctx, r.xy / (double)(r.n - 1));
}

static zx_value st_correlation(zx_value ctx, zx_value args) {
  Relation r = relate(zx_get(args, 0), zx_get(args, 1), "correlation", 0, 2);
  if (r.xx == 0.0 || r.yy == 0.0) {
    fail("at least one of the inputs is constant");
  }
  return py_float(ctx, r.xy / sqrt(r.xx * r.yy));
}

static Value regression_text(Value self, Value args) {
  (void)args;
  return zx_join("LinearRegression(slope=", number_text(zx_get(self, 0)),
                 ", intercept=", number_text(zx_get(self, 1)), ")");
}

static zx_value st_linear_regression(zx_value ctx, zx_value args) {
  Value kw;
  size_t argc = py_split_args(args, &kw);
  int through_origin = zx_truth(py_arg(args, argc, 2, kw, "proportional", zx_bool(0)));
  Relation r = relate(py_require_arg(args, argc, 0, kw, "x"),
                      py_require_arg(args, argc, 1, kw, "y"), "linear regression",
                      through_origin, 1);
  if (r.xx == 0.0) {
    fail("x is constant");
  }
  Value slope = py_float(ctx, r.xy / r.xx),
        intercept = py_float(ctx, through_origin ? 0 : r.my - r.xy / r.xx * r.mx);
  if (py_absent(py_numeric_factory(ctx))) {
    Value record = zx_props("slope", slope, "intercept", intercept);
    zx_set(record, 0, slope);
    zx_set(record, 1, intercept);
    return record;
  }
  Value fit = py_tuple_from_array(zx_list(slope, intercept));
  zx_set(fit, "slope", slope);
  zx_set(fit, "intercept", intercept);
  zx_set(fit, "__repr__", zxv_bind(regression_text, fit));
  return fit;
}

static Value st_median_grouped(Value ctx, Value args) {
  (void)ctx;
  Value kw;
  size_t argc = py_split_args(args, &kw), n = 0;
  double interval = zx_number(py_arg(args, argc, 1, kw, "interval", zx(1)));
  double *xs = read_doubles(py_require_arg(args, argc, 0, kw, "data"), &n,
                            "no median for empty data");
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
    fail(zx_truth(harmonic) ? "harmonic_mean requires at least one data point"
                            : "fmean requires at least one data point");
  }
  if (!py_absent(weights)) {
    weights = py_to_array(weights);
    if (zx_length(weights) != n) {
      fail("data and weights must be the same length");
    }
  }
  double total = 0, sum = 0, correction = 0;
  for (int i = 0; i < n; i++) {
    double w = py_absent(weights) ? 1 : zx_number(zx_get(weights, i));
    double x = zx_number(zx_get(data, i));
    if (zx_truth(harmonic)) {
      if (x < 0 || w < 0) {
        fail("harmonic mean does not support negative values");
      }
      if (w == 0) {
        continue;
      }
      if (x == 0) {
        return zxv_get(data, zxv_number(i));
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
    fail("sum of weights must be non-zero");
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
  fail("unknown kernel name");
  return -1;
}

static double kernel_inverse(int kind, double p) {
  if (!(p > 0 && p < 1)) {
    fail("p must be in the range 0.0 < p < 1.0");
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
    fail("empty data sequence");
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
    fail("empty data sequence");
  }
  if (!py_is_real(zx_get(data, 0))) {
    py_throw("TypeError", "data sequence must contain ints or floats");
  }
  if (h <= 0) {
    fail("bandwidth must be positive");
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
    fail("overlap requires nonzero standard deviations");
  }
  return ziran_normal_overlap(m, s, u, v);
}

static Value make_normal(Value ctx, double mu, double sigma);

/* CTX holds the distribution, the method and the type of its floats. */
static Value normal_method(Value ctx, Value args) {
  Value self = zx_get(ctx, 0), method = zx_get(ctx, 1), real = zx_get(ctx, 2), kw;
  size_t argc = py_split_args(args, &kw);
  double mu = zx_number(zx_get(self, "mean")), sigma = zx_number(zx_get(self, "stdev"));
  if (zx_equal(method, "overlap")) {
    return py_float(
        real, normal_overlap(mu, sigma, py_require_arg(args, argc, 0, kw, "other")));
  }
  if (zx_equal(method, "samples") || zx_equal(method, "quantiles")) {
    int samples = zx_equal(method, "samples");
    int n = (int)zx_number(samples ? py_require_arg(args, argc, 0, kw, "n")
                                   : py_arg(args, argc, 0, kw, "n", zx(4)));
    Value draw = zx_null(), out = zx_array();
    if (samples) {
      Value seed = py_arg(args, argc, 1, kw, "seed", zx_null());
      draw = py_absent(seed)
                 ? zxv_import("ziran/python-random/random.c", "random")
                 : zx_get(zx_call(zxv_import("ziran/python-random/random.c", "Random"),
                                  seed),
                          "random");
    }
    for (int i = samples ? 0 : 1; i < n; i++) {
      double p = samples ? zx_number(zx_call(draw)) : (double)i / n;
      zxv_append(out,
                 py_float(real, mu + sigma * kernel_inverse(ZIRAN_KERNEL_GAUSSIAN, p)));
    }
    return out;
  }
  if (zx_equal(method, "inv_cdf")) {
    return py_float(
        real,
        mu + sigma * kernel_inverse(ZIRAN_KERNEL_GAUSSIAN,
                                    zx_number(py_require_arg(args, argc, 0, kw, "p"))));
  }
  if (sigma == 0) {
    int score = zx_equal(method, "zscore"), cdf = zx_equal(method, "cdf");
    fail(score ? "zscore() not defined when sigma is zero"
         : cdf ? "cdf() not defined when sigma is zero"
               : "pdf() not defined when sigma is zero");
  }
  double z = (zx_number(py_require_arg(args, argc, 0, kw, "x")) - mu) / sigma;
  if (zx_equal(method, "zscore")) {
    return py_float(real, z);
  }
  int cdf = zx_equal(method, "cdf");
  return py_float(real, ziran_kernel_value(ZIRAN_KERNEL_GAUSSIAN, z, cdf) /
                            (cdf ? 1 : sigma));
}

static Value normal_text(Value self, Value args) {
  (void)args;
  return zx_join("NormalDist(mu=", number_text(zx_get(self, "mean")),
                 ", sigma=", number_text(zx_get(self, "stdev")), ")");
}

static int is_normal(Value value) {
  return !py_absent(value) && zx_truth(zx_get(value, "$normal"));
}

static Value normal_eq(Value self, Value args) {
  Value other = zx_get(args, 0);
  return zx_bool(is_normal(other) &&
                 zx_number(zx_get(self, "mean")) == zx_number(zx_get(other, "mean")) &&
                 zx_number(zx_get(self, "stdev")) == zx_number(zx_get(other, "stdev")));
}

/* Adding or scaling by a number moves or widens the curve. Two independent
 * distributions add their variances. */
static Value normal_operator(Value ctx, Value args) {
  Value self = zx_get(ctx, 0), op = zx_get(ctx, 1), real = zx_get(ctx, 2),
        other = zx_get(args, 0);
  double mu = zx_number(zx_get(self, "mean")), sigma = zx_number(zx_get(self, "stdev"));
  int swapped = zx_equal(op, "__rsub__"), minus = swapped || zx_equal(op, "__sub__");
  if (zx_equal(op, "__neg__")) {
    return make_normal(real, -mu, sigma);
  }
  if (zx_equal(op, "__pos__")) {
    return make_normal(real, mu, sigma);
  }
  int scale = zx_equal(op, "__mul__") || zx_equal(op, "__rmul__"),
      divide = zx_equal(op, "__truediv__");
  if (is_normal(other) && !scale && !divide) {
    double nu = zx_number(zx_get(other, "mean"));
    return make_normal(real, minus ? mu - nu : mu + nu,
                       hypot(sigma, zx_number(zx_get(other, "stdev"))));
  }
  if (!py_is_real(other)) {
    py_throw("TypeError", "unsupported operand type(s) for NormalDist");
  }
  double by = zx_number(other);
  if (divide && by == 0) {
    py_throw("ZeroDivisionError", "float division by zero");
  }
  return scale     ? make_normal(real, mu * by, sigma * fabs(by))
         : divide  ? make_normal(real, mu / by, sigma / fabs(by))
         : swapped ? make_normal(real, -(mu - by), sigma)
                   : make_normal(real, minus ? mu - by : mu + by, sigma);
}

static Value normal_ctor(Value ctx, Value args);

static Value normal_type(Value real) {
  static Value plain, python;
  Value *type = py_absent(py_numeric_factory(real)) ? &plain : &python;
  if (!zx_equal(zxv_typeof(*type), "function")) {
    *type = zxv_bind(normal_ctor, zx_list(real, 0));
    zx_set(*type, "from_samples", zxv_bind(normal_ctor, zx_list(real, 1)));
    zx_set(*type, "__name__", "NormalDist");
    zx_set(*type, "__module__", "statistics");
  }
  return *type;
}

static Value make_normal(Value real, double mu, double sigma) {
  if (sigma < 0) {
    fail("sigma must be non-negative");
  }
  Value center = py_float(real, mu), type = normal_type(real);
  Value self =
      zx_props("mean", center, "median", center, "mode", center, "stdev",
               py_float(real, sigma), "variance", py_float(real, sigma * sigma));
  zx_set(self, "from_samples", zx_get(type, "from_samples"));
  static const char *const methods[] = {"pdf",     "cdf",       "zscore", "inv_cdf",
                                        "samples", "quantiles", "overlap"};
  for (size_t i = 0; i < sizeof methods / sizeof *methods; i++) {
    zx_set(self, methods[i], zxv_bind(normal_method, zx_list(self, methods[i], real)));
  }
  if (py_absent(py_numeric_factory(real))) {
    return self;
  }
  static const char *const operators[] = {"__add__",     "__radd__", "__sub__",
                                          "__rsub__",    "__mul__",  "__rmul__",
                                          "__truediv__", "__neg__",  "__pos__"};
  for (size_t i = 0; i < sizeof operators / sizeof *operators; i++) {
    zx_set(self, operators[i],
           zxv_bind(normal_operator, zx_list(self, operators[i], real)));
  }
  zx_set(self, "$type", type);
  zx_set(self, "$normal", zx_bool(1));
  zx_set(self, "__eq__", zxv_bind(normal_eq, self));
  zx_set(self, "__repr__", zxv_bind(normal_text, self));
  return self;
}

/* CTX holds the type of the floats and whether the arguments are samples. */
static Value normal_ctor(Value ctx, Value args) {
  Value kw, real = zx_get(ctx, 0);
  size_t argc = py_split_args(args, &kw);
  if (zx_truth(zx_get(ctx, 1))) {
    Value data = zx_list(py_to_array(py_require_arg(args, argc, 0, kw, "data")));
    return make_normal(real, zx_number(st_mean(zx_null(), data)),
                       zx_number(st_stdev(zx_null(), data)));
  }
  return make_normal(real, zx_number(py_arg(args, argc, 0, kw, "mu", zx(0))),
                     zx_number(py_arg(args, argc, 1, kw, "sigma", zx(1))));
}

static Value python_numeric(Value unused, Value args) {
  (void)unused;
  py_sort = zx_get(args, 2);
  py_binary = zx_get(args, 3);
  Value factory = zx_get(args, 0), ctx = py_numeric_context(factory, zx_undefined());
  Value result = zx_object();
  zx_set(result, "mean", zxv_bind(st_mean, ctx));
  zx_set(result, "median", zxv_bind(st_median, ctx));
  zx_set(result, "median_low", zxv_bind(st_median_low, ctx));
  zx_set(result, "median_high", zxv_bind(st_median_high, ctx));
  zx_set(result, "quantiles", zxv_bind(st_quantiles, ctx));
  zx_set(result, "linear_regression", zxv_bind(st_linear_regression, ctx));
  zx_set(result, "NormalDist", normal_type(ctx));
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
  zxv_export("_python_numeric", zxv_bind(python_numeric, zx_undefined()));
  zxv_export("StatisticsError", error_type());
  zxv_export("NormalDist", normal_type(zx_null()));
  zxv_export("median_grouped", zxv_bind(st_median_grouped, zx_null()));
  zxv_export("kde", zxv_bind(st_kde, zx_bool(0)));
  zxv_export("kde_random", zxv_bind(st_kde, zx_bool(1)));
  zxv_export("mean", zxv_bind(st_mean, zxv_undefined()));
  zxv_export("fmean", zxv_bind(st_weighted, zx_bool(0)));
  zxv_export("geometric_mean", zxv_bind(st_geometric_mean, zxv_undefined()));
  zxv_export("harmonic_mean", zxv_bind(st_weighted, zx_bool(1)));
  zxv_export("median", zxv_bind(st_median, zxv_undefined()));
  zxv_export("median_low", zxv_bind(st_median_low, zxv_undefined()));
  zxv_export("median_high", zxv_bind(st_median_high, zxv_undefined()));
  zxv_export("mode", zxv_bind(st_mode, zxv_undefined()));
  zxv_export("multimode", zxv_bind(st_multimode, zxv_undefined()));
  zxv_export("pvariance", zxv_bind(st_pvariance, zxv_undefined()));
  zxv_export("pstdev", zxv_bind(st_pstdev, zxv_undefined()));
  zxv_export("variance", zxv_bind(st_variance, zxv_undefined()));
  zxv_export("stdev", zxv_bind(st_stdev, zxv_undefined()));
  zxv_export("quantiles", zxv_bind(st_quantiles, zxv_undefined()));
  zxv_export("covariance", zxv_bind(st_covariance, zxv_undefined()));
  zxv_export("correlation", zxv_bind(st_correlation, zxv_undefined()));
  zxv_export("linear_regression", zxv_bind(st_linear_regression, zxv_undefined()));
}
