# OSS-008: Matplotlib — Fix `OverflowError` When Autoscaling Logit Axes Near `1`

- **Entry ID:** OSS-008
- **Date:** December 30, 2026
- **Category:** Open Source
- **Repository:** [`matplotlib/matplotlib`](https://github.com/matplotlib/matplotlib)
- **Issue:** [#32874](https://github.com/matplotlib/matplotlib/issues/32874)
- **Pull Request:** [#32900](https://github.com/matplotlib/matplotlib/pull/32900)
- **Status:** In Review 🚀

---

## 1. Problem & Symptom

Plotting data containing tiny positive values (e.g., `1e-20`) alongside `1.0`—or values strictly below `1.0` such as `1.0 - 1e-15`, or constant tiny values like `[1e-20, 1e-20]`—on a `"logit"` scale crashed during `fig.canvas.draw()` with `OverflowError` when `LogitLocator.tick_values` evaluated `np.log10(vmax / (1 - vmax))` at `vmax == 1.0`.

---

## 2. Root Cause (IEEE 754 Precision & Margin Expansion)

Two distinct mechanisms forced the logit view upper bound onto `1.0`:

1. **Float64 absorption of `1 - minpos`:** In IEEE 754 `float64` (53-bit significand), numbers in `[0.5, 1.0)` have unit-in-the-last-place $\text{ulp} = 2^{-53}$, while numbers near `1.0` absorb small subtractions whenever `minpos <= 2**-54` ($\approx 5.55 \times 10^{-17}$):
   $$1.0 - \text{minpos} = 1.0 \quad \text{in float64 whenever } \text{minpos} \le 2^{-54}$$
   Both `LogitScale.limit_range_for_scale` (`vmax >= 1 -> 1 - minpos`) and `LogitLocator.nonsingular` (`vmax >= 1 -> 1 - minpos`, and `vmin == vmax -> (0.1 * vmin, 1 - 0.1 * vmin)`) computed `1 - minpos` or `1 - 0.1 * vmin`, silently snapping `vmax` back to `1.0`. Additionally, `limit_range_for_scale` only checked `if not np.isfinite(minpos):`, missing `minpos <= 0`.

2. **Autoscaling logit margin expansion:** Even when the upper data point was strictly below `1.0` (e.g., `1.0 - 1e-15`), `autoscale_view()`'s margin expansion pushed the view limit past `1.0`, and `LogitLocator.view_limits(dmin, dmax)` previously inherited `MaxNLocator.view_limits` without clamping the post-margin limits back inside the open interval `(0, 1)`.

---

## 3. Solution

Applied consistent strict open-interval `(0, 1)` clamping in [`lib/matplotlib/scale.py`](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/scale.py) and [`lib/matplotlib/ticker.py`](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/ticker.py) (`commit 4b97231`):

1. **`LogitScale.limit_range_for_scale`** (`lib/matplotlib/scale.py`):
   - Guards `if not np.isfinite(minpos) or minpos <= 0:` with the existing `minpos = 1e-7` fallback.
   - Clamps upper bounds `>= 1` to `min(1 - minpos, np.nextafter(1.0, 0.0))`, preserving `1 - minpos` when representable and guaranteeing strict `< 1.0` otherwise.

2. **`LogitLocator.nonsingular` & `LogitLocator.view_limits`** (`lib/matplotlib/ticker.py`):
   - Clamps both `vmax >= 1` and the `vmin == vmax` singular branch (`0.1 * vmin` and `min(1 - 0.1 * vmin, np.nextafter(1.0, 0.0))`).
   - Overrides `view_limits(self, dmin, dmax)` (matching the `lib/matplotlib/ticker.pyi` stub parameter contract `(dmin, dmax)`) to return `self.nonsingular(dmin, dmax)`, pulling margin-expanded autoscale limits back inside `(0, 1)`.

---

## 4. Verification

Added targeted regression tests across [`lib/matplotlib/tests/test_scale.py`](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/tests/test_scale.py) and [`lib/matplotlib/tests/test_ticker.py`](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/tests/test_ticker.py):
- `test_logit_limit_range_tiny_minpos` (`minpos` parametrized over `[1e-20, 1e-7, 1e-3]`, asserting `vmax == np.nextafter(1.0, 0.0)` for `minpos <= 2**-54`)
- `test_autoscale_tiny_values` (`[1e-20, 0.5, 1.0]`, `[1e-20, 0.5, 1.0 - 1e-15]`, `[1e-20, 1e-20]`, calling `fig.canvas.draw()` and asserting `0 < ymin < ymax < 1`)
- `test_nonsingular_tiny_minpos`
- `test_view_limits_tiny_values`

Local checks run after final edit:
- `pytest lib/matplotlib/tests/test_ticker.py lib/matplotlib/tests/test_scale.py`: `593 passed, 2 skipped`
- `ruff check`: passed on all modified files
- `stubtest` on `matplotlib.ticker` and `matplotlib.scale`: `Success: no issues found in 2 modules`
