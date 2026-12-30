# OSS-007: PreliZ — Moments, Excess Kurtosis & PR #747 Review (`match_moments`)

- **Entry ID:** OSS-007
- **Date:** December 26, 2026
- **Category:** Open Source (Code Review & Statistical Theory)
- **Repository:** [`arviz-devs/preliz`](https://github.com/arviz-devs/preliz)
- **Issue / PR:** [#746](https://github.com/arviz-devs/preliz/issues/746) · Review on PR [#747](https://github.com/arviz-devs/preliz/pull/747)
- **Status:** Reviewed 💬 (PR [#747](https://github.com/arviz-devs/preliz/pull/747) merged Dec 26, 2026)

---

## 1. Problem & Symptom

[`match_moments`](https://github.com/arviz-devs/preliz/blob/main/preliz/unidimensional/matching.py) fits a target distribution `to_dist` by minimizing squared error against moments of `from_dist`. When `from_dist` was a **sample array** (rather than a frozen `Distribution`), two defects occurred on `main`:

1. **Wrong kurtosis fit (`"k"`):** Fitting `pz.StudentT()` to 5,000 draws from `StudentT(nu=10, mu=0, sigma=1)` with `moments="mvk"` produced `StudentT(nu=5.5, ...)` (`kurtosis ≈ 3.991`) even though the sample's excess kurtosis (`scipy.stats.kurtosis(sample)`) was `0.991`. Even `test_match_moments_custom_moments[normal_array]` emitted `UserWarning: - k: 3.03 vs 0.0251`.
2. **Order-dependent corruption (`"vm"` vs `"mv"`):** Fitting `pz.Gamma()` to 5,000 draws from `Gamma(alpha=3, beta=0.5)` produced `(3.01, 0.507)` for `moments="mv"`, but `(23.2, 1.98)` for `moments="vm"`.

---

## 2. Theory: Moments, Standardized Moments & Excess Kurtosis

Let $X$ be a random variable with mean $\mu = \mathbb{E}[X]$ and standard deviation $\sigma = \sqrt{\operatorname{Var}(X)}$ ($\sigma > 0$). Standardizing $X$ removes location and scale:

$$Z = \frac{X - \mu}{\sigma}$$

### Central vs. Standardized Moments

| Moment Letter in PreliZ | Quantity | Definition | Distribution / Baseline |
| :---: | :--- | :--- | :--- |
| **`m`** | Mean (1st raw moment) | $\mu = \mathbb{E}[X]$ | Location center |
| **`v`** | Variance (2nd central moment) | $\sigma^2 = \mathbb{E}[(X - \mu)^2]$ | Squared spread |
| **`d`** | Standard deviation | $\sigma = \sqrt{\operatorname{Var}(X)}$ | Linear spread |
| **`s`** | Skewness (3rd standardized moment) | $\gamma_1 = \mathbb{E}[Z^3] = \frac{\mu_3}{\sigma^3}$ | Symmetric $\implies 0$ |
| **`k`** | Kurtosis (4th standardized moment) | Raw $\beta_2 = \mathbb{E}[Z^4]$ vs. Excess $\gamma_2 = \mathbb{E}[Z^4] - 3$ | Normal $\mathcal{N}(0,1): \beta_2 = 3,\; \gamma_2 = 0$ |

### Why Raw vs. Excess Kurtosis Broke `StudentT`

For a standard Normal $Z \sim \mathcal{N}(0, 1)$, the 4th moment is:

$$\mathbb{E}[Z^4] = \int_{-\infty}^{\infty} z^4 \frac{1}{\sqrt{2\pi}} e^{-z^2/2}\,dz = 3$$

Because $\mathcal{N}(0, 1)$ serves as the **mesokurtic** reference distribution:
- **Pearson (raw) kurtosis** is $\beta_2 = \mathbb{E}[Z^4]$ ($\ge 1$, equals $3$ for Normal).
- **Fisher (excess) kurtosis** subtracts $3$:
  $$\gamma_2 = \mathbb{E}[Z^4] - 3$$
  so $\gamma_2 = 0$ for Normal, $\gamma_2 > 0$ (leptokurtic / heavier tails, e.g. Student-$t$), and $\gamma_2 < 0$ (platykurtic / lighter tails, e.g. Uniform $= -1.2$).

For a Student-$t$ distribution with $\nu > 4$ degrees of freedom, the excess kurtosis is:

$$\gamma_2(\nu) = \frac{6}{\nu - 4}$$

PreliZ (`Distribution.kurtosis()`, `num_kurtosis()` in `distribution_helper.py`, and `scipy.stats.kurtosis(..., fisher=True)`) all follow **Fisher excess kurtosis**. Because `matching.py` computed raw kurtosis $\frac{1}{n}\sum z_i^4$ (`~3.991`) without subtracting $3$, `optimize_moments` tried to match `to_dist.moments("k")` ($\frac{6}{\nu - 4}$) to $3.991$ instead of $0.991$:

$$\nu \approx 4 + \frac{6}{3.991} \approx 5.50 \qquad \text{instead of} \qquad \nu \approx 4 + \frac{6}{0.991} \approx 10.05$$

### Why Optimizer Alignment Broke `"vm"`

In `preliz/internal/optimization.py`, `optimize_moments` evaluates:

```python
vals = dist.moments(moments)
return np.sum((vals - target) ** 2)
```

`Distribution.moments(types)` loops `for m_t in types:` and preserves the caller's exact letter order (`"vm"` $\rightarrow$ `[var, mean]`). Previously, `matching.py` used five sequential `if` checks (`m`, `v`, `d`, `s`, `k`), hardcoding `target` to `[mean, var]` — equating `to_dist.var()` to the sample mean and `to_dist.mean()` to the sample variance.

---

## 3. PR #747 Review & Verified Edge Cases

Checked out `review-pr-747` (`commit 58760c8`) locally and verified:
1. **`pytest preliz/tests/test_matching.py -v`:** all `13` tests pass, and `normal_array` warning drops from `k: 3.03 vs 0.0251` to `k: 0.0275 vs 0.0251`.
2. **Permutation invariance (`"mdk"` vs `"kdm"` on `Gamma(3, 0.5)` draws):** both produce identical fits `Gamma(alpha=2.39, beta=0.416)`.
3. **Zero-variance edge case (`std == 0`) caught in review:** PR `#747` computes `z_vals = (from_dist - mean) / std` eagerly on every array-like call, even when neither `"s"` nor `"k"` is requested:
   ```python
   pz.match_moments(np.array([2.0, 2.0, 2.0, 2.0]), pz.Normal(sigma=1), moments="m", plot=False)
   # RuntimeWarning: invalid value encountered in divide (matching.py:105)
   ```
   Posted constructive review feedback on [PR #747](https://github.com/arviz-devs/preliz/pull/747) recommending computing standardized values only when `"s"` or `"k"` is in `moments` (or computing requested moments lazily in a loop like `Distribution.moments`).

**Outcome (Dec 26, 2026):** `@M-Colley` pushed commit [`dc3da1b`](https://github.com/arviz-devs/preliz/commit/dc3da1ba67159b56f472cdd5661ae724fe45bd2e) (*"Compute only the requested moments in match_moments"*) addressing this zero-variance `RuntimeWarning` catch, and `#747` was merged the same day.
