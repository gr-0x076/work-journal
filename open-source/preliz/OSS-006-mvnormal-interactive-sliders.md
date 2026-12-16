# OSS-006: PreliZ — Add Covariance and Precision Sliders to `MvNormal.plot_interactive`

- **Entry ID:** OSS-006
- **Date:** December 17, 2026
- **Category:** Open Source
- **Repository:** [`arviz-devs/preliz`](https://github.com/arviz-devs/preliz)
- **Issue:** [#621](https://github.com/arviz-devs/preliz/issues/621)
- **Pull Request:** [#742](https://github.com/arviz-devs/preliz/pull/742) (Draft `[WIP]`)
- **Status:** Draft PR 🛠️ (Prototype awaiting API feedback on [#621](https://github.com/arviz-devs/preliz/issues/621#issuecomment-7785672372))

---

## 1. Problem

In `preliz/distributions/continuous_multivariate.py`, `MvNormal.plot_interactive` previously created `ipywidgets` controls only for the mean vector (`mu-1`, `mu-2`, ...) and captured `cov` and `tau` unchanged:

```python
cov, tau = args.get("cov", None), args.get("tau", None)
...
params = {"mu": np.asarray(list(args.values()), dtype=float), "cov": cov, "tau": tau}
```

Users could shift the location $\mu$, but could not interactively explore variance, correlation, covariance, or precision.

Two constraints complicate a naive fix:
1. **Positive-definiteness (PD):** A valid covariance matrix $\Sigma$ (and precision matrix $T = \Sigma^{-1}$) must stay symmetric positive definite (`MvNormal._update` computes `np.linalg.inv(cov)`). Even adjusting only diagonal entries while keeping off-diagonals fixed can fail—for instance, changing `cov[0, 0]` from `1.0` to `0.5` with fixed off-diagonal `0.8` gives $\det(\Sigma) = 0.5 \cdot 1.0 - 0.8^2 = -0.14 < 0$.
2. **Dimensionality & UI constraints:** `plot_mvnormal` supports `marginals=False` (joint 2D density contours) only when `dim == 2`, and PreliZ's `get_slider` clamps nonzero values to `(eps, np.inf)` if passed `self.params_support[1]`, which would block negative off-diagonal terms.

---

## 2. Mathematical Concept & Solution

Instead of exposing raw, unconstrained matrix entries, the prototype reparameterizes the matrix sliders so updates stay symmetric positive definite by construction:

1. **For 2D (`dim == 2`):** Parameterize via marginal standard deviations $\sigma_0, \sigma_1 > 0$ and bounded correlation $\rho \in [-0.99, 0.99]$:
   $$\sigma_i = \sqrt{\Sigma_{ii}}, \qquad \rho = \frac{\frac{1}{2}(\Sigma_{01} + \Sigma_{10})}{\sigma_0 \sigma_1}$$
   Reconstructing
   $$\Sigma = \begin{pmatrix} \sigma_0^2 & \rho\,\sigma_0\sigma_1 \\ \rho\,\sigma_0\sigma_1 & \sigma_1^2 \end{pmatrix}$$
   guarantees $\det(\Sigma) = \sigma_0^2 \sigma_1^2 (1 - \rho^2) > 0$ and avoids singular inversion at $|\rho| = 1$.

2. **For higher dimensions (`dim > 2`):** Factor the symmetrized covariance matrix using Cholesky decomposition $L L^\top = \frac{1}{2}(\Sigma + \Sigma^\top)$ with positive diagonal support `(eps, inf)` and unconstrained off-diagonals `(-inf, inf)` for $i > j$. Reconstructing $\Sigma = L L^\top$ guarantees symmetry and positive definiteness for arbitrary dimension $k$.

3. **Preserving `cov` vs `tau`:** Track `param_name = self.param_names[1]`. Inside the callback, extract `mu` explicitly by slider key (`mu-{i+1}`) rather than `list(args.values())`, rebuild `cov`, and pass either `{"mu": mu, "cov": cov}` or `{"mu": mu, "tau": np.linalg.inv(cov)}`.

---

## 3. Implementation & Open API Question

In `preliz/distributions/continuous_multivariate.py` (`MvNormal.plot_interactive`, commit `468ad6e`):

- Symmetrizes `0.5 * (self.cov + self.cov.T)` when initializing slider values (also keeping compatibility with existing non-symmetric `tau` fixtures in `plot_interactive.ipynb`).
- Builds `sigma-1`, `sigma-2`, and bounded `rho` (`[-0.99, 0.99]`) for `dim == 2`, or lower-triangular `chol-{row+1}-{column+1}` sliders for `dim > 2`.
- Reconstructs only the active `param_name` (`"cov"` or `"tau"`) before calling `self.__init__(**params)`.

An open design question was posted on [#621](https://github.com/arviz-devs/preliz/issues/621#issuecomment-7785672372) asking `@aloctavodia` whether he prefers this reparameterized API (and how `tau`-initialized distributions should be exposed) or raw matrix sliders with PD validation, so PR [#742](https://github.com/arviz-devs/preliz/pull/742) was opened as a `[WIP]` Draft.

---

## 4. Verification

Added widget-callback tests in `preliz/tests/plot_interactive.ipynb`:
- `test_plot_interactive_mvnormal_2d_covariance_sliders`: tests both `cov` and `tau` in 2D (`marginals=False`), mutates `sigma-1`, and checks `dist.cov`, `dist.tau == inv(dist.cov)`, and preserved `param_names[1]`.
- `test_plot_interactive_mvnormal_3d_cholesky_sliders`: tests `pdf`, `cdf`, and `ppf` for 3D (`cov` and `tau`), mutates `chol-2-1`, and verifies strictly positive eigenvalues (`eigvalsh(dist.cov) > 0`), `dist.tau == inv(dist.cov)`, and `param_names[1]`.

Checks observed locally:
- `uv run pytest preliz/tests/test_plots.py -q`: `44 passed`
- `uv run --no-sync pytest preliz/tests/test_distributions.py -q`: `146 passed, 1 failed` (`test_to_pymc` fails locally with `NameError: name 'Model' is not defined` because optional `pymc` is not installed)
- `uv run ruff check preliz`: all checks passed
