> Historical task file (stage 1); paths refer to the pre-move layout where noted.

# Task file: option-price dataset from the COS method (exact quotes, noise mask, notebook)

> After approval, Step 0 copies this file verbatim to `one_asset_model/dataset/dataset_v0/OPTIONS_TASK.md`.
> It is written so that each step can be given to a small agent. Do the steps in order.

## Context
The underlying dataset in `one_asset_model/dataset` is finished: `main.generate(cfg)` returns `parameters (n, A, 5)`,
`prices (n, A, T+1)`, `variances (n, A, T+1)`. The option layer is missing and is needed now. The pricer is not a
research topic: it must be a correct, citable, deterministic map (variance now, parameters) -> option prices. We use
the COS method of Fang & Oosterlee (2008): `one_asset_model/studies/A_Novel_Pricing_Method_for_Eur.pdf`.

Decisions taken by the user (do not reopen them):
1. Quotes are first computed **exactly** ("clean"); noise is a separate overlay.
2. Noise is **relative**: `noisy = clean * exp(sd * eps)`, `eps ~ N(0, 1)`, default `sd = 0.005`. The underlying will
   later get noise of the same form and size; that is NOT part of this task.
3. A **boolean mask says which quotes receive noise** (True = noisy, False = left exact).
4. Strikes are **re-centred on the current spot** on every date; times to maturity are constant.
5. **Daily surfaces, computed with CuPy on the GPU**, are the production choice. The same code is **duplicated in
   NumPy** (separate file, same function names) for reading, testing and speed comparison.

## 0. Ground rules for every agent
- Work from the repository root `/home/kondr/Bayesian-Inference-for-Stochastic-Volatility-Models`. Run Python only as
  `uv run python ...` and tests as `uv run pytest ...`.
- Never run `git add`, `git commit`, `git push`. Never edit anything under `one_asset_model/legacy/`.
- No SymPy. No pandas in numerical code (pandas is allowed only for tables inside the notebook).
- Do not change the first four random streams in `main._streams` (existing data must stay bit-for-bit identical).
- Copy the code blocks of this file exactly. They were run and validated on 2026-11-19. Add docstrings and type
  hints in the house style (`.claude/agents/code-structure.md`), but do not "simplify" the maths.
- If a check fails: **stop and report the numbers**. Do not loosen a tolerance, do not change a default.
- Shapes are written `(c, D, M, J, N)`: `c` paths in the current chunk, `D` dates, `M` maturities (6), `J` strikes (7),
  `N` cosine terms. The asset axis `A` is 1 and is kept in every stored array.

## 1. What the dataset looks like
Each path has a hidden variance path `v_t`. On each date the whole option surface is a deterministic function of
`(v_t, kappa, theta, xi, rho)` only, so the options form a **path of surfaces** on top of the same underlying path:

| key | shape | dtype | meaning |
|---|---|---|---|
| `parameters` | `(n, A, 5)` | float64 | existing; columns `v_0, kappa, theta, xi, rho` |
| `prices` | `(n, A, T+1)` | float64 | existing; `S_t` on the Euler grid (`T = 2268` steps) |
| `variances` | `(n, A, T+1)` | float64 | existing; `v_t >= 0` |
| `obs_days` | `(D,)` | int64 | trading days `1, 2, ..., 567` (`D = 567`) |
| `obs_steps` | `(D,)` | int64 | index into the Euler grid: `obs_days * steps_per_day` |
| `obs_times` | `(D,)` | float64 | years: `obs_days / 252` |
| `strike_ratios` | `(M, J)` | float64 | `K / S_t`, the same on every date |
| `is_call` | `(J,)` | bool | column is a call (`z_j >= 0`) or a put (`z_j < 0`) |
| `quotes_clean` | `(n, A, D, M, J)` | float64 | exact out-of-the-money price divided by `S_t` |
| `noise_mask` | `(n, A, D, M, J)` | bool | True where noise was applied |
| `quotes` | `(n, A, D, M, J)` | float64 | the observed quotes (clean where mask is False) |
| `config` | dict | | `cfg.to_dict()` |

- 42 quotes per date, 23,814 per path. For `n = 10,000`: `quotes_clean` and `quotes` are 1.9 GB each, `noise_mask`
  0.24 GB. They are written to disk as `.npy` files through memory maps (never held whole in RAM).
- All 42 quotes of a date share one hidden number `v_t`; all 567 surfaces share the 4 parameters. That redundancy is
  what makes the parameters learnable. The noise stops `v_t` from being read off exactly.
- Absolute price of a quote = `quote * S_t`, with `S_t = prices[:, :, obs_steps]`.
- Out-of-the-money convention: put if `z_j < 0`, call if `z_j >= 0`. The other side follows from put-call parity.

## 2. The COS algorithm (abstract; paper equation numbers in brackets)
Paper letters -> ours: `lambda = kappa`, `u_bar = theta`, `eta = xi`, `u_0 = v` (variance on the date), `Delta t = tau`,
`mu = r - q = cfg.market.drift`, `r = cfg.market.rate`, `x = ln(S_t / K) = -ln(ratio)`.

Input for one (path, date, maturity): `v, kappa, theta, xi, rho, tau`, the 7 strike ratios of that maturity.
Output: 7 put prices per unit of spot.

1. **Cumulants** of `ln(S_T/S_t)` [Table 11], `e1 = exp(-kappa tau)`, `e2 = exp(-2 kappa tau)`:
   `c1 = mu tau + (1 - e1)(theta - v)/(2 kappa) - theta tau / 2`
   `c2 = [ xi tau kappa e1 (v - theta)(8 kappa rho - 4 xi) + kappa rho xi (1 - e1)(16 theta - 8 v)
         + 2 theta kappa tau (-4 kappa rho xi + xi^2 + 4 kappa^2)
         + xi^2 ((theta - 2 v) e2 + theta (4 e1 - 5) + 2 v) + 8 kappa^2 (v - theta)(1 - e1) ] / (8 kappa^3)`
   **Do NOT copy c2 from the paper.** Table 11 prints `theta (6 e1 - 7)`; that is a typo. `theta (4 e1 - 5)` is correct.
2. **Range**, shared by the 7 strikes [sec. 5.3, widened by the strike spread]:
   `h = L sqrt(max(|c2|, c2_floor))`, `a = c1 + min_j x_j - h`, `b = c1 + max_j x_j + h`. Always `a < 0 < b`.
3. **Frequencies** `w_k = k pi / (b - a)`, `k = 0, ..., N-1`.
4. **Heston characteristic function** [formula after eq. 34], principal square root and logarithm:
   `beta = kappa - i rho xi w`, `D = sqrt(beta^2 + (w^2 + i w) xi^2)`, `G = (beta - D)/(beta + D)`, `e = exp(-D tau)`
   `phi(w) = exp( i w mu tau + (v/xi^2) (1 - e)/(1 - G e) (beta - D)
                 + (kappa theta/xi^2) (tau (beta - D) - 2 log((1 - G e)/(1 - G))) )`
5. **Put payoff coefficients** [22, 23, 29] on `[c, d] = [a, 0]`:
   `chi_k = (cos(-w_k a) - e^a + w_k sin(-w_k a)) / (1 + w_k^2)`
   `psi_k = sin(-w_k a) / w_k` for `k >= 1`, `psi_0 = -a`;  `U_k = 2/(b - a) (-chi_k + psi_k)`
6. **COS sum** [34], the `k = 0` term multiplied by 1/2:
   `put_j = ratio_j e^{-r tau} Re{ sum_k phi(w_k) U_k exp(i w_k (x_j - a)) }`
7. **Call by parity** [50]: `call_j = put_j + e^{-q tau} - ratio_j e^{-r tau}`, `q = r - mu`.
8. **Clip** to no-arbitrage bounds (COS can return about -1e-7 far out of the money):
   `0 <= put <= ratio e^{-r tau}`; `max(e^{-q tau} - ratio e^{-r tau}, 0) <= call <= e^{-q tau}`.

Why the put is priced and the call derived: the put payoff is bounded; the call payoff grows exponentially and loses
accuracy (paper Remark 5.2).

### Accuracy facts measured on our own simulated states (2026-11-19)
The paper's settings (`N` about 200, `L = 12`) are **not enough for our prior**. About a quarter of prior draws have a
Feller ratio `2 kappa theta / xi^2` below 0.1; the return density is then close to a spike with a fat left tail, and
the error is set by the range `L`, not by `N` (raising `N` alone changes nothing; `N` must grow with `L`).

| `N`, `L` | max abs error (units of spot) | 99.9% quantile | quotes with error > 0.5% of price |
|---|---|---|---|
| 256, 12 (paper) | 8e-4 | 4e-4 | 3.2% |
| 1024, 32 | 5e-5 | 2e-5 | 0.4% |
| **2048, 48 (default)** | **1e-5** | **4e-6** | **0.1%** |
| 4096, 64 | 1e-6 | 5e-7 | 0.0% |

The median error is 1e-16 in every row: almost all quotes are exact; the errors sit in economies with Feller ratio
below about 0.01 at the 2-year maturity. The legacy pricer `legacy.data_generation_options.heston_call` is wrong at
low variance (errors up to 0.7) and must **not** be used as a reference; tests use SciPy quadrature instead.

## 3. Steps

### Step 0. Save this file
Copy this file to `one_asset_model/dataset/dataset_v0/OPTIONS_TASK.md`. Check: file exists.

### Step 1. Install CuPy (stop and report if it fails)
`torch` reports CUDA 13.0 and the GPU is an RTX 5070 Ti with 12 GB. Run `uv add cupy-cuda13x`. Then run
`uv run python -c "import cupy as cp; print(cp.__version__, float(cp.exp(cp.arange(3) * 1j).real.sum()))"`.
Expected: a version and `1.1242...`. If the install or the command fails, **stop and report the error text**; do not
try other packages on your own. Steps 2-5 and 7 (NumPy parts) do not need CuPy and may proceed.

### Step 2. `one_asset_model/dataset/dataset_v0/config.py` (edit)
1. `MarketConfig`: add field `rate: float = 0.0  # risk-free rate r per year; dividend yield q = rate - drift`.
2. Add three frozen dataclasses, each with a docstring and `__post_init__` validation (`ValueError`):
   - `COSConfig`: `n_terms: int = 2048` (cosine terms N), `range_multiplier: float = 48.0` (L),
     `c2_floor: float = 1e-10` (lower bound on |c2|). Validate `n_terms >= 16`, `range_multiplier > 0`, `c2_floor > 0`.
   - `ObservationConfig`: `every_days: int = 1` (a surface every this many trading days). Validate `>= 1`.
   - `OptionNoiseConfig`: `sd: float = 0.005` (sd of the log-noise), `noisy_fraction: float = 1.0` (probability that a
     quote is noisy). Validate `sd >= 0`, `0 <= noisy_fraction <= 1`.
3. `SimulationConfig`: add `cos: COSConfig`, `observation: ObservationConfig`, `option_noise: OptionNoiseConfig`, each
   with `field(default_factory=...)`, **after** the existing fields.
4. `SimulationConfig.__post_init__`: **delete** the two lines that raise "the time grid must reach the longest option
   maturity" (prices depend on the state, not on the future path) and delete that sentence from the docstring.
5. `from_dict`: add `cos=COSConfig(**d["cos"])`, `observation=ObservationConfig(**d["observation"])`,
   `option_noise=OptionNoiseConfig(**d["option_noise"])`, and nothing else.
6. Update the module docstring `Classes:` list.
Check: `uv run python -m one_asset_model.dataset.dataset_v0.main` prints only `[PASS]` (22 checks; it includes the JSON round trip).

### Step 3. `one_asset_model/dataset/dataset_v0/heston_cf.py` (new, NumPy)
```python
import numpy as np

def heston_cf(w, v, tau, kappa, theta, xi, rho, mu):
    beta = kappa - 1j * rho * xi * w
    D = np.sqrt(beta**2 + (w**2 + 1j * w) * xi**2)
    G = (beta - D) / (beta + D)
    e = np.exp(-D * tau)
    return np.exp(1j * w * mu * tau + v / xi**2 * (1 - e) / (1 - G * e) * (beta - D)
                  + kappa * theta / xi**2 * (tau * (beta - D) - 2 * np.log((1 - G * e) / (1 - G))))

def log_return_cumulants(v, tau, kappa, theta, xi, rho, mu):
    e1 = np.exp(-kappa * tau)
    e2 = np.exp(-2 * kappa * tau)
    c1 = mu * tau + (1 - e1) * (theta - v) / (2 * kappa) - 0.5 * theta * tau
    c2 = (xi * tau * kappa * e1 * (v - theta) * (8 * kappa * rho - 4 * xi)
          + kappa * rho * xi * (1 - e1) * (16 * theta - 8 * v)
          + 2 * theta * kappa * tau * (-4 * kappa * rho * xi + xi**2 + 4 * kappa**2)
          + xi**2 * ((theta - 2 * v) * e2 + theta * (4 * e1 - 5) + 2 * v)
          + 8 * kappa**2 * (v - theta) * (1 - e1)) / (8 * kappa**3)
    return c1, c2
```
All arguments broadcast against each other; `w` may be complex. Check (run as a one-off command):
`heston_cf(np.array(0.), .04, .5, 1.5, .04, .5, -.6, 0.03)` equals `1+0j`; with `w = np.array(-1j)` it equals
`exp(0.03 * 0.5) = 1.015113064615719` to 1e-12.

### Step 4. `one_asset_model/dataset/dataset_v0/cos_method.py` (new, NumPy)
```python
import numpy as np
from one_asset_model.dataset.dataset_v0.heston_cf import heston_cf, log_return_cumulants

def put_coefficients(a, b, n_terms):
    """a, b: (..., 1).  Returns w (..., N) and U (..., N)."""
    k = np.arange(n_terms)
    w = k * np.pi / (b - a)
    chi = (np.cos(-w * a) - np.exp(a) + w * np.sin(-w * a)) / (1 + w**2)
    psi = np.where(k == 0, -a, np.sin(-w * a) / np.where(k == 0, 1.0, w))   # inner where avoids 0/0 at k = 0
    return w, 2 / (b - a) * (-chi + psi)

def cos_put_rows(v, tau, kappa, theta, xi, rho, ratios, mu, r, n_terms, L, c2_floor):
    """v (c, D, 1); tau (1, 1, M); kappa, theta, xi, rho (c, 1, 1); ratios (1, 1, M, J).
    Returns puts per unit spot, (c, D, M, J), NOT clipped."""
    x = -np.log(ratios)                                              # (1, 1, M, J)
    c1, c2 = log_return_cumulants(v, tau, kappa, theta, xi, rho, mu)  # (c, D, M)
    h = L * np.sqrt(np.maximum(np.abs(c2), c2_floor))
    a = (c1 + x.min(axis=-1) - h)[..., None]                         # (c, D, M, 1)
    b = (c1 + x.max(axis=-1) + h)[..., None]
    w, U = put_coefficients(a, b, n_terms)                           # (c, D, M, N)
    ex = lambda z: np.asarray(z)[..., None]                          # add the N axis
    F = heston_cf(w, ex(v), ex(tau), ex(kappa), ex(theta), ex(xi), ex(rho), mu) * U
    F[..., 0] *= 0.5                                                 # the prime on the sum
    out = np.empty(F.shape[:-1] + (x.shape[-1],))                    # (c, D, M, J)
    for j in range(x.shape[-1]):                                     # loop over 7 strikes: keeps memory at (c, D, M, N)
        out[..., j] = np.real((F * np.exp(1j * w * (x[..., j:j + 1] - a))).sum(axis=-1))
    return ratios * np.exp(-r * tau)[..., None] * out
```
Notes for the agent: do not replace the strike loop by one 5-axis array (it needs 7 times the memory); do not move the
`0.5` weight; do not take `np.real` before the sum over `k`.
Check: for `k = 0, 1, 7, 50`, `a = -0.8`, `b = 0.6`, compare `chi`, `psi` (recover them inside the test by recomputing
the two formulas) with `scipy.integrate.quad` of `exp(y) cos(w (y - a))` and `cos(w (y - a))` over `[a, 0]`: 1e-10.

### Step 5. `one_asset_model/dataset/dataset_v0/option_surfaces.py` (new)
Functions:
- `observation_days(cfg) -> np.ndarray`: `np.arange(every, horizon_days + 1, every)` with `every = cfg.observation.every_days`.
- `strike_ratios(cfg) -> np.ndarray (M, J)`: `strike_grid(cfg) / cfg.market.S_0` (reuse `strike_grid.strike_grid`).
- `otm_quotes(cfg, puts) -> np.ndarray`: puts `(c, D, M, J)` -> clipped out-of-the-money quotes, same shape:
  ```python
  tau = np.array(cfg.options.maturities)[:, None]                 # (M, 1)
  ratios = strike_ratios(cfg)                                     # (M, J)
  r, q = cfg.market.rate, cfg.market.rate - cfg.market.drift
  disc_k, disc_s = ratios * np.exp(-r * tau), np.exp(-q * tau)    # (M, J), (M, 1)
  puts = np.clip(puts, 0.0, disc_k)
  calls = np.clip(puts + disc_s - disc_k, np.maximum(disc_s - disc_k, 0.0), disc_s)
  is_call = np.array(cfg.options.z_grid) >= 0                     # (J,)
  return np.where(is_call, calls, puts)
  ```
- `price_surfaces(cfg, variances, parameters, backend="numpy", chunk_paths=None, out=None) -> np.ndarray`:
  1. `n, A = parameters.shape[:2]`; raise `NotImplementedError` if `A != 1`.
  2. `steps = observation_days(cfg) * cfg.grid.steps_per_day`; `D = len(steps)`.
  3. `out` is the array to fill, shape `(n, A, D, M, J)`; if `None` allocate `np.empty`. (The builder passes a memmap.)
  4. `chunk_paths` default: `max(1, int(1.5e9 // (D * M * cfg.cos.n_terms * 16 * 8)))` (about 1.5 GB of work arrays;
     gives 1 for the default daily setting, which is fine).
  5. For `i` in `range(0, n, chunk_paths)`: `sl = slice(i, i + chunk_paths)`;
     `v = variances[sl, 0][:, steps][:, :, None]` `(c, D, 1)`; `kappa, theta, xi, rho = (parameters[sl, 0, k][:, None, None] for k in (1, 2, 3, 4))`
     (column order from `cfg.prior.names`: assert it equals `("v_0", "kappa", "theta", "xi", "rho")`);
     `tau = np.array(cfg.options.maturities)[None, None, :]`; `ratios = strike_ratios(cfg)[None, None]`;
     `puts = rows(v, tau, kappa, theta, xi, rho, ratios, cfg.market.drift, cfg.market.rate, cfg.cos.n_terms, cfg.cos.range_multiplier, cfg.cos.c2_floor)`;
     `out[sl, 0] = otm_quotes(cfg, puts)`.
  6. `rows` is `cos_method.cos_put_rows` for `backend == "numpy"` and `cos_method_cupy.cos_put_rows` for `"cupy"`
     (import CuPy only inside that branch). Anything else: `ValueError`.
  7. After the loop: raise `FloatingPointError` if any value of `out` is not finite.
Checks (one-off script, NumPy backend):
- paper benchmark [53]: `v=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711`, ratio 1, `mu=r=0`, defaults
  `N=2048, L=48`: `100 * put` = 5.785155450 for `tau=1` and 22.318945791 for `tau=10`, both within 1e-6
  (at-the-money with r = q = 0 the call equals the put);
- `SimulationConfig(n_paths=3)`, `generate`, `price_surfaces`: shape `(3, 1, 567, 6, 7)`, finite, all values >= 0.

### Step 6. `one_asset_model/dataset/dataset_v0/cos_method_cupy.py` (new, CuPy duplicate)
Copy `heston_cf`, `log_return_cumulants`, `put_coefficients`, `cos_put_rows` from Steps 3-4 into this one file and
change **only** this: `import cupy as cp`, every `np.` becomes `cp.`. Then wrap the entry point:
`cos_put_rows(...)` first converts every array argument with `cp.asarray`, runs the same body, and returns
`cp.asnumpy(result)` (a NumPy array). Scalars (`mu, r, n_terms, L, c2_floor`) stay Python numbers.
Module docstring: "line-for-line duplicate of heston_cf.py and cos_method.py; keep the two in sync".
Check: for `SimulationConfig(n_paths=3)`: `price_surfaces(..., backend="cupy")` equals the NumPy result, max abs
difference below 1e-12.

### Step 7. `one_asset_model/dataset/dataset_v0/option_noise.py` (new)
```python
def noise_mask(noise, shape, rng):          # noise: OptionNoiseConfig
    return rng.random(shape) < noise.noisy_fraction          # bool; fraction 1.0 -> all True

def add_relative_noise(noise, clean, mask, rng):
    eps = rng.standard_normal(clean.shape)                   # drawn for EVERY quote, used only where mask is True
    return np.where(mask, clean * np.exp(noise.sd * eps), clean)
```
Both generators are "consumed in place". Drawing `eps` for every quote means changing the mask never changes the
noise values of the other quotes. Check: `mask` False -> output equals `clean` exactly; `sd = 0` -> output equals
`clean`; with `noisy_fraction = 1`, `log(noisy / clean)` over 1e6 positive quotes has mean within `3 * sd / 1000`
of 0 and standard deviation within 1% of `sd`.

### Step 8. `one_asset_model/dataset/dataset_v0/main.py` (edit) and `build_options.py` (new)
1. `main._streams`: change `spawn(4)` to `spawn(6)`; update its docstring (stream 5 = noise mask, stream 6 = noise
   values). Every existing caller unpacks 4 names: change them to unpack 6 with `_` for the unused ones
   (`generate`: `prior_rng, path_rng, truth_rng, _, _, _`; `generate_linear_debug`: index `[3]` stays).
   Check: the 22 smoke checks still pass (spawned children do not depend on how many are spawned).
2. New module `build_options.py` with `build(cfg, out_dir, backend="cupy") -> dict` and a command line:
   1. `out = generate(cfg)`; `mask_rng, noise_rng = _streams(cfg)[4:6]`.
   2. Create `out_dir`; open memory maps with `np.lib.format.open_memmap(path, mode="w+", dtype=..., shape=(n, A, D, M, J))`
      for `quotes_clean.npy` (float64), `noise_mask.npy` (bool), `quotes.npy` (float64).
   3. `price_surfaces(cfg, out["variances"], out["parameters"], backend=backend, out=quotes_clean_memmap)`.
   4. Noise in chunks of 100 paths, **in path order** (so the result does not depend on the chunk size):
      `m = noise_mask(cfg.option_noise, chunk.shape, mask_rng)`; `quotes[sl] = add_relative_noise(cfg.option_noise, chunk, m, noise_rng)`; `mask[sl] = m`.
   5. Save small arrays with `np.save`: `parameters, prices, variances, times, obs_days, obs_steps, obs_times,
      strike_ratios, is_call, truth_parameters, truth_corner_id`; save `config.json` (`json.dump(cfg.to_dict())`).
   6. Flush the memmaps; return a dict of the key names of section 1 -> arrays (memmaps for the three big ones).
   Command line: `uv run python -m one_asset_model.dataset.dataset_v0.build_options --n-paths 10000 --out data/options --backend cupy`
   (`/data/` is already in `.gitignore`). Print elapsed seconds for pricing and for noise.
3. `main.main()`: add 4 smoke checks on a tiny config (`n_paths=4`, `ObservationConfig(every_days=63)`,
   `COSConfig(n_terms=256, range_multiplier=12.0)`, NumPy backend, temporary directory): shapes; quotes within
   `[0, 1]`; `quotes == quotes_clean` where the mask is False and differ where True; same seed -> identical files.

### Step 9. Tests: `tests/one_asset_model/dataset_v0/test_options.py` (new; add an empty-docstring `__init__`-free folder like the existing test folders, plus a one-line `README.md`)
1. `test_cf_basic`: the two checks of Step 3.
2. `test_cumulants_match_cf`: for 200 draws from the prior (`sample_parameters`) and `tau` in the six maturities,
   `c1 = Im(d/dw log phi)` and `c2 = -d2/dw2 log phi` at 0 by central differences (`h = 1e-3`, use
   `np.log(phi)` on complex `w = +-h, 0`): relative error below 1e-4.
3. `test_payoff_coefficients`: the Step 4 check.
4. `test_paper_benchmark`: the Step 5 benchmark.
5. `test_against_scipy_quadrature`: independent Lewis-formula price with `scipy.integrate.quad`:
   `call = 1 - sqrt(ratio)/pi * integral_0^inf Re[exp(i u ln(1/ratio)) phi(u - i/2)] / (u^2 + 1/4) du`
   (integrate over `[0,5], [5,50], [50,500], [500,5000]` with `limit=400`, `mu = r = 0`), `put = call - 1 + ratio`.
   20 prior draws x 3 maturities x 3 strikes with `v = theta`: COS (defaults) within 1e-4.
6. `test_convergence_on_corners`: the 32 ground-truth corners (`ground_truth.corner_parameters(cfg).reshape(32, 5)`),
   `v` in `{0, theta/4, theta, 4 theta}`, all maturities and strikes: defaults vs `N=8192, L=96` max abs difference
   below 1e-4. **Report the measured maximum in the step report** (expected about 1e-5).
7. `test_surface_sanity`: quotes finite, within bounds, calls non-increasing in strike, puts non-decreasing in strike.
8. `test_noise` (Step 7 checks) and `test_noise_chunk_independent` (noise built in chunks of 2 and of 5 paths is identical).
9. `test_cupy_matches_numpy`: `pytest.importorskip("cupy")`; Step 6 check.
Check: `uv run pytest tests/one_asset_model/dataset_v0 -q` all green, runtime under 2 minutes.

### Step 10. Timing table and production run
1. Time `price_surfaces` on 20 paths: backends NumPy and CuPy, `every_days` 1 and 5, default `N, L`. Print a table of
   seconds per path and the extrapolation to 10,000 paths. Estimates to compare against: NumPy about 3 s per path
   daily (about 8 hours for 10,000 paths on one core; this is why NumPy is the reading and testing version only);
   CuPy expected 10 to 30 minutes for 10,000 paths daily. Report the measured numbers; do not start the full run if
   the CuPy extrapolation exceeds 2 hours: stop and report.
2. Otherwise run the command of Step 8 with `--n-paths 10000 --backend cupy` and report file sizes and elapsed time.

### Step 11. `one_asset_model/dataset/dataset_v0/options_visualiser.ipynb` (new)
Same first cell (repository root on the path) and the same five paths as `underlying_visualiser.ipynb`
(`SimulationConfig(n_paths=5)`, same seed), built in memory with the NumPy backend. Cells:
1. the parameter table with the Feller ratio (copy from the underlying notebook);
2. per path, two stacked panels sharing the time axis: `v_t`, and the at-the-money quote (`j = 3`) of each of the 6
   maturities; the quotes must visibly follow the variance path;
3. surface snapshots on 3 dates (days 63, 252, 504): quote against `z` for each maturity, clean as lines, noisy as dots;
4. heat map date x strike of `quotes_clean` for the 0.25-year maturity, one panel per path, log colour scale;
5. noise: histogram of `log(quotes / quotes_clean)` with the N(0, sd^2) density on top; image of `noise_mask` for one
   path and one maturity (all True at the default; say so in the text);
6. accuracy: for the five paths, `max |default - (N=8192, L=96)|` per path in a table next to the Feller ratio;
7. PASS/FAIL lines: bounds, monotonicity in strike, mask/noise identities, CuPy equals NumPy (skipped if no CuPy);
8. the timing table of Step 10 (pasted numbers, with the date).
Check: `uv run jupyter nbconvert --to notebook --execute --inplace one_asset_model/dataset/dataset_v0/options_visualiser.ipynb` succeeds.

### Step 12. Documentation
Do not write `README.md` or `notes.tex` by hand; the pre-commit agents do it when the user commits. Only fix by hand
the wrong sentence in `one_asset_model/dataset/dataset_v0/notes.tex` that justifies "horizon >= longest maturity" by
"the payoff is a functional of the path" (delete it). Then give the user the list of changed files and a short
commit message as a `git commit -F - <<'EOF'` heredoc. The user commits.

## 4. Proposals (not built now; to discuss with Serey)
- **Valid-quote mask**: a second boolean array, True where a quote is usable (clean price above a floor such as 1e-6 of
  spot; later bid-ask or liquidity filters). Not needed for synthetic data, useful for real data. Related fact:
  relative noise on a quote of size 1e-7 is meaningless in absolute terms.
- Noise on implied volatility instead of price (market convention; needs a root-finder such as `scipy.optimize.brentq`).
- Underlying noise `S_obs = S exp(sd eps)` with the same `sd` (the next task).
- Option surfaces for the 10,000 ground-truth parameter rows (they have no simulated paths yet).
- Raise accuracy to `N = 4096, L = 64` (max error 1e-6) if the GPU timing allows; or narrow the prior so the Feller
  ratio cannot fall to 0.003, which is where all pricing error comes from.
- float32 storage to halve the 4 GB on disk.

## Verification (end to end)
1. `uv run pytest tests/one_asset_model/dataset_v0 -q` green.
2. `uv run python -m one_asset_model.dataset.dataset_v0.main` prints only `[PASS]` (26 checks).
3. The notebook executes top to bottom.
4. `data/options/` holds `quotes_clean.npy`, `quotes.npy`, `noise_mask.npy` of shape `(10000, 1, 567, 6, 7)` plus the
   small arrays and `config.json`; reloading `config.json` and rebuilding 4 paths reproduces the first 4 rows.
