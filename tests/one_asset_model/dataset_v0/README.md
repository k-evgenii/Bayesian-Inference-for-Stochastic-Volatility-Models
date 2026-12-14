# tests/one_asset_model/dataset_v0

Unit tests of the option layer of `one_asset_model/dataset/dataset_v0/` (Heston characteristic function, COS pricer, option surfaces, quote noise). They are finer and heavier than the smoke test `uv run python -m one_asset_model.dataset.dataset_v0.main`. The underlying part of the dataset (prior, paths, ground truth, linear debug) has no pytest suite; the smoke test covers it.

## Contents

| Entry | Description |
|---|---|
| `test_options.py` | The pytest module: 10 test functions (11 cases, since the benchmark is parametrised over two maturities), listed below. |
| `notes.tex` | Maths of the checks: the identities and independent computations each test must reproduce, with tolerances. Compile locally to `notes.pdf` (git-ignored build product). |

## Key functions and classes

Tests in `test_options.py` (helpers `_k` and `_lewis_call` are not tests):

| Test | What it checks |
|---|---|
| `test_cf_basic` | `phi(0) = 1` and `phi(-i) = exp(mu tau)` (martingale) at one parameter set with non-zero drift, tolerance 1e-14 / 1e-12. |
| `test_cumulants_match_cf` | `log_return_cumulants` equals central finite differences of `log phi` (step `h = 1e-3`) at every maturity for 200 prior draws; relative tolerance 1e-4. |
| `test_payoff_coefficients` | `put_coefficients` `U_k` equals SciPy quadrature of the defining integrals (`k = 0, 1, 7, 50`), tolerance 1e-10. |
| `test_paper_benchmark` | Fang & Oosterlee eq. (53) Heston put at `T = 1` (5.785155450) and `T = 10` (22.318945791) at the default `N`, `L`, error < 1e-6. |
| `test_against_scipy_quadrature` | COS puts vs an independent Lewis-formula call by SciPy `quad` (via put-call parity): 20 prior draws × 3 maturities × 3 z values, max error < 1e-4. |
| `test_convergence_on_corners` | Default `(N, L)` vs `(8192, 96)` on the 32 ground-truth corners and `v_0 = mult · theta` for `mult` in 0, 0.25, 1, 4; max difference < 1e-4. |
| `test_surface_sanity` | `price_surfaces` on 2 paths, a surface every 63 days: shape `(2, 1, 9, 6, 7)`, finite, in `[0, 1]`, puts rise and calls fall with strike (1e-12 slack). |
| `test_noise` | On 10⁶ synthetic quotes: default mask all True; `log(noisy/clean)` mean within 3 SE of 0 and std within 1% of `sd`; `noisy_fraction = 0.5` leaves unmasked quotes exactly equal; `sd = 0` is the identity. |
| `test_noise_chunk_independent` | Noise drawn in chunks of 2 or 5 paths gives identical arrays (what lets `build_options.build` chunk). |
| `test_cupy_matches_numpy` | CuPy and NumPy backends agree to 1e-12 on 3 paths; skipped (`importorskip`) without CuPy. |

## Constants and defaults

| Constant | Value | Meaning |
|---|---|---|
| Paper benchmark parameters | `v_0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711`, `r = q = 0`, `S = K = 100` | Fang & Oosterlee test case; references 5.785155450 (`T=1`), 22.318945791 (`T=10`). |
| High-accuracy reference | `N = 8192`, `L = 96` | What the default COS settings (`N = 2048`, `L = 48`) are compared with. |
| Accuracy tolerances | benchmark 1e-6; Lewis quadrature 1e-4; convergence 1e-4; CuPy vs NumPy 1e-12; monotonicity 1e-12 | Units of spot (prices are per unit spot). |
| Seeds | `default_rng(0)` cumulants, `(1)` Lewis check, `(3, 4, 5)` noise, `(6, 7, 8)` chunk test | Fixed so the tests are deterministic. |
| Surface test config | `n_paths` 2 (3 for CuPy), `ObservationConfig(every_days=63)` | 9 surfaces per path, 6 maturities, 7 z values. |

## Design decisions
- **Three independent references for the pricer:** a published benchmark, a different integral formula (Lewis, by SciPy quadrature) and a very accurate run of the same code. Agreement with all three is the evidence of correctness.
- **Worst-case parameters:** the convergence test uses the 32 prior corners, where the Feller ratio is smallest and COS is least accurate, and several `v_0` levels.
- **Noise tests check identities, not samples only:** exact equality where the mask is False, chunk independence, `sd = 0` identity; the statistical checks have tolerances set from standard errors.
- **CuPy is optional:** the GPU test is skipped when CuPy is missing, so the suite runs on any machine. The NumPy pricer is the reference the GPU copy is compared with.

## How it fits
- Imports from `one_asset_model.dataset.dataset_v0`: `config`, `cos_method`, `ground_truth`, `heston_cf`, `main.generate`, `option_noise`, `option_surfaces`, `prior`; `cos_method_cupy` through `price_surfaces(backend="cupy")`. Also needs `scipy`.
- Mirrors `one_asset_model/dataset/dataset_v0/`; nothing imports from here.

## Usage
```
uv run pytest tests/one_asset_model/dataset_v0 -q
```

## Maths
See [`notes.tex`](notes.tex).
