# Proposal: option price paths for Bayesian inference in Heston

## 1. Context and problem statement

We study parameter recovery for stochastic-volatility models as an inverse
problem. For each synthetic "economy" we draw Heston parameters
θ = (v_0, κ, θ, ξ, ρ) from a prior, simulate the underlying with
Euler–Maruyama, and observe a panel of option prices along that path. The
inference task is p(θ | observed prices, observed spot). We compare

- a classical sampler (MCMC with the exact likelihood), and
- an amortised neural posterior trained by optimal-transport flow matching
  (OTFM),

on identical datasets, on accuracy of parameter recovery, calibration of
uncertainty, and compute cost. Target: 5 datasets × ~10k samples.

Current state of the repo (branch `main`):
- `one_asset_model/legacy/data_generation_underlying.py` — finished single-asset
  simulator: `make_prior_spec`, `sample_parameters`, `make_euler_grid`,
  `correlated_increments`, `und_and_var_step`, `euler_maruyama_sim`.
  Returns full `(S_t, v_t)` paths, shape `(n_samples, n_times)`.
- `one_asset_model/legacy/data_generation_options.py` — empty; first attempt deleted.
- `one_asset_model/legacy/otfm.py` — empty placeholder.

## 2. Core modelling decision: an option has no SDE

An option's price is a deterministic function of the state:

    C(t) = u(t, S_t, v_t; K, T, θ, r)

We never simulate the option. We simulate `(S_t, v_t)` once and evaluate
`u` along the path at every observation date. This has three consequences
that drive the whole design:

1. **Labels are noise-free and exact.** No nested Monte Carlo, no label
   variance for the posterior model to absorb.
2. **The pricer is differentiable in θ.** MCMC can use the exact Gaussian
   likelihood `prices_obs ~ N(u(·; θ), σ_obs²)`, making the MCMC-vs-OTFM
   comparison fair.
3. **Storage can be lazy.** The minimal sufficient record of a sample is
   `(θ, S_path, v_path)`. Every option panel is a deterministic function of
   that record and can be regenerated on demand (see §5).

## 3. Research we build on, and exactly what we take from each

### 3.1 Pricer (single asset) — primary
**Gao & Hyndman, "Convolution-FFT for option pricing in the Heston
model", arXiv:2512.05326.** https://arxiv.org/abs/2512.05326
- Take: Theorem 2.1, the branch-cut-free joint characteristic function
  (eq. 2.10–2.13), and the two-probability call formula via eq. 2.15.
- Do not take: the FFT/CFFT grid machinery. It prices many spots for one
  fixed state; we need one price per `(S_t, v_t, τ, K)` with the state
  changing every day. Direct Gauss–Legendre quadrature of eq. 2.15 is
  simpler and batches over `(samples × dates × contracts)` on a GPU.
- Validation data: their Table 4.1 (`S=100, r=0.03, v=0.1, ρ=−0.8, κ=3,
  θ=0.1, ξ=0.25, T=1, Λ=1`, so use `κ̄=3.25, θ̄=0.3/3.25`):
  `K=80,100,120 → 25.77840, 13.45893, 5.97889`.

Notation map (paper → ours): `σ→ξ`, `a=κθ`, `b₁=κ−ρξ`, `b₂=κ`,
`c₁=½`, `c₂=−½`, `q=0`, `Λ=0` (we simulate risk-neutral directly).

    γ   = sqrt(ξ²(p² − 2i c_i p) + (b_i − iξρp)²)
    λ   = b_i − iξρp
    ζ   = 2γ / (γ + λ + (γ − λ) e^{−γτ})
    ψ_i = exp( i p r τ + (γ+λ)/ξ² (1−ζ) v − (γ−λ)/ξ² a τ + (2a/ξ²) ln ζ )
    P_i = ½ + (1/π) ∫₀^∞ Re[ e^{i p x} ψ_i(p) / (i p) ] dp,   x = ln(S_t/K)
    C   = S_t P₁ − K e^{−rτ} P₂

**Why the stable form matters:** Albrecher, Mayer, Schoutens & Tistaert,
"The Little Heston Trap" (Wilmott 2007)
https://www.ma.imperial.ac.uk/~ajacquie/IC_Num_Methods/IC_Num_Methods_Docs/Literature/HestonTrap.pdf
and Lord & Kahl, "Complex logarithms in Heston-like models" (Math.
Finance 2010). The textbook Heston CF jumps branches at some `(v, τ, p)`;
over 10k samples × 750 dates we will hit one. Theorem 2.1 avoids it.

### 3.2 Lessons from the deleted first pricer attempt (keep!)
Result was: `K=100` exact to 5 d.p., `K=80/120` wrong, `ξ→0` check
wildly wrong. Two independent bugs, both diagnosable from that pattern:
1. **Missing `e^{ipx}` factor** in the integrand. The paper's ψ is the CF
   of the increment, i.e. evaluated at `x=0`. At the money `x=ln(S/K)=0`,
   so the omission is invisible exactly there and only there. Any
   "ATM matches, wings don't" result means this.
2. **`ξ→0` cannot be tested with `ξ=1e−4`.** The formula divides by `ξ²`;
   at `1e−8` the terms lose all precision. Use `ξ≈0.05` with a loose
   tolerance, or test the limit indirectly via put–call parity and a
   Monte Carlo cross-check from `euler_maruyama_sim`.
Also: the truncation `p_max` must be checked by doubling the node count
and confirming prices move by < 1e−8, not assumed from a heuristic.

### 3.3 Short maturities
As `τ→0` the decay rate `D = sqrt(1−ρ²)(v + κθτ)/ξ` shrinks and the
integrand oscillates faster. Contracts with days to expiry are the stress
case. At `τ=0` price as intrinsic `max(S−K,0)` directly. Check short-τ
prices against Black–Scholes with `σ²=v_t`, the correct limit.

### 3.4 Multi-asset pricing — what is and is not available
- **Per-asset Heston with correlated price Brownians (our chosen model).**
  Each asset's marginal is plain single-asset Heston regardless of the
  cross-asset correlation, so **per-asset vanilla surfaces are priced
  exactly by §3.1** with no new theory. Cross-asset payoffs (basket,
  min-call) have no closed-form joint CF and would need Monte Carlo.
- **Common-Heston (one shared variance).** The only Heston variant with a
  joint CF. Enables **COS-TT-CHF**, Arenstein & Kastoryano,
  arXiv:2608.17636 https://arxiv.org/abs/2608.17636 (App. D gives the
  model: `dX_i = (r − ½a_i²V)dt + a_i√V dW_i`, `dW_i = β_i dB + dR_i`,
  Toeplitz residual correlation). Rejected as primary: it forces all
  assets to share one volatility factor. Kept as a possible second
  experiment if exact basket/min-call surfaces become a requirement.
- Tensor-train parameter-dependence work for later Greeks/speed-ups:
  Sakurai, Miyamoto & Okubo arXiv:2507.08482 (the attached paper) and
  Sakurai, Takahashi & Miyamoto arXiv:2405.00701
  https://arxiv.org/abs/2405.00701; Glau, Kressner & Statti
  arXiv:1902.04367 https://arxiv.org/abs/1902.04367 (TT Chebyshev
  interpolation, Heston among tests). Not needed for the vanilla
  pipeline.

### 3.5 Simulation scheme
Full-truncation Euler (Lord, Koekkoek & van Dijk 2010, "A comparison of
biased simulation schemes for stochastic volatility models", Quant.
Finance). Already implemented. Upgrade path if discretisation bias shows
in the MC cross-check: Andersen (2008) quadratic-exponential scheme for
the variance. COS-TT-CHF App. D used 128 steps/year for its QMC
reference; we use 1008 (4 per trading day), well above that.

### 3.6 Inference side
- Flow matching: Lipman et al., arXiv:2210.02747
  https://arxiv.org/abs/2210.02747. OT-CFM (minibatch optimal transport
  coupling): Tong et al., arXiv:2302.00482 https://arxiv.org/abs/2302.00482.
- Simulation-based inference framing: Cranmer, Brehmer & Louppe,
  "The frontier of simulation-based inference", arXiv:1911.01429
  https://arxiv.org/abs/1911.01429.
- Closest prior art found: neural ratio estimation for rough Heston
  calibration (arXiv:2609.31570, https://papers.cool/arxiv/2609.31570)
  and a normalising-flow Heston tutorial
  (https://ybarmaz.github.io/blog/posts/2024-07-07-SDE-model-calibration-through-NPE.html).
  No published OTFM-on-Heston-surfaces work was found: that gap is the
  contribution.
- MCMC baseline: NUTS on the exact likelihood, using the differentiable
  torch pricer (numpyro or pyro). Same prior, same observation noise.

## 4. Representing option price paths

Two equivalent "views" of the same information. Both are derived from
`(θ, S_path, v_path)` by the deterministic pricer; neither needs new
randomness.

### 4.1 Surface panel (primary, what the models consume)
Every observation date `t` (daily), price a **fixed relative grid** of
freshly issued contracts: maturities `τ ∈ MATURITIES` (6) × standardised
moneyness `z ∈ Z_GRID` (7), with strike `K = S_t exp(z σ_ref √τ)`. This is
exactly "new contracts released every day at standard terms".

    surface[s, t, m, j] = u(t, S_t, v_t; K_{t,m,j}, τ_m, θ_s)

Fixed shape `(n_samples, n_obs, 6, 7)`. Fixed-size input for OTFM; every
date carries the same 42 features plus `S_t`.

Store **normalised prices** `C / S_t` (or equivalently prices with
`S_0 = 1`); optionally also Black–Scholes implied vols computed offline.
Keep raw `(S_t, K, τ)` so either can be reconstructed.

### 4.2 Contract panel (secondary, for "a specific option's path")
A flat contract table shared by all samples: `issue_idx`, `expiry_idx`,
`z_offset`, each `(n_contracts,)`. Strike fixed at issue from that
sample's spot. For date `t`, `live = issue ≤ t ≤ expiry`,
`τ = (expiry_idx − t_idx)·dt`; price only where live, NaN elsewhere.
Shape `(n_samples, n_contracts, n_obs)`, ragged by construction. Used for
plots, sufficiency experiments ("how much does tracking contracts to
expiry add over daily surfaces?"), and for the MCMC likelihood if we want
contract-level observations. Generated on demand, not stored by default.

### 4.3 What the inference model sees
Observed: `S_t` at observation dates and the surface panel (plus noise).
Latent: `v_t`. Stored but never fed to the model, since it is unobservable
in practice. Parameters `θ` are the target.

## 5. Storage

Principle: **store the sufficient record, cache the rest.**

| Object | Shape | dtype | 10k samples | Stored? |
|---|---|---|---|---|
| `parameters` | `(n, 5)` | f64 | 0.4 MB | yes |
| `S_path` (daily) | `(n, n_obs=756)` | f32 | 30 MB | yes |
| `v_path` (daily) | `(n, 756)` | f32 | 30 MB | yes |
| full Euler path | `(n, 3025)` | f64 | 240 MB each | no (regenerable from seed) |
| surface panel | `(n, 756, 6, 7)` | f32 | 1.27 GB | yes, as training cache |
| contract panel (300) | `(n, 300, 756)` | f32 | 9 GB | no, on demand |

- Observation dates: every `STEPS_PER_DAY`=4th Euler step → 252/year.
  Horizon 3 years → 756 dates (+1 for `t=0`).
- Format: one directory per dataset with `parameters.npy`, `S_daily.npy`,
  `v_daily.npy`, `surface.npy` (f32), `contracts.npz`, `meta.json`
  (seed, grid, prior ranges, noise level, git commit, schema version).
  `np.load(..., mmap_mode="r")` gives lazy row access for dataloaders. If
  datasets grow past memory, switch to `zarr` with chunks along samples;
  same layout, no code change above the I/O layer.
- Reproducibility: `seed` + `meta.json` regenerate the full Euler path and
  all panels exactly. Store the simulator's git commit hash in meta.
- Precision: simulate and price in f64; store panels in f32.

## 6. Build order

### Step A — `one_asset_model/legacy/data_generation_options.py` (pricer) **← next**
1. `heston_psi(p, v, tau, θ, r, which)` — Theorem 2.1 kernel, complex128,
   broadcasting over a trailing quadrature axis.
2. `heston_probability(x, v, tau, θ, r, which)` — eq. 2.15 **including
   `e^{ipx}`**, Gauss–Legendre on `[0, p_max]`, `p_max` from decay rate
   with floor; node count a module constant.
3. `heston_call(S, v, tau, K, θ, r)` — `S P₁ − K e^{−rτ} P₂`; `tau≤0` →
   intrinsic; puts by parity.
4. numpy first (matches the simulator); torch port of the same three
   functions once correct, for GPU batching and autograd in MCMC.
5. Tests, `tests/test_heston_pricer.py`: Table 4.1 to 1e−4; put–call
   parity; monotone decreasing in `K`; convergence under node doubling;
   MC cross-check at `t=0` against `euler_maruyama_sim` with 2^16 paths
   from one parameter row (within 3 standard errors); short-τ vs
   Black–Scholes with `σ²=v`; `ξ=0.05` vs Black–Scholes loose tolerance.

### Step B — `methods/contracts.py` + `one_asset_model/legacy/dataset.py`
- `make_surface_grid(S_t, maturities, z_grid, sigma_ref)` → strikes per
  date (reuses `make_strike_grid`'s formula with the path's spot).
- `price_surface_panel(S_daily, v_daily, θ, ...)` → `(n, n_obs, 6, 7)`.
- `make_contract_table(...)`, `price_contract_panel(...)` (on demand).
- `generate_dataset(config, seed)` → writes the directory in §5.
- `add_observation_noise(panel, level, rng)` as a separate step so the
  same clean panel serves several noise levels.

### Step C — multi-asset in `data_generation_underlying.py`
- `parameters` → `(n_samples, d, 5)`; add `sample_correlation(d, regime,
  rng)` returning `(n_samples, d, d)` with regimes `constant`, `noisy`,
  `random` (as in arXiv:2507.08482 §5.2; random via LKJ/onion so it is
  PSD; reorder assets so strongly correlated pairs are adjacent).
- `correlated_increments`: draw `d` i.i.d. normals per sample, multiply
  by the Cholesky factor `L` of the asset correlation for price shocks;
  each asset's variance shock = `ρ_i · (own price shock) + sqrt(1−ρ_i²)·ε_i`
  with an independent `ε_i`. Shapes `(n_samples, d)`.
- `und_and_var_step`: unchanged, broadcasts over the extra axis.
- Surface panel becomes `(n, d, n_obs, 6, 7)`; priced per asset by Step A.
- The 5 datasets: proposed axis is correlation regime × asset count,
  with observation-noise level handled by Step B's noise function so one
  clean panel yields several noisy variants.

### Step D — `one_asset_model/legacy/otfm.py` and MCMC baseline
Out of scope for this plan beyond interfaces: both consume
`(surface, S_daily) → θ`, read from the §5 directory.

## 7. Verification
1. `uv run python -m one_asset_model.legacy.data_generation_underlying` smoke test passes
   (already does).
2. `uv run pytest tests/test_heston_pricer.py` — all Step A checks.
3. One sample through Step B: plot `C/S` for an ATM 1-year contract along
   its contract path; it must converge to `max(S_T−K,0)/S_T` at expiry
   and never go negative or exceed `S_t`.
4. Dataset directory for `n=100`, reload with `mmap_mode="r"`, confirm
   shapes in §5 and that regenerating from `meta.json` reproduces
   `surface.npy` bit-for-bit.
5. Tag `v0.2.0` after Step B; `v0.3.0` after Step C.
