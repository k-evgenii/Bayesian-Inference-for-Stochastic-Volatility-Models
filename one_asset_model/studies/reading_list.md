# Reading list: option pricing, observation noise, filtering and flow matching

Agreed design (to be implemented next):
- Observations = **exact log-returns + option quotes with noise** on implied volatility (proposed s = 0.02).
  Exact prices would reveal v_t and remove the filtering problem.
- Clean option price from the **Heston (1993) formula in the Albrecher et al. (2007) form**, used both for the data and
  for the MCMC likelihood (same pricing function g, fair comparison). The Monte Carlo pricer is kept only as a validation check.
- MCMC baseline = particle marginal Metropolis–Hastings (particle filter for the hidden v_t); OTFM = flow matching
  conditioned on the data (likelihood-free).

Reading order: B3 → A1 (sections 1–2) → B4 → C6 → A2 → C7 → D8 → D9 → E11 → E12–14.

## A. Model and simulation
1. **Heston (1993)**, *A Closed-Form Solution for Options with Stochastic Volatility…*, RFS 6(2) 327–343.
   https://doi.org/10.1093/rfs/6.2.327. Read: §1 (model), §2 (pricing solution, characteristic function).
2. **Lord, Koekkoek & van Dijk (2010)**, *A comparison of biased simulation schemes for stochastic volatility models*,
   Quant. Finance 10(2) 177–194. https://doi.org/10.1080/14697680802392496. Read: introduction, the fixing schemes
   (full truncation = our `full_truncation_step`), conclusions.

## B. Option pricer
3. **Gatheral (2006)**, *The Volatility Surface*, Wiley. https://doi.org/10.1002/9781119202073.
   Read: ch. 1–3 (implied volatility, derivation of the Heston solution). The source to explain from.
4. **Albrecher, Mayer, Schoutens & Tistaert (2007)**, *The Little Heston Trap*, Wilmott Magazine, 83–92.
   https://perswww.kuleuven.be/~u0009713/HestonTrap.pdf. Read: all (the numerically stable characteristic function).
5. **Fang & Oosterlee (2008)**, *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions*,
   SIAM J. Sci. Comput. 31(2) 826–848. https://doi.org/10.1137/080718061. Read: Heston numerical results only
   (benchmark price for tests; value to be confirmed against the paper).

## C. Observation noise and implied volatility
6. **Hull**, *Options, Futures, and Other Derivatives* (any recent edition). Read: Black–Scholes–Merton chapter
   (implied volatility section) and the volatility-smiles chapter.
7. **Eraker (2004)**, *Do Stock Prices and Volatility Jump? Reconciling Evidence from Spot and Option Prices*,
   J. Finance 59(3) 1367–1403. https://doi.org/10.1111/j.1540-6261.2004.00666.x. Read: introduction, model, how option
   prices with measurement error enter the likelihood. Precedent for our observation design.

## D. MCMC with a hidden variance
8. **Doucet & Johansen (2009)**, *A Tutorial on Particle Filtering and Smoothing: Fifteen Years Later*.
   https://www.stats.ox.ac.uk/~doucet/doucet_johansen_tutorialPF2011.pdf. Read: §1–4 and the likelihood estimate.
9. **Andrieu, Doucet & Holenstein (2010)**, *Particle Markov Chain Monte Carlo Methods*, JRSS B 72(3) 269–342.
   https://doi.org/10.1111/j.1467-9868.2009.00736.x. Read: §1, §2.1–2.4 (PMMH), first example.
10. **Jacquier, Polson & Rossi (1994)**, *Bayesian Analysis of Stochastic Volatility Models*, JBES 12(4) 371–389.
    https://doi.org/10.1080/07350015.1994.10524553. Optional background.

## E. Flow matching for inference
11. **Cranmer, Brehmer & Louppe (2020)**, *The Frontier of Simulation-Based Inference*, PNAS 117(48).
    https://doi.org/10.1073/pnas.1912789117. Read: all (short).
12. **Lipman et al. (2023)**, *Flow Matching for Generative Modeling*, ICLR. https://arxiv.org/abs/2210.02747. Read: §1–4.
13. **Tong et al. (2024)**, *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport*, TMLR.
    https://arxiv.org/abs/2302.00482. Read: §1–3.
14. **Wildberger et al. (2023)**, *Flow Matching for Scalable Simulation-Based Inference*, NeurIPS.
    https://arxiv.org/abs/2305.17161. Read: §1–3, calibration experiments.

## F. MCMC sampler: DRAM (first sampler built)
15. **Haario, Laine, Mira & Saksman (2006)**, *DRAM: Efficient adaptive MCMC*, Statistics and Computing 16, 339-354.
    https://doi.org/10.1007/s11222-006-9438-0. Read: §1-3. The reference we implement.
16. **Tierney & Mira (1999)**, *Some adaptive Monte Carlo methods for Bayesian inference*, Statistics in Medicine 18, 2507-2515.
    Delayed rejection. Read: the delayed-rejection section.
17. **Mira (2001)**, *On Metropolis-Hastings algorithms with delayed rejection*, Metron 59, 231-241.
    Why delayed rejection never increases asymptotic variance (Peskun ordering).
18. **Haario, Saksman & Tamminen (2001)**, *An adaptive Metropolis algorithm*, Bernoulli 7(2), 223-242.
    https://doi.org/10.2307/3318737. Adaptive covariance and ergodicity. Read: §1-3.
19. **Wang et al. (2020)**, *Structural damage detection based on variational Bayesian inference and delayed rejection adaptive Metropolis*,
    Structural Health Monitoring 20(4). PDF in this folder. Application only; its printed general Metropolis-Hastings ratio has the proposal densities inverted and
    its delayed-rejection step 6 writes "rejection ratio xi_2" for 1 - xi_2, so do not take formulas from it.
20. **Flegal, Haran & Jones (2008)**, *Markov chain Monte Carlo: can we trust the third significant figure?*, Statistical Science 23(2), 250-260.
    Batch-means effective sample size.

DRAM is the first sampler built, on the linear debug problem. Particle marginal Metropolis-Hastings (section D) remains the planned baseline once the particle filter exists.

Untracked local PDFs in this folder (`2507.08482v1.pdf`, `Flow_matching.pdf`) are not yet reviewed.
