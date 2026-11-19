"""MCMC samplers for the Heston parameter posterior.

Pipeline: config -> target log posterior -> DRAM chain -> summaries.

Modules:
    config   - frozen `DRAMConfig` (chain length, burn-in, adaptation, delayed rejection).
    dram     - the Delayed Rejection Adaptive Metropolis algorithm; target-agnostic.
    targets  - log posteriors the sampler can be pointed at (linear debug problem for now).
    main     - `run_linear_debug` application and a smoke test with a known-answer check.

The package has no re-exports; import from the submodules directly.
"""
