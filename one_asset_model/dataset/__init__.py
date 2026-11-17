"""Synthetic Heston dataset package (one asset).

Pipeline: config -> prior draws -> simulated (S_t, v_t) paths, plus the option strike grid.

Modules:
    config       - frozen dataclasses describing a run (prior, time grid, market, option grid).
    prior        - truncated Gaussian prior over (v_0, kappa, theta, xi, rho).
    simulation   - full-truncation Euler simulation of the Heston model.
    strike_grid  - strikes on a (maturity x standardised moneyness) grid.
    main         - `generate(cfg)` end-to-end pipeline and a smoke test.

The package has no re-exports; import from the submodules directly.
"""
