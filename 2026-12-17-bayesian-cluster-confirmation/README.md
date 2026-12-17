# Bayesian Cluster Confirmation

HTML slides on confirming SZ clusters with a Bayesian model of their galaxies.

View online: https://tombo367.github.io/talks/2026-12-17-bayesian-cluster-confirmation/

| Theme | Link |
|---|---|
| Dark (default) | https://tombo367.github.io/talks/2026-12-17-bayesian-cluster-confirmation/?theme=dark |
| Light | https://tombo367.github.io/talks/2026-12-17-bayesian-cluster-confirmation/?theme=light |

| Key | Action |
|---|---|
| Space, right arrow, click | next slide |
| Left arrow, click on the left third | back |
| T | switch between dark and light |
| F | full screen |

The MCMF and Bayesian model equations run over several slides with the same number, each circling one term and showing its plot. `#5.2` in the address opens slide 5 with term 2 circled. Everything the slides need is in this folder, so they also work offline.

## Figures

`scripts/make_figures.py` draws every figure twice, into `figures/dark` and `figures/light`, with the matching background. It reads the fits and catalogues of the `cluster_confirmation` repository and writes nothing there.

    python scripts/extract_galaxies.py CACHE_DIR      # once, slow: reads the large galaxy tables
    python scripts/make_figures.py CACHE_DIR          # or add figure names to redraw only those

The results come from the three-colour run `rs_model_bayes_z_mcmf_z1p2` (`POSTERIOR` in `make_figures.py`).

## Credits

Sources are cited on each slide and listed on the last one. Images: Legacy Surveys / D. Lang (Perimeter Institute). ACT + Planck y-map and ACT DR5 search area: NASA LAMBDA. `vendor/` holds KaTeX (MIT licence) and the Inter typeface (SIL Open Font License).
