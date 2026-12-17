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

Sources are cited on each slide, with the full references below. The Legacy Surveys consist of DECaLS, BASS and MzLS (legacysurvey.org/acknowledgment). Software: Matplotlib, healpy, Astropy. Images: Legacy Surveys / D. Lang (Perimeter Institute). ACT + Planck y-map and ACT DR5 search area: NASA LAMBDA. `vendor/` holds KaTeX (MIT licence) and the Inter typeface (SIL Open Font License).

### References

- Bartelmann 1996, A&A 313, 697
- Bleem et al. 2015, ApJS 216, 27 (SPT-SZ)
- Bocquet et al. 2019, ApJ 878, 55 (SPT-SZ)
- Conroy, Gunn & White 2009, ApJ 699, 486 (FSPS)
- Coulton et al. 2024, PRD 109, 063530 (ACT + Planck y-map)
- Dey et al. 2019, AJ 157, 168 (Legacy Surveys)
- Hilton et al. 2021, ApJS 253, 3 (ACT DR5 clusters)
- Hoffman & Gelman 2014, JMLR 15, 1593 (NUTS)
- Klein et al. 2018, MNRAS 474, 3324 (MCMF)
- Klein et al. 2019, MNRAS 488, 739 (MCMF)
- Klein, Mohr & Davies 2024, A&A 690, A322 (ACT DR5 MCMF)
- Lang 2014, AJ 147, 108 (unWISE)
- Lang, Hogg & Schlegel 2016, AJ 151, 36 (WISE forced photometry)
- Navarro, Frenk & White 1997, ApJ 490, 493
- Phan, Pradhan & Jankowiak 2019, arXiv:1912.11554 (NumPyro)
- Piffaretti et al. 2011, A&A 534, A109 (MCXC)
- Rykoff et al. 2014, ApJ 785, 104 (redMaPPer)
- Sadibekova et al. 2024, A&A 688, A187 (MCXC-II)
- Schechter 1976, ApJ 203, 297
- Wright et al. 2010, AJ 140, 1868 (WISE)
