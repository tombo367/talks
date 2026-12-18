"""All figures of the talk, once for the dark and once for the light theme.

usage: python make_figures.py CACHE_DIR [figure ...]

CACHE_DIR holds the two files of extract_galaxies.py and the downloads (fetched if missing).
Run with the cluster_confirmation environment. Only reads from that repository."""
import sys
import urllib.request
from pathlib import Path

import healpy as hp
import joblib
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Circle
from scipy.interpolate import BSpline, CubicSpline, interp1d
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.stats import norm

sys.dont_write_bytecode = True
import cluster_confirmation as cc
from cluster_confirmation.projectedNFW import projectedNFW, sigma_shape
from cluster_confirmation.richness import completeness

REPO = Path("/scratch/scratch-tborrett/cluster_confirmation/cluster_confirmation")
MODELS, DATA = REPO / "models", REPO / "data"
POSTERIOR = MODELS / "rs_model_bayes_z_mcmf_z1p2" / "posterior.npz"      # three-colour run, worst R-hat 1.10
INPUTS = DATA / "results/red_sequence_bayes/inputs_z_mcmf_z1p2.npz"
RICHNESS_RS = MODELS / "rs_model_custom"                                  # used by the lambda(z) pipeline
JOINT_RS = MODELS / "rs_model_custom_v2_joint/n20"         # g-r, r-z and z-W1 fitted together, full covariance
FIGURES = Path(__file__).resolve().parents[1] / "figures"
CACHE = Path(sys.argv[1])
CLUSTER, RA0, DEC0, Z_SPEC = "ACT-CL J0259.0-0659", 44.77, -6.991, 0.4208
COLOURS = ("g-r", "r-z", "z-w1")
ACT_MASK_URL = "https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr5/DR5_cluster-search-area-mask_v1.0.fits"
CUTOUT_URL = "https://www.legacysurvey.org/viewer/cutout.jpg?ra={}&dec={}&layer=ls-dr10&pixscale=0.5&size=1000"

# three categorical hues that stay distinct under colour-blindness in every pairing, stepped per theme
THEMES = {
    "dark": dict(bg="#000000", ink="#e8e8e8", mute="#9a9a9a", faint="#333333",
                 violet="#9887ef", pink="#e24d8b", gold="#d28e05",
                 seq=["#000000", "#231a52", "#4a36a8", "#8f7bf0", "#c3b8fb", "#f3f0ff"],
                 heat=["#000000", "#2a1650", "#7a2a86", "#e24d8b", "#f5a86a", "#fff3d6"]),
    "light": dict(bg="#ffffff", ink="#1b1e24", mute="#5d6472", faint="#d9dce2",
                  violet="#6a4ce2", pink="#e5559a", gold="#c98a00",
                  seq=["#ffffff", "#e2dcfb", "#b1a2f2", "#6a4ce2", "#3d2796", "#1d1150"],
                  heat=["#ffffff", "#fde4d0", "#f6a3b4", "#d84a93", "#6f2a8c", "#25104a"]),
}
C = {}


def style(theme):
    C.clear()
    C.update(THEMES[theme])
    C["seq"] = LinearSegmentedColormap.from_list("seq", C["seq"])
    C["heat"] = LinearSegmentedColormap.from_list("heat", C["heat"])
    C["div"] = LinearSegmentedColormap.from_list("div", [C["pink"], C["bg"], C["violet"]])
    plt.rcParams.update({
        "font.family": "Inter", "font.size": 17, "mathtext.fontset": "stixsans",
        "axes.labelsize": 19, "axes.titlesize": 18, "xtick.labelsize": 16, "ytick.labelsize": 16,
        "legend.fontsize": 16, "legend.frameon": False, "legend.labelcolor": C["ink"],
        "figure.facecolor": C["bg"], "axes.facecolor": C["bg"], "savefig.facecolor": C["bg"],
        "text.color": C["ink"], "axes.labelcolor": C["ink"], "axes.titlecolor": C["ink"],
        "axes.edgecolor": C["mute"], "xtick.color": C["mute"], "ytick.color": C["mute"],
        "xtick.labelcolor": C["ink"], "ytick.labelcolor": C["ink"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.1,
        "lines.linewidth": 2.6, "lines.solid_capstyle": "round", "figure.constrained_layout.use": True,
        "figure.dpi": 100, "savefig.dpi": 200, "svg.fonttype": "path", "svg.hashsalt": "talk"})


def download(url, name):
    path = CACHE / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def load_spline(directory, name, colour):
    d = np.load(directory / f"rs_model_{name}_{colour}.npz")
    return BSpline(d["t"], d["c"], int(d["k"])), d


def mstar_fsps():
    m = np.load(MODELS / "rs_model_custom/mstar_fsps.npz")
    return interp1d(m["redshift"], m["z"])


def example():
    g = dict(np.load(CACHE / "example_cluster.npz"))
    for c in COLOURS:
        b, r = c.split("-")
        g[c], g[f"err_{c}"] = g[f"mag_{b}"] - g[f"mag_{r}"], np.hypot(g[f"magerr_{b}"], g[f"magerr_{r}"])
    ok = np.all([np.isfinite(g[k]) for k in ("mag_g", "mag_r", "mag_z", "mag_w1", "magerr_g", "magerr_w1")], axis=0)
    g = {k: v[ok] for k, v in g.items()}
    inputs = np.load(INPUTS)
    j = np.flatnonzero(inputs["cluster_id"] == CLUSTER)[0]
    return g, {k: float(inputs[k][j]) for k in ("theta500_deg", "depth", "f_in")}


def posterior():
    p = np.load(POSTERIOR)
    return p, np.flatnonzero(p["free_cluster_id"] == CLUSTER)[0]


def curves_of(name):
    t = Table.read(DATA / "results/mcmf_template_peaks.ecsv")
    cv = np.load(DATA / "results/mcmf_template_peaks_curves.npz")
    i = np.flatnonzero(np.char.strip(np.asarray(t["cluster_id"]).astype(str)) == name)[0]
    return t[i], cv["z"], cv["richness_all"][i], cv["richness_err"][i]


# ---------- 1: why confirm ----------
def why_sz():
    half = 1000 * 0.5 / 120
    with fits.open(DATA / "act/ilc_actplanck_ymap.fits", memmap=True) as h:
        w = WCS(h[0].header)
        off = np.linspace(-half, half, 400) / 60
        x, y = np.meshgrid(off[::-1], off)
        px, py = w.all_world2pix(RA0 + x / np.cos(np.radians(DEC0)), DEC0 + y, 0)
        x0, y0 = int(px.min()) - 5, int(py.min()) - 5
        cut = np.array(h[0].data[y0:int(py.max()) + 6, x0:int(px.max()) + 6], dtype=float)
        y_map = 1e6 * map_coordinates(cut, [py - y0, px - x0], order=3)
    fig = plt.figure(figsize=(4.4, 4.4), layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    im = ax.imshow(y_map, origin="lower", cmap=C["heat"], extent=[half, -half, -half, half], vmin=0)
    ax.axis("off")
    cax = fig.add_axes([0.07, 0.085, 0.42, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cax.set_title(r"Compton $y \times 10^{6}$", fontsize=14, pad=6, loc="left")
    cb.ax.tick_params(labelsize=13)
    cb.outline.set_edgecolor(C["mute"])
    return fig


def why_optical():
    img = plt.imread(download(CUTOUT_URL.format(RA0, DEC0), "optical.jpg"), format="jpeg")
    fig = plt.figure(figsize=(4.4, 4.4), layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")
    ax.plot([60, 60 + 240], [940, 940], color="w", lw=2.5)
    ax.text(180, 922, "2 arcmin", color="w", ha="center", va="bottom", fontsize=14)
    return fig


def why_pz():
    p, k = posterior()
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.hist(p["z_free"][:, k], bins=np.arange(0.33, 0.48, 0.004), density=True, color=C["violet"], alpha=0.85,
            rwidth=0.9)
    ax.axvline(Z_SPEC, color=C["pink"], ls="--")
    top = ax.get_ylim()[1]
    ax.set_ylim(0, 1.22 * top)
    ax.text(Z_SPEC + 0.003, 1.2 * top, r"$z_{\rm spec}$", va="top", fontsize=19)
    ax.set(xlabel="redshift $z$", ylabel="$p(z)$", yticks=[], xlim=(0.34, 0.47))
    return fig


# ---------- 2: survey areas ----------
def survey_areas():
    nside = 128
    npix = hp.nside2npix(nside)
    legacy = np.zeros(npix)
    area = 0.0
    for part in ("south", "north"):
        b = Table.read(DATA / f"legacy_dr11/bricks/{part}/survey-bricks-dr11-{part}.fits.gz")
        b = b[(b["nexp_g"] > 0) & (b["nexp_r"] > 0) & (b["nexp_z"] > 0)]
        area += float(np.sum(b["area"][b["survey_primary"]]))
        legacy[hp.ang2pix(nside, np.asarray(b["ra"]), np.asarray(b["dec"]), lonlat=True)] = 1
    print(f"Legacy Surveys DR11 with g, r and z: {area:.0f} deg^2")
    legacy = hp.smoothing(legacy, fwhm=np.radians(1.2))

    with fits.open(download(ACT_MASK_URL, "act_mask.fits")) as h:
        mask, w = np.asarray(h[1].data), WCS(h[1].header)

    # grid in displayed longitude: RA increases to the left, with RA = 0 at the centre
    lon, lat = np.linspace(-179.9, 179.9, 1440), np.linspace(-89.9, 89.9, 720)
    LON, LAT = np.meshgrid(lon, lat)
    ra = (-LON) % 360
    on_grid = lambda m: hp.get_interp_val(m, ra, LAT, lonlat=True)
    px, py = w.all_world2pix(ra.ravel(), LAT.ravel(), 0)
    px, py = np.round(px).astype(int) % mask.shape[1], np.round(py).astype(int)
    inside = (py >= 0) & (py < mask.shape[0])
    act = np.zeros(LON.size)
    act[inside] = mask[py[inside], px[inside]] > 0
    act_map = np.zeros(npix)
    hits = np.bincount(hp.ang2pix(nside, ra.ravel(), LAT.ravel(), lonlat=True), weights=act, minlength=npix)
    seen = np.bincount(hp.ang2pix(nside, ra.ravel(), LAT.ravel(), lonlat=True), minlength=npix)
    act_map = hp.smoothing(hits / np.maximum(seen, 1), fwhm=np.radians(1.8))
    r180 = (ra + 180) % 360 - 180
    spt = ((r180 > -60) & (r180 < 105) & (LAT > -65) & (LAT < -40)).astype(float)

    fig = plt.figure(figsize=(9.6, 5.9))
    ax = fig.add_subplot(projection="mollweide")
    X, Y = np.radians(LON), np.radians(LAT)
    ax.set_facecolor(mpl.colors.to_rgba(C["mute"], 0.16))
    ax.contourf(X, Y, on_grid(legacy), levels=[0.5, 2], colors=[C["violet"]], alpha=0.5).set_rasterized(True)
    ax.contour(X, Y, on_grid(act_map), levels=[0.5], colors=[C["pink"]], linewidths=2.4).set_rasterized(True)
    ax.contour(X, Y, spt, levels=[0.5], colors=[C["gold"]], linewidths=2.8, linestyles="--").set_rasterized(True)
    m = Table.read(DATA / "raw/mcxcii.fit")
    ax.scatter(np.radians(-((cc.as_float(m["RAJ2000"]) + 180) % 360 - 180)), np.radians(cc.as_float(m["DEJ2000"])),
               s=4, color=C["ink"], lw=0, alpha=0.75)
    ax.grid(color=C["mute"], alpha=0.3, lw=0.7)
    ax.set_xticks(np.radians([-120, -60, 0, 60, 120]))
    ax.set_xticklabels([])
    ax.set_yticks(np.radians([-60, -30, 0, 30, 60]))
    ax.tick_params(axis="y", labelsize=13)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(C["mute"])
    h = [mpl.patches.Patch(fc=mpl.colors.to_rgba(C["mute"], 0.28), ec=C["mute"], label="WISE (all sky)"),
         mpl.patches.Patch(fc=mpl.colors.to_rgba(C["violet"], 0.55), label="Legacy Surveys DR11"),
         plt.Line2D([], [], color=C["pink"], label="ACT DR5"),
         plt.Line2D([], [], color=C["gold"], ls="--", label="SPT-SZ"),
         plt.Line2D([], [], color=C["ink"], marker="o", ms=4, ls="", label="MCXC-II clusters")]
    fig.legend(handles=h, loc="outside lower center", ncols=3, fontsize=15, handlelength=1.4, columnspacing=1.8)
    return fig


# ---------- 3, 4: red sequence ----------
RS_Z = (0.3, 0.5, 0.7)
RS_HALF = 0.015


def red_sequence_histograms():
    cat = np.load(CACHE / "calibration.npz")
    cat = {k: cat[k] for k in cat.files}
    a_s, b_s, sig_s = (load_spline(JOINT_RS, n, "r-z")[0] for n in ("a", "b", "sig"))
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.5), height_ratios=(1.25, 1))
    dm_e, c_e, r_e = np.arange(-3, 2.01, 0.25), np.arange(0, 2.61, 0.065), np.arange(-0.8, 0.81, 0.05)
    for k, z in enumerate(RS_Z):
        s = (np.abs(cat["z"] - z) < RS_HALF) & np.isfinite(cat["r-z"]) & np.isfinite(cat["err_r-z"])
        dm, c, bkg = cat["dm"][s], cat["r-z"][s], cat["bkg"][s]
        # shift each cluster's galaxies to the panel redshift along the model, by at most 0.015 in z
        c = c - (a_s(cat["z"][s]) - a_s(z))
        wt = np.where(bkg, -cat["ratio"][s], 1.0)
        n_cl = len(np.unique(cat["cluster_id"][s]))
        h = np.histogram2d(dm, c, bins=[dm_e, c_e], weights=wt)[0]
        ax = axes[0, k]
        # one scale for all panels; from -0.5 to 1.5 with the background colour at 0
        mesh = ax.pcolormesh(dm_e, c_e, h.T / n_cl, cmap=mpl.colors.ListedColormap(C["div"](np.linspace(1 / 3, 1, 256))),
                             vmin=-0.5, vmax=1.5, rasterized=True)
        x = np.linspace(-3, 2, 60)
        mid = a_s(z) + b_s(z) * x
        ax.plot(x, mid, color=C["gold"])
        for sg in (-1, 1):
            ax.plot(x, mid + sg * sig_s(z), color=C["gold"], lw=1.4, ls="--")
        ax.set(title=f"$z = {z}$   ({n_cl} clusters)", xlabel="$m_z - m_*$", ylim=(0, 2.6))

        near = np.abs(dm + 0.25) < 1.25          # -1.5 < m - m* < 1
        resid = c - a_s(z) - b_s(z) * dm
        n = np.histogram(resid[near], bins=r_e, weights=wt[near])[0]
        var = np.histogram(resid[near], bins=r_e, weights=wt[near] ** 2)[0]
        rc = 0.5 * (r_e[1:] + r_e[:-1])
        ax = axes[1, k]
        ax.bar(rc, n, width=0.043, color=C["violet"], alpha=0.75, label="galaxies $-$ background")
        ax.errorbar(rc, n, np.sqrt(var), fmt="none", ecolor=C["mute"], lw=1)
        err = cat["err_r-z"][s][near & ~bkg & (np.abs(resid) < 0.3)]
        grid = np.linspace(-0.8, 0.8, 400)
        model = norm.pdf(grid[:, None], 0, np.hypot(sig_s(z), err)).mean(axis=1)
        core = np.abs(rc) < 0.15
        at = np.interp(rc[core], grid, model)
        ax.plot(grid, model * np.sum(n[core]) / np.sum(at), color=C["gold"], label="red-sequence model")
        ax.axhline(0, color=C["mute"], lw=0.8)
        ax.set(xlabel=r"$(r-z) - a(z) - b(z)\,(m_z - m_*)$", xlim=(-0.8, 0.8))
    axes[0, 0].set_ylabel("$r - z$")
    axes[1, 0].set_ylabel("galaxies")
    axes[1, 0].legend(loc="upper left", fontsize=13, handlelength=1.2, borderaxespad=0)
    top = axes[1, 0].get_ylim()[1]
    axes[1, 0].set_ylim(top=1.5 * top)
    cb = fig.colorbar(mesh, ax=axes[0, :], pad=0.01, ticks=[-0.5, 0, 0.5, 1, 1.5], extend="max",
                      label="galaxies $-$ background\nper cluster")
    cb.outline.set_visible(False)
    return fig


def red_sequence_evolution():
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7))
    z = np.linspace(0.06, 1.0, 300)
    titles = {"a": "Intercept $a(z)$", "b": "Slope $b(z)$", "sig": r"Intrinsic scatter $\sigma(z)$"}
    for ax, name in zip(axes, titles):
        s, d = load_spline(JOINT_RS, name, "r-z")
        u = d["used"] & (d["z_bins"] < 1.02)
        ax.errorbar(d["z_bins"][u], d["values"][u], d["errors"][u], fmt="o", ms=6, lw=1.3, color=C["violet"],
                    mec=C["bg"], mew=0.8, label="stacks of 20 clusters")
        ax.plot(z, s(z), color=C["gold"], label="smooth spline")
        ax.set(title=titles[name], xlabel="redshift $z$", xlim=(0, 1.03))
    axes[1].axhline(0, color=C["mute"], lw=0.8)
    axes[2].set_ylim(bottom=0)
    for ax in axes:
        ax.set_ylabel("mag")
    axes[1].set_ylabel("mag / mag")
    axes[2].legend(loc="upper left")
    return fig


# ---------- 5: MCMF components ----------
def mcmf_setup(z=Z_SPEC):
    g, info = example()
    ms = float(cc.get_mstar("z")(z))
    dm = g["mag_z"] - ms
    w, ok = np.ones(len(dm)), (dm > -3) & (dm < 1.25)
    for c in COLOURS:
        a, b, sg, k = (load_spline(RICHNESS_RS, n, c)[0](z) for n in ("a", "b", "sig", "k"))
        s = np.hypot(sg * np.exp(k * dm), g[f"err_{c}"])
        r = g[c] - a - b * dm
        ok &= np.abs(r) < 3 * s
        w *= np.exp(-0.5 * (r / s) ** 2) * np.sqrt(2)
    return g, info, dm, w, ok


def mcmf_colour():
    g, info, dm, w, ok = mcmf_setup()
    ap = g["separation_deg"] < info["theta500_deg"]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    other = ap & ~ok & (dm < 1.25)
    ax.scatter(dm[other], g["r-z"][other], s=16, color=C["mute"], alpha=0.55, lw=0, label="weight 0")
    s = np.flatnonzero(ap & ok)
    s = s[np.argsort(w[s])]
    sc = ax.scatter(dm[s], g["r-z"][s], s=34, c=w[s] / 2 ** 1.5, cmap=trim(C["seq"]), vmin=0, vmax=1, lw=0)
    x = np.linspace(-3, 1.25, 50)
    a, b = (load_spline(RICHNESS_RS, n, "r-z")[0](Z_SPEC) for n in "ab")
    ax.plot(x, a + b * x, color=C["pink"], lw=2, label="red sequence at $z$")
    ax.set(xlabel="$m_z - m_*(z)$", ylabel="$r - z$", ylim=(-0.2, 2.4), xlim=(-3, 1.3))
    ax.legend(loc="upper left", fontsize=14)
    fig.colorbar(sc, ax=ax, label="$w_i$ / maximum", pad=0.02).outline.set_visible(False)
    return fig


def trim(cmap, lo=0.22):
    return LinearSegmentedColormap.from_list("t", cmap(np.linspace(lo, 1, 64)))


def mcmf_radial():
    g, info, dm, w, ok = mcmf_setup()
    th = info["theta500_deg"]
    R500 = float(cc.cosmo.angularDiameterDistance(Z_SPEC)) / cc.h * np.radians(th)
    r = np.linspace(1e-4, R500, 500)
    shape = r * projectedNFW(r, R500, rmin=0.15)
    n = shape / np.trapezoid(shape, r / R500)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(r / R500, n, color=C["violet"])
    ax.fill_between(r / R500, n, color=C["violet"], alpha=0.15, lw=0)
    ax.axvline(0.15 / R500, color=C["mute"], lw=1.2, ls=":")
    ax.text(0.15 / R500 + 0.015, 0.08, "profile held constant\ninside 0.15 Mpc", fontsize=14, va="bottom")
    ax.set(xlabel="$R / R_{500}$", ylabel=r"$n_i \propto 2\pi R\,\Sigma_{\rm NFW}(R)$", xlim=(0, 1),
           ylim=(0, 1.15 * n.max()))
    return fig


def mcmf_background():
    g, info, dm, w, ok = mcmf_setup()
    th = 60 * info["theta500_deg"]
    x = 60 * (g["ra"] - RA0) * np.cos(np.radians(DEC0))
    y = 60 * (g["dec"] - DEC0)
    inside = np.hypot(x, y) < th
    s = ok & (np.hypot(x, y) < 30)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for sel, col, lab, size in ((s & ~inside, C["mute"], "background $j$", 6), (s & inside, C["violet"], "cluster $i$", 12)):
        ax.scatter(x[sel], y[sel], s=size, color=col, lw=0, label=lab)
    ax.add_patch(Circle((0, 0), th, fill=False, ec=C["pink"], lw=2.4))
    ax.add_patch(Circle((0, 0), 30, fill=False, ec=C["mute"], lw=1.8, ls="--"))
    ax.text(21.5, 23, r"$0.5^\circ$", ha="right", color=C["ink"], transform=ax.transData)
    ax.annotate(r"$R_{500}$", (-th * 0.71, -th * 0.71), (-36, -20), ha="left",
                arrowprops=dict(arrowstyle="-", color=C["pink"], lw=1.6))
    ax.set(xlim=(31, -31), ylim=(-31, 31), xlabel="East offset [arcmin]", ylabel="North offset [arcmin]")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1), markerscale=2.4)
    return fig


def mcmf_completeness():
    """At z = 1.2 and the 5th-percentile depth of the sample: at the typical depth the correction is ~1."""
    z, depth = 1.2, float(np.percentile(np.load(INPUTS)["depth"], 5))
    print(f"shallow depth {depth:.2f}")
    ms = float(cc.get_mstar("z")(z))
    m = np.linspace(ms - 3, ms + 2, 500)
    s = cc.richness.__globals__["schechter"](m, ms)
    seen = s * completeness(m, depth)
    x = m - ms
    c_cmp = np.trapezoid(s, m) / np.trapezoid(seen, m)  # over the plotted range, m* - 3 to m* + 2
    print(f"C_cmp to +2: {c_cmp:.2f}")
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.fill_between(x, seen, color=C["violet"], alpha=0.3, lw=0)
    ax.fill_between(x, seen, s, color=C["pink"], alpha=0.35, lw=0)
    ax.plot(x, seen, color=C["violet"])
    ax.plot(x, s, color=C["pink"])
    top = s.max()
    ax.text(0.28, 0.2 * top, "detected", ha="center", fontsize=18)
    ax.annotate("missed:\ntoo faint", (0.95, 0.78 * top), (-0.5, 0.92 * top), fontsize=18, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=C["ink"], lw=1.3, shrinkA=4))
    ax.text(-2.9, 0.5 * top, r"$C_{\rm cmp} = \dfrac{\mathrm{detected + missed}}{\mathrm{detected}}$" + f" $= {c_cmp:.1f}$",
            fontsize=19, va="center")
    ax.set(xlabel=r"$m_z - m_*(z)$", ylabel="cluster galaxies per mag", yticks=[],
           xlim=(-3, 2), ylim=(0, 1.05 * top))
    return fig


# ---------- 6: MCMF in practice ----------
def mcmf_lambda():
    _, z, lam, err = curves_of(CLUSTER)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.fill_between(z, lam - err, lam + err, color=C["violet"], alpha=0.2, lw=0)
    ax.plot(z, lam, color=C["violet"])
    ax.axvline(Z_SPEC, color=C["pink"], ls="--", lw=2)
    ax.text(Z_SPEC + 0.015, 1.12 * lam.max(), r"$z_{\rm spec}$", va="top", fontsize=19)
    ax.axhline(0, color=C["mute"], lw=0.8)
    ax.set(xlabel="redshift $z$", ylabel=r"richness $\lambda(z)$", xlim=(0.05, 1.2), ylim=(None, 1.15 * lam.max()))
    return fig


def mcmf_curves():
    t = Table.read(DATA / "results/mcmf_template_peaks.ecsv")
    spec = np.char.strip(np.asarray(t["z_type"]).astype(str)) == "spec"
    ids = np.char.strip(np.asarray(t["cluster_id"]).astype(str))
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for (lo, hi), col in zip(((0.18, 0.26), (0.48, 0.54), (0.78, 0.86)), (C["violet"], C["pink"], C["gold"])):
        s = spec & (np.asarray(t["z_mcmf"]) > lo) & (np.asarray(t["z_mcmf"]) < hi)
        s &= np.abs(np.asarray(t["z_rec"]) - np.asarray(t["z_mcmf"])) < 0.02
        sig = np.where(s, np.nan_to_num(np.asarray(t["significance_peaks"])[:, 0]), 0)
        second = np.nan_to_num(np.asarray(t["significance_peaks"])[:, 1])
        i = np.argmax(np.where(second < 2.5, sig, 0))
        row, z, lam, err = curves_of(ids[i])
        ax.fill_between(z, lam - err, lam + err, color=col, alpha=0.2, lw=0)
        ax.plot(z, lam, color=col)
        pk = np.argmax(np.where(np.abs(z - row["z_mcmf"]) < 0.05, lam, -99))
        ax.annotate(f"$z_{{\\rm spec}} = {row['z_mcmf']:.2f}$", (z[pk], lam[pk]), (10, 4), textcoords="offset points",
                    fontsize=16)
        print("curve", ids[i], row["z_mcmf"])
    ax.axhline(0, color=C["mute"], lw=0.8)
    ax.set(xlabel="redshift $z$", ylabel=r"richness $\lambda(z)$", xlim=(0.05, 1.2))
    return fig


def mcmf_template():
    row, z, lam, err = curves_of(CLUSTER)
    templates = joblib.load(MODELS / "richness_templates.joblib")
    pk = cc.fit_richness_peaks(z, lam, err, templates, z_min=0.05, max_peaks=1)[0]
    t = templates[pk["template_bin"]]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.errorbar(z, lam, err, fmt="o", ms=5.5, lw=1.2, color=C["violet"], mec=C["bg"], mew=0.6, label=r"$\lambda(z)$")
    g = np.linspace(pk["z_peak"] - 0.08, pk["z_peak"] + 0.08, 300)      # the fitted window
    f = lambda zz: pk["amplitude"] * np.interp(zz - pk["z_cluster"], t["dz_grid"], t["template"])
    ax.plot(g, f(g), color=C["pink"], lw=3.4, zorder=3, label="stacked template, fitted")
    ax.axvline(pk["z_cluster"], color=C["pink"], lw=1.4, ls=":")
    ax.axhline(0, color=C["mute"], lw=0.8)
    top = 1.25 * np.nanmax(lam)
    ax.text(pk["z_cluster"] + 0.012, 0.955 * top, f"$z_{{\\rm fit}} = {pk['z_cluster']:.3f}$", va="top")
    ax.set(xlabel="redshift $z$", ylabel=r"richness $\lambda(z)$", xlim=(0.2, 0.66), ylim=(min(-12, lam.min()), top))
    ax.legend(loc="upper left", fontsize=14)
    print("template", pk["z_cluster"], t["n_clusters"], pk["template_bin"])
    return fig


# ---------- 7: two peaks ----------
def two_peaks():
    row, z, lam, err = curves_of("ACT-CL J0143.5-4451")
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    ax.fill_between(z, lam - err, lam + err, color=C["violet"], alpha=0.22, lw=0)
    ax.plot(z, lam, color=C["violet"])
    for zp, ha, dx in ((row["z_peaks"][0], "right", -8), (row["z_peaks"][1], "left", 8)):
        ax.axvline(zp, color=C["pink"], lw=1.4, ls=":")
        ax.annotate(f"$z = {zp:.2f}$", (zp, 1.13 * lam.max()), (dx, 0), textcoords="offset points", ha=ha, fontsize=19)
    ax.axhline(0, color=C["mute"], lw=0.8)
    ax.set(xlabel="redshift $z$", ylabel=r"richness $\lambda(z)$", xlim=(0.05, 1.0), ylim=(None, 1.2 * lam.max()))
    return fig


# ---------- 8: Bayesian model ----------
def model_at(z):
    """Posterior-median red and blue members in r-z at redshift z."""
    p, _ = posterior()
    at = lambda name: np.array([np.interp(z, p["z_grid"], p[f"curve_{name}"][1, :, k])
                                for k in range(p[f"curve_{name}"].shape[2])])
    phi = 1 / (1 + np.exp(-at("logit_blue")[0]))
    return dict(a=at("a")[1], b=at("b")[1], sig=at("sig")[1], delta=at("delta")[1], sig_blue=at("sig_blue")[1], phi=phi)


def example_z():
    p, k = posterior()
    return float(p["z_free_quantiles"][k, 1]), float(np.median(p["ln_amp_free"][:, k]))


def bayes_profile():
    x = np.linspace(0.0, 1, 600)
    s = sigma_shape(6 * np.maximum(x, 0.1))
    u = s / np.trapezoid(2 * np.pi * x * s, x)
    g, info = example()
    z, _ = example_z()
    x_mag = g["mag_z"] - mstar_fsps()(z)
    sel = (x_mag > -3) & (x_mag < 2)
    th = info["theta500_deg"]
    r = g["separation_deg"][sel] / th
    edges = np.r_[0, np.geomspace(0.1, 1, 8)]
    n = np.histogram(r, edges)[0]
    ring = np.pi * np.diff(edges ** 2)
    bkg = np.sum((r > 1) & (g["separation_deg"][sel] < 0.5)) / (np.pi * ((0.5 / th) ** 2 - 1))
    total = np.sum(r < 1) - np.pi * bkg
    mid = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(x, u, color=C["violet"], label=r"$u_j(R)$, projected NFW")
    ax.errorbar(mid, (n / ring - bkg) / total, np.sqrt(n) / ring / total, fmt="o", ms=8, lw=1.6, color=C["pink"],
                mec=C["bg"], label="galaxies in J0259")
    ax.set(xlabel=r"$R / \theta_{500}$", ylabel="density (normalised)", xlim=(0, 1), ylim=(0, None))
    ax.legend(loc="upper right")
    return fig


def bayes_luminosity():
    depth = float(np.median(np.load(INPUTS)["depth"]))
    x = np.linspace(-3, 2, 500)
    s = np.exp(-10 ** (-0.4 * x))
    s /= np.trapezoid(s, x)
    ms = mstar_fsps()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for z, col in ((0.8, C["violet"]), (1.0, C["pink"]), (1.2, C["gold"])):
        ax.plot(x, s * completeness(x + ms(z), depth), color=col, label=f"$S\\,C_j$ at $z = {z}$")
    ax.plot(x, s, color=C["ink"], lw=2, ls="--", label="$S(x)$, Schechter")
    ax.set(xlabel="$x = m_z - m_*(z)$", ylabel="members per mag", yticks=[], xlim=(-3, 2), ylim=(0, None))
    ax.legend(loc="upper left")
    return fig


def bayes_colour():
    z, _ = example_z()
    m = model_at(z)
    c = np.linspace(-0.2, 1.7, 600)
    red = (1 - m["phi"]) * norm.pdf(c, m["a"], m["sig"])
    blue = m["phi"] * norm.pdf(c, m["a"] + m["delta"], m["sig_blue"])
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for y, col, lab in ((red, C["pink"], r"$(1-\phi)\,p_{\rm red}$"), (blue, C["violet"], r"$\phi\,p_{\rm blue}$")):
        ax.fill_between(c, y, color=col, alpha=0.2, lw=0)
        ax.plot(c, y, color=col, label=lab)
    ax.set(xlabel="$r - z$ at $m_z = m_*$", ylabel="probability density", yticks=[], xlim=(-0.2, 1.7), ylim=(0, None))
    ax.legend(loc="upper left", fontsize=18)
    print(f"blue fraction at z = {z:.3f}: {m['phi']:.2f}")
    return fig


def bayes_field():
    g, info = example()
    ann = (g["separation_deg"] > info["theta500_deg"]) & (g["separation_deg"] < 0.5)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    me, ce = np.arange(16.5, 24.01, 0.25), np.arange(-0.5, 2.51, 0.1)
    area = np.pi * (0.25 - info["theta500_deg"] ** 2)
    h = np.histogram2d(g["mag_z"][ann], g["r-z"][ann], bins=[me, ce])[0] / area / 0.025
    im = ax.pcolormesh(me, ce, np.where(h > 0, h, np.nan).T, cmap=C["seq"], norm=LogNorm(h[h > 0].min() / 3, h.max()),
                       rasterized=True)
    ax.set(xlabel="$m_z$", ylabel="$r - z$")
    fig.colorbar(im, ax=ax, label="galaxies / deg$^2$ / mag$^2$", pad=0.02).outline.set_visible(False)
    return fig


def bayes_total():
    """r-z of the aperture galaxies of the example cluster against the model, marginalised over magnitude."""
    g, info = example()
    z, ln_a = example_z()
    m = model_at(z)
    ms = float(mstar_fsps()(z))
    th = info["theta500_deg"]
    x = g["mag_z"] - ms
    sel = (x > -3) & (x < 1.25)
    ap, ann = sel & (g["separation_deg"] < th), sel & (g["separation_deg"] > th) & (g["separation_deg"] < 0.5)
    e = np.arange(-0.3, 2.31, 0.1)
    mid = 0.5 * (e[1:] + e[:-1])
    field = np.histogram(g["r-z"][ann], e)[0] * info["f_in"] * th ** 2 / (0.25 - th ** 2)
    field = gaussian_filter1d(field, 0.7)
    xg = np.linspace(-3, 1.25, 200)
    xn = np.linspace(-3, 2, 400)
    s = np.exp(-10 ** (-0.4 * xg)) / np.trapezoid(np.exp(-10 ** (-0.4 * xn)), xn) * completeness(xg + ms, info["depth"])
    order = np.argsort(x[ap])
    err = np.interp(xg, x[ap][order], gaussian_filter1d(g["err_r-z"][ap][order], 15))
    n = np.histogram(g["r-z"][ap], e)[0]

    def members(offset):
        """Expected red and blue members per bin, with both shifted by the cluster's colour offset."""
        out = []
        for mean, sig, frac in ((m["a"], m["sig"], 1 - m["phi"]), (m["a"] + m["delta"], m["sig_blue"], m["phi"])):
            mu, sd = mean + offset + m["b"] * xg, np.hypot(sig, err)
            in_bin = norm.cdf(e[1:, None], mu, sd) - norm.cdf(e[:-1, None], mu, sd)
            out.append(np.exp(ln_a) * info["f_in"] * frac * np.trapezoid(s * in_bin, xg, axis=1))
        return out

    # the fit does not save the per-cluster offsets, so take the most probable one given its other parameters
    scale = float(np.median(posterior()[0]["offset_scale"][:, 1]))
    trial = np.linspace(-4 * scale, 4 * scale, 161)
    score = []
    for o in trial:
        mu = np.maximum(field + sum(members(o)), 1e-3)
        score.append(np.sum(n * np.log(mu) - mu) - 0.5 * (o / scale) ** 2)
    offset = trial[np.argmax(score)]
    parts = members(offset)
    print(f"colour offset {offset:+.3f}, prior scale {scale:.3f}")
    print(f"example: {n.sum()} galaxies, model {field.sum() + sum(p.sum() for p in parts):.0f}, A = {np.exp(ln_a):.0f}")
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    base = np.zeros(len(mid))
    for y, col, lab in ((field, C["mute"], "field"), (parts[1], C["violet"], "blue members"), (parts[0], C["pink"], "red members")):
        ax.bar(mid, y, 0.09, bottom=base, color=col, alpha=0.8, label=lab, lw=0)
        base = base + y
    ax.errorbar(mid, n, np.sqrt(n), fmt="o", ms=6.5, lw=1.5, color=C["ink"], mec=C["bg"], label="J0259 galaxies")
    ax.set(xlabel="$r - z$", ylabel="galaxies per bin", xlim=(-0.3, 2.3), ylim=(0, None))
    ax.legend(loc="upper right")
    return fig


# ---------- 9: results ----------
def recovery():
    p = np.load(POSTERIOR)
    ref, fit, spec = p["z_ref_free"], p["z_free_quantiles"][:, 1], p["z_ref_is_spec_free"]
    lo, hi = p["z_free_quantiles"][:, 0], p["z_free_quantiles"][:, 2]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.5), sharey=True, layout="compressed")
    ext, nm = (0, 1.25), LogNorm(1, 60)
    for ax, sel, lab in ((axes[0], spec, r"z_{\rm spec}"), (axes[1], ~spec, r"z_{\rm MCMF}")):
        hb = ax.hexbin(ref[sel], fit[sel], gridsize=42, extent=(*ext, *ext), mincnt=1, norm=nm,
                       cmap=trim(C["seq"], 0.28), linewidths=0.3, edgecolors=C["bg"])
        t = np.linspace(*ext, 50)
        ax.plot(t, t, color=C["pink"], lw=1.5)
        for sg in (-1, 1):
            ax.plot(t, t + sg * 0.05 * (1 + t), color=C["pink"], lw=1.2, ls=":")
        d = (fit[sel] - ref[sel]) / (1 + ref[sel])
        nmad = 1.4826 * np.median(np.abs(d - np.median(d)))
        out = np.mean(np.abs(d) > 0.05)
        print(lab, sel.sum(), f"NMAD {nmad:.4f}, outliers {np.sum(np.abs(d) > 0.05)} ({out:.3f}), "
              f"68% coverage {np.mean((ref >= lo) & (ref <= hi), where=sel):.2f}")
        ax.set_title(f"{sel.sum()} clusters:  scatter {nmad:.4f},  outliers {100 * out:.0f}%", pad=12)
        ax.set(xlim=ext, ylim=ext, xlabel=f"${lab}$")
        ax.set_aspect("equal")
    axes[0].set_ylabel("$z$ from the Bayesian fit")
    cb = fig.colorbar(hb, ax=axes, label="clusters per hexagon", pad=0.015, ticks=[1, 3, 10, 30])
    cb.ax.set_yticklabels(["1", "3", "10", "30"])
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    return fig


# ---------- 11: next steps ----------
def next_multi():
    """Illustration of the K = 2 model: r-z along one sight line holding clusters at the two redshifts of
    ACT-CL J0143.5-4451, from the fitted red and blue member model, plus a field taken from the example
    cluster's background annulus. Amplitudes follow the two richness peaks."""
    row, *_ = curves_of("ACT-CL J0143.5-4451")
    zs, amps = [float(z) for z in row["z_peaks"][:2]], [float(a) for a in row["amplitude_peaks"][:2]]
    g, info = example()
    th = info["theta500_deg"]
    c = np.linspace(-0.3, 2.2, 600)
    ann = (g["separation_deg"] > th) & (g["separation_deg"] < 0.5)
    e = np.arange(-0.3, 2.21, 0.05)
    field = np.histogram(g["r-z"][ann], e)[0] * th ** 2 / (0.25 - th ** 2) / 0.05
    field = np.interp(c, 0.5 * (e[1:] + e[:-1]), gaussian_filter1d(field.astype(float), 2))
    comps = []
    for z, a in zip(zs, amps):
        m = model_at(z)
        comps.append(a * ((1 - m["phi"]) * norm.pdf(c, m["a"], m["sig"])
                          + m["phi"] * norm.pdf(c, m["a"] + m["delta"], m["sig_blue"])))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.fill_between(c, field, color=C["mute"], alpha=0.35, lw=0, label="field")
    for y, col, z in zip(comps, (C["violet"], C["pink"]), zs):
        ax.fill_between(c, y, color=col, alpha=0.2, lw=0)
        ax.plot(c, y, color=col, label=f"cluster at $z = {z:.2f}$")
    ax.plot(c, field + sum(comps), color=C["ink"], lw=2, ls="--", label="sum")
    ax.set(xlabel="$r - z$", ylabel="galaxies per unit colour", yticks=[], xlim=(-0.3, 2.2), ylim=(0, None))
    ax.legend(loc="upper left")
    return fig


def next_coverage():
    """Coverage of the central credible intervals of z on the held-out spec-z clusters."""
    p = np.load(POSTERIOR)
    spec = p["z_ref_is_spec_free"]
    zs, ref = p["z_free"][:, spec], p["z_ref_free"][spec]
    level = np.linspace(0.02, 0.98, 49)
    lo = np.quantile(zs, 0.5 - level / 2, axis=0)  # (levels, clusters)
    hi = np.quantile(zs, 0.5 + level / 2, axis=0)
    hit = ((ref >= lo) & (ref <= hi)).mean(axis=1)
    print(f"coverage of the 68% interval: {np.interp(0.68, level, hit):.2f} ({spec.sum()} clusters)")
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], color=C["mute"], lw=1.5, ls=":")
    ax.plot(level, hit, color=C["violet"])
    y68 = np.interp(0.68, level, hit)
    ax.plot([0.68], [y68], "o", ms=9, color=C["pink"], mec=C["bg"], mew=2)
    ax.annotate(f"overconfident: the 68%\ninterval holds the truth\n{100 * y68:.0f}% of the time", (0.68, y68), (0.42, 0.04),
                fontsize=16, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=C["ink"], lw=1.2, shrinkA=2, shrinkB=6))
    ax.text(0.27, 0.8, "too broad", fontsize=16, color=C["mute"], ha="center")
    ax.set(xlabel="credible level", ylabel="fraction containing the true $z$", xlim=(0, 1), ylim=(0, 1),
           xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.set_aspect("equal")
    return fig


RASTER = {"why_sz", "why_optical"}
ALL = [why_sz, why_optical, why_pz, survey_areas, red_sequence_histograms, red_sequence_evolution,
       mcmf_colour, mcmf_radial, mcmf_background, mcmf_completeness, mcmf_lambda, mcmf_curves, mcmf_template, two_peaks,
       bayes_profile, bayes_luminosity, bayes_colour, bayes_field, bayes_total, recovery, next_multi, next_coverage]

if __name__ == "__main__":
    wanted = set(sys.argv[2:])
    for theme in THEMES:
        style(theme)
        (FIGURES / theme).mkdir(parents=True, exist_ok=True)
        for make in ALL:
            if wanted and make.__name__ not in wanted:
                continue
            fig = make()
            ext = "jpg" if make.__name__ in RASTER else "svg"
            fig.savefig(FIGURES / theme / f"{make.__name__}.{ext}", **({} if ext == "jpg" else {"metadata": {"Date": None}}))
            plt.close(fig)
