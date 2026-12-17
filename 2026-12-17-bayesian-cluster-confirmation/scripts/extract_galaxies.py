"""Cut the two galaxy samples that make_figures.py needs out of the large cluster_confirmation tables.

usage: python extract_galaxies.py CACHE_DIR
Writes calibration.npz (every spec-z calibration galaxy, r-z only) and example_cluster.npz
(all galaxies within 0.5 deg of the example cluster)."""
import glob
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d

REPO = Path("/scratch/scratch-tborrett/cluster_confirmation/cluster_confirmation")
CLUSTER = b"ACT-CL J0259.0-0659"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "scripts/calibration"))


def calibration(out):
    import fit_custom_red_sequence as rs
    m = np.load(rs.MSTAR_FILE)
    cat = rs.load_calibration(interp1d(m["redshift"], m["z"], bounds_error=True))
    np.savez(out, **{k: cat[k] for k in ("z", "dm", "bkg", "ratio", "cluster_id", "r-z", "err_r-z")})


def example_cluster(out, chunk=1_000_000):
    """The rows of a cluster are scattered over one part file, so that file is read in full."""
    for path in sorted(glob.glob(str(REPO / "data/outputs/mcmf_act_dr5_r500_part*_galaxies.fits"))):
        with fits.open(path) as hdul:
            n, offset = hdul[1].header["NAXIS2"], hdul[1]._data_offset
            dtype = hdul[1].columns.dtype.newbyteorder(">")
        target = np.array(CLUSTER.ljust(dtype["cluster_id"].itemsize), dtype=dtype["cluster_id"])
        stripped = np.array(CLUSTER, dtype=dtype["cluster_id"])
        parts = []
        for start in range(0, n, chunk):
            count = min(chunk, n - start)
            rows = np.fromfile(path, dtype=dtype, count=count, offset=offset + start * dtype.itemsize)
            parts.append(rows[(rows["cluster_id"] == target) | (rows["cluster_id"] == stripped)])
        rows = np.concatenate(parts)
        if len(rows):
            names = [c for c in dtype.names if c in ("ra", "dec", "separation_deg") or c.startswith("mag")]
            np.savez(out, **{c: rows[c].astype(float) for c in names})
            print(f"{len(rows)} galaxies from {path}")
            return


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    example_cluster(cache / "example_cluster.npz")
    calibration(cache / "calibration.npz")
