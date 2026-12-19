"""Compare chain variants (VPR settings, rain relation) against RADOLAN RW for DWD radars.
Usage: python vpr_variants_vs_radolan.py START END site [site ...]"""
import glob, os, sys, warnings
warnings.filterwarnings("ignore")
import h5py
import numpy as np
import pandas as pd
from pyproj import Transformer

from radarwow.mosaic import read_opera_composite
from radarwow.pipeline import hourly_totals

start, end, sites = sys.argv[1], sys.argv[2], sys.argv[3:]
C = os.path.expanduser("~/.cache/radarwow")
VARIANTS = {"A current": dict(), "B z>=20": dict(vpr_params={"z_composite_min": 20}),
            "C z>=20, excess>=0.5": dict(vpr_params={"z_composite_min": 20, "min_peak_excess_db": 0.5}),
            "D Marshall-Palmer": dict(rate="marshall_palmer")}
rw = {}
for p in glob.glob(f"{C}/dwd/radolan/rw/*"):
    with h5py.File(p) as f:
        w = f["dataset1/what"].attrs
        if w["endtime"].decode().endswith("0000"):
            rw[pd.Timestamp(w["startdate"].decode() + w["starttime"].decode())] = p
rows = []
for s in sites:
    for name, kw in VARIANTS.items():
        r = hourly_totals(s, start, end, source="dwd", n_tilts=3, blockage=True, **kw)
        lat0, lon0 = r.attrs["radar_lat"], r.attrs["radar_lon"]
        A, B, D = [], [], []
        for t in r.time.values:
            t = pd.Timestamp(t)
            if t not in rw:
                continue
            ref, _, grid, _ = read_opera_composite(rw[t])
            X, Y = np.meshgrid(grid.x, grid.y)
            tr = Transformer.from_crs(grid.proj, f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +ellps=WGS84 +units=m", always_xy=True)
            ex, ny = (a / 1e3 for a in tr.transform(X, Y))
            x, y = r.x.values, r.y.values
            j = np.round((ex - x[0]) / (x[1] - x[0])).astype(int)
            i = np.round((ny - y[0]) / (y[1] - y[0])).astype(int)
            ins = (i >= 0) & (i < y.size) & (j >= 0) & (j < x.size) & (np.hypot(ex, ny) <= 145)
            ours = np.full(ref.shape, np.nan)
            ours[ins] = r.RAIN.sel(time=t).values[i[ins], j[ins]]
            m = np.isfinite(ours) & np.isfinite(ref) & ((ours > 0.1) | (ref > 0.1))
            A.append(ours[m]); B.append(ref[m]); D.append(np.hypot(ex, ny)[m])
        a, b, d = np.concatenate(A), np.concatenate(B), np.concatenate(D)
        row = dict(site=s, variant=name, pixels=a.size, ratio=a.sum() / b.sum(), corr=np.corrcoef(a, b)[0, 1])
        for lo, hi in [(0, 30), (30, 60), (60, 145)]:
            k = (d >= lo) & (d < hi)
            row[f"ratio {lo}-{hi} km"] = a[k].sum() / max(b[k].sum(), 1e-9) if k.sum() > 50 else np.nan
        rows.append(row)
        print(pd.DataFrame([row]).round(2).to_string(index=False, header=len(rows) == 1), flush=True)
pd.DataFrame(rows).to_csv(f"{C}/dwd/vpr_variants_{pd.Timestamp(start):%Y%m%d%H}.csv", index=False)
