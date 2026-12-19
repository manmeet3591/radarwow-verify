"""radar-wow hourly rain from single DWD radars vs RADOLAN RW (DWD's gauge-adjusted hourly product).
Usage: python dwd_vs_radolan.py START END site [site ...]"""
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
rw = {}
for p in glob.glob(f"{C}/dwd/radolan/rw/*"):
    with h5py.File(p) as f:
        w = f["dataset1/what"].attrs
        if w["endtime"].decode().endswith("0000"):
            rw[pd.Timestamp(w["startdate"].decode() + w["starttime"].decode())] = p
rows = []
for s in sites:
    r = hourly_totals(s, start, end, source="dwd", n_tilts=3, blockage=True)
    lat0, lon0 = r.attrs["radar_lat"], r.attrs["radar_lon"]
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
        inside = (i >= 0) & (i < y.size) & (j >= 0) & (j < x.size) & (np.hypot(ex, ny) <= 145)
        ours = np.full(ref.shape, np.nan)
        ours[inside] = r.RAIN.sel(time=t).values[i[inside], j[inside]]
        m = np.isfinite(ours) & np.isfinite(ref) & ((ours > 0.1) | (ref > 0.1))
        cover = np.isfinite(ours[inside]).mean()
        if m.sum() < 100:
            rows.append(dict(site=s, hour=t, cover=cover, pixels=int(m.sum())))
            continue
        a, b = ours[m], ref[m]
        rows.append(dict(site=s, hour=t, cover=cover, pixels=int(m.sum()), ours_mm=a.mean(), radolan_mm=b.mean(), ratio=a.sum() / b.sum(),
                         corr=np.corrcoef(a, b)[0, 1], pod=np.mean(a[b > 0.1] > 0.1), far=np.mean(b[a > 0.1] <= 0.1)))
df = pd.DataFrame(rows)
df.to_csv(f"{C}/dwd/dwd_vs_radolan_{pd.Timestamp(start):%Y%m%d%H}.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(2).to_string(index=False))
