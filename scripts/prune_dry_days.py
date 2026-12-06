"""Remove harvested raw volumes of days without rain, keeping every official QPE file.

Usage: python prune_dry_days.py [--dry-run]

A day is pruned only when it is complete (older than yesterday) and the official hourly product shows no hour with
more than THRESHOLD mm on average within 145 km of any harvested radar:
- DWD: RADOLAN RW around each German site; raw files under ~/.cache/radarwow/dwd/sites/<site>/<moment>/
- CHMI: MERGE 1 h over the composite; raw files under ~/.cache/radarwow/chmi/sites/<site>/<moment>/
RADOLAN and MERGE files themselves are never deleted (they are small and are the reference).
"""

import glob
import os
import re
import sys
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

THRESHOLD = 0.1  # mm/h, area mean within 145 km of a radar
C = os.path.expanduser("~/.cache/radarwow")
DRY = "--dry-run" in sys.argv
DWD_SITES = {"ess": (51.406, 6.967), "boo": (54.004, 10.047), "pro": (52.648, 14.139), "fld": (47.874, 8.004), "mem": (48.042, 10.219)}
today = pd.Timestamp.utcnow().tz_localize(None).normalize()


def wet_days_from(files, masks_fn):
    from radarwow.mosaic import read_opera_composite

    wet, seen, masks = set(), set(), None
    for p in files:
        try:
            d, _, grid, a = read_opera_composite(p)
        except Exception:  # noqa: BLE001
            continue
        day = pd.Timestamp(a.get("startdate", "19700101")).normalize()
        seen.add(day)
        masks = masks if masks is not None else masks_fn(grid)
        if any(np.nanmean(d[m]) > THRESHOLD for m in masks):
            wet.add(day)
    return wet, seen


def dwd_masks(grid):
    from pyproj import Transformer

    X, Y = np.meshgrid(grid.x, grid.y)
    tr = Transformer.from_crs("EPSG:4326", grid.proj, always_xy=True)
    out = []
    for la, lo in DWD_SITES.values():
        x0, y0 = tr.transform(lo, la)
        out.append(np.hypot(X - x0, Y - y0) < 145e3)
    return out


def prune(raw_glob, day_of, wet, seen, label):
    by_day = defaultdict(list)
    for p in glob.glob(raw_glob):
        d = day_of(os.path.basename(p))
        if d is not None:
            by_day[d].append(p)
    removed = 0
    for d, ps in sorted(by_day.items()):
        if d >= today - pd.Timedelta(days=1) or d not in seen or d in wet:
            continue
        removed += len(ps)
        if not DRY:
            for p in ps:
                os.remove(p)
    print(f"{label}: wet days {sorted(str(x.date()) for x in wet)}; {'would remove' if DRY else 'removed'} {removed} raw files of dry days", flush=True)


def dwd_day(name):
    m = re.search(r"-(\d{8})\d{6,}-", name)
    return pd.Timestamp(m.group(1)) if m else None


def chmi_day(name):
    m = re.search(r"_(\d{8})\d{6}\.hdf$", name)
    return pd.Timestamp(m.group(1)) if m else None


if __name__ == "__main__":
    wet, seen = wet_days_from(sorted(glob.glob(f"{C}/dwd/radolan/rw/*")), dwd_masks)
    prune(f"{C}/dwd/sites/*/*/*", dwd_day, wet, seen, "DWD")
    wet, seen = wet_days_from(sorted(glob.glob(f"{C}/chmi/merge1h/*.hdf")), lambda g: [np.ones((g.y.size, g.x.size), bool)])
    prune(f"{C}/chmi/sites/*/*/*", chmi_day, wet, seen, "CHMI")
