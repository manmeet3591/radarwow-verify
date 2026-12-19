"""Harvest DWD open radar data (opendata.dwd.de, open, no key) before it expires (~2 days kept).

Usage: python dwd_fetch.py OUTDIR [site ...]   (default sites: ess boo pro fld mem)
Fetches every volume sweep file (filter_polarimetric, moments z zdr phidp rhohv kdp v) for the sites, and all
RADOLAN RW hourly gauge-adjusted files, skipping files already present. Rerun (e.g. daily) to extend the archive.
"""
import os, re, socket, sys, urllib.request

socket.setdefaulttimeout(120)  # a stalled download fails (and is retried next run) instead of hanging the harvest
from concurrent.futures import ThreadPoolExecutor

ROOT = "https://opendata.dwd.de/weather/radar"
out = sys.argv[1]
sites = sys.argv[2:] or ["ess", "boo", "pro", "fld", "mem"]
moments = ["z", "zdr", "phidp", "rhohv", "kdp", "v"]


def listing(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return re.findall(r'href="([^"/][^"]*)"', r.read().decode())


def find_dirs(url, depth=3):
    """Folders under ``url`` that hold sweep files; the layout differs per moment (hdf5/filter_polarimetric,
    filter_polarimetric, unfiltered, ...)."""
    names = listing(url)
    if any("hd5" in n or n.endswith(".h5") for n in names):
        return [url]
    if depth == 0:
        return []
    with urllib.request.urlopen(url, timeout=120) as r:
        subs = [d for d in re.findall(r'href="([^".][^"]*/)"', r.read().decode())]
    found = []
    for d in subs:
        found += find_dirs(url + d, depth - 1)
    return found


jobs = []
for s in sites:
    for m in moments:
        dirs = find_dirs(f"{ROOT}/sites/sweep_vol_{m}/{s}/")
        pick = [d for d in dirs if "filter_polarimetric" in d] or [d for d in dirs if "unfiltered" in d] or dirs[:1]
        for url in pick[:1]:
            jobs += [(url + f, os.path.join(out, "sites", s, m, f)) for f in listing(url)]
        if not pick:
            print("no files for", s, m, flush=True)
url = f"{ROOT}/radolan/rw/"
jobs += [(url + f, os.path.join(out, "radolan", "rw", f)) for f in listing(url) if f.endswith(".hdf5") or "bin" in f]
jobs = [(u, p) for u, p in jobs if not os.path.exists(p)]
print("files to fetch:", len(jobs), flush=True)


def get(job):
    u, p = job
    os.makedirs(os.path.dirname(p), exist_ok=True)
    try:
        urllib.request.urlretrieve(u, p + ".part")
        os.replace(p + ".part", p)
    except Exception as e:  # noqa: BLE001
        return str(e)


with ThreadPoolExecutor(12) as ex:
    for i, err in enumerate(ex.map(get, jobs)):
        if err:
            print("error", err, flush=True)
        if i % 2000 == 0:
            print(i, flush=True)
print("done", len(jobs), flush=True)
