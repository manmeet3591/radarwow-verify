"""Harvest CHMI (Czech) open radar data before it expires (volumes ~3 days, MERGE ~7 days kept).

Usage: python chmi_fetch.py OUTDIR
Fetches every volume file of both radars (Brdy, Skalky; moments z zdr phidp rhohv u v w) and the gauge-merged
hourly MERGE composites, skipping files already present. Rerun to extend the archive."""
import os, re, socket, sys, urllib.request

socket.setdefaulttimeout(120)  # a stalled download fails (and is retried next run) instead of hanging the harvest
from concurrent.futures import ThreadPoolExecutor

ROOT = "https://opendata.chmi.cz/meteorology/weather/radar"
out = sys.argv[1]


def listing(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return re.findall(r'href="([^"/?][^"]*\.hdf)"', r.read().decode())


jobs = []
for s in ["brd", "ska"]:
    for m in ["z", "zdr", "phidp", "rhohv", "u", "v", "w"]:
        url = f"{ROOT}/sites/{s}/vol_{m}/hdf5/"
        try:
            jobs += [(url + f, os.path.join(out, "sites", s, m, f)) for f in listing(url)]
        except Exception as e:  # noqa: BLE001
            print("skip", url, e, flush=True)
url = f"{ROOT}/composite/merge1h/hdf5/"
jobs += [(url + f, os.path.join(out, "merge1h", f)) for f in listing(url)]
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


with ThreadPoolExecutor(8) as ex:
    for i, err in enumerate(ex.map(get, jobs)):
        if err:
            print("error", err, flush=True)
        if i % 2000 == 0:
            print(i, flush=True)
print("done", len(jobs), flush=True)
