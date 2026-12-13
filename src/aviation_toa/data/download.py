"""Download the real data sources into data/raw/ (not committed) and record SHA-256 checksums.

Sources (D13, addendum 2):
  OurAirports   airports.csv, runways.csv            public domain
  OpenSky 7700  Zenodo record 3937483                CC-like, non-commercial (see LICENSE.txt)
  Brazil survey Mendeley Data x9v58kt7jt v1          see dataset page
Weather (METAR) is fetched later per airport/time by weather.py, because it depends on the flights.
"""
import hashlib
import json
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"
SOURCES = {
    "airports.csv": "https://davidmegginson.github.io/ourairports-data/airports.csv",
    "runways.csv": "https://davidmegginson.github.io/ourairports-data/runways.csv",
    "squawk7700_metadata.csv": "https://zenodo.org/api/records/3937483/files/squawk7700_metadata.csv/content",
    "squawk7700_trajectories.parquet.gz":
        "https://zenodo.org/api/records/3937483/files/squawk7700_trajectories.parquet.gz/content",
    "squawk7700_LICENSE.txt": "https://zenodo.org/api/records/3937483/files/LICENSE.txt/content",
    "fatigue_at_work.csv": "https://data.mendeley.com/public-files/datasets/x9v58kt7jt/files/"
                           "292ab73f-a34b-43bf-ac83-fbaf0926b668/file_downloaded",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_all(force: bool = False) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    sums = {}
    for name, url in SOURCES.items():
        dest = RAW / name
        if force or not dest.exists():
            print(f"downloading {name} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "aviation-toa-course-project"})
            with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        sums[name] = {"url": url, "sha256": sha256(dest), "bytes": dest.stat().st_size}
    (RAW / "checksums.json").write_text(json.dumps(sums, indent=2))
    return sums


if __name__ == "__main__":
    for k, v in download_all().items():
        print(f"{k:40s} {v['bytes']:>12,d}  {v['sha256'][:12]}")
