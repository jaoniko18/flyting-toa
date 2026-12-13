"""Real historical weather (METAR) for each emergency's nearest candidate airports.

Source: Iowa Environmental Mesonet ASOS/METAR archive (free). One request per flight for its
N_NEAREST candidate airports + destination, window [onset - 2 h, onset + 30 min]. Raw answers are
cached in data/raw/weather/ so the download can be stopped and resumed. Requests are slow on purpose
(the archive rate-limits). For each airport we keep the latest report at or before onset.
"""
from __future__ import annotations

import io
import time
import urllib.request
from datetime import timedelta

import pandas as pd

from .real import OUT, RAW, load

N_NEAREST = 8
CACHE = RAW / "weather"
URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FIELDS = ["vsby", "skyc1", "skyl1", "skyc2", "skyl2", "skyc3", "skyl3", "sknt", "gust", "wxcodes", "metar"]


def _query(stations: list[str], t0, t1) -> str:
    q = [f"station={s}" for s in stations] + [f"data={f}" for f in FIELDS]
    for tag, t in (("1", t0), ("2", t1)):
        q += [f"year{tag}={t.year}", f"month{tag}={t.month}", f"day{tag}={t.day}",
              f"hour{tag}={t.hour}", f"minute{tag}={t.minute}"]
    q += ["tz=Etc/UTC", "format=onlycomma", "latlon=no", "missing=M", "trace=T", "direct=no",
          "report_type=3", "report_type=4"]
    return URL + "?" + "&".join(q)


def fetch_flight(fid: str, stations: list[str], onset, part: int = 1, pause_s: float = 3.0) -> str:
    path = CACHE / (f"{fid}.csv" if part == 1 else f"{fid}__{part}.csv")
    if path.exists():
        return path.read_text()
    url = _query(stations, onset - timedelta(hours=2), onset + timedelta(minutes=30))
    for attempt in range(6):
        req = urllib.request.Request(url, headers={"User-Agent": "aviation-toa-course-project"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                text = r.read().decode("utf-8", "replace")
        except OSError as err:  # network hiccup (timeout, reset) -> wait and retry
            text = f"network error: {err}"
        if text.startswith("station,"):
            path.write_text(text)
            time.sleep(pause_s)
            return text
        time.sleep(30 * (attempt + 1))  # "Too many requests" -> back off
    raise RuntimeError(f"weather fetch failed for {fid}: {text[:80]}")


def _cached_idents(fid: str) -> set[str]:
    got = set()
    for path in CACHE.glob(f"{fid}*.csv"):
        got |= {line.split(",")[-1].split()[0] for line in path.read_text().splitlines()[1:] if line.strip()}
    return got


def download_weather() -> None:
    """Part 1: nearest airports + destination. Part 2 tops up nearest airports still without a report
    (needed after restricting candidates to passenger airports). Both parts are cached and resumable."""
    CACHE.mkdir(parents=True, exist_ok=True)
    em, cand = load("emergencies"), load("candidates")
    for k, e in enumerate(em.itertuples(), 1):
        st = cand.loc[cand["flight_id"] == e.flight_id, "ident"].head(N_NEAREST).tolist()
        if isinstance(e.destination, str) and len(e.destination) == 4 and e.destination not in st:
            st.append(e.destination)
        if not st:
            continue
        if not (CACHE / f"{e.flight_id}.csv").exists():
            fetch_flight(e.flight_id, st, e.onset_utc)
        missing = sorted(set(st) - _cached_idents(e.flight_id))
        if missing:
            fetch_flight(e.flight_id, missing, e.onset_utc, part=2)
        if k % 25 == 0:
            print(f"{k}/{len(em)} flights", flush=True)


def ceiling_ft(row) -> float:
    """Lowest broken/overcast/vertical-visibility layer; inf if none reported."""
    for i in (1, 2, 3):
        if row[f"skyc{i}"] in ("BKN", "OVC", "VV") and pd.notna(row[f"skyl{i}"]):
            return float(row[f"skyl{i}"])
    return float("inf")


def build_weather() -> pd.DataFrame:
    em = load("emergencies").set_index("flight_id")
    rows = []
    for path in sorted(CACHE.glob("*.csv")):
        fid = path.stem.split("__")[0]
        w = pd.read_csv(path, na_values="M", keep_default_na=False)
        if w.empty or fid not in em.index:
            continue
        w["ident"] = w["metar"].str.split().str[0]  # ICAO from the report itself (US ids come back 3-letter)
        w["valid"] = pd.to_datetime(w["valid"], utc=True)
        onset = em.at[fid, "onset_utc"]
        before = w[w["valid"] <= onset]
        latest = before.sort_values("valid").groupby("ident").last().reset_index()
        for r in latest.itertuples(index=False):
            r = r._asdict()
            rows.append({"flight_id": fid, "ident": r["ident"], "valid_utc": r["valid"],
                         "age_min": round((onset - r["valid"]).total_seconds() / 60, 1),
                         "visibility_mi": r["vsby"], "ceiling_ft": ceiling_ft(r),
                         "wind_kt": r["sknt"], "gust_kt": r["gust"], "wxcodes": r["wxcodes"], "metar": r["metar"]})
    df = pd.DataFrame(rows).drop_duplicates(["flight_id", "ident"])
    df.to_csv(OUT / "weather.csv", index=False)
    return df


if __name__ == "__main__":
    download_weather()
    print(f"weather rows: {len(build_weather())}")
