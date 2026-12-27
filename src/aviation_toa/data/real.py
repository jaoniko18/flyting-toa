"""Turn the raw real data (data/raw/) into small clean tables (data/processed/).

  airports.csv     OurAirports large/medium airports with ICAO code and longest open runway   [observed]
  emergencies.csv  one row per OpenSky 7700 flight: onset time/position + metadata          [observed]
  candidates.csv   airports within RADIUS_KM of each emergency onset (advisory options)      [derived]
  fatigue.csv      Brazil "Fatigue at Work" survey: FFS score -> fatigue in [0, 1]           [observed]
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
RADIUS_KM = 300.0

# ICAO type designator -> aircraft family used for operator ratings (D7). Anything else -> unknown.
FAMILY_PATTERNS = [
    (r"^A3(18|19|20|21)$|^A(19|20|21)N$", "A320fam"),
    (r"^B73\d$|^B3[789]M$", "B737fam"),
    (r"^B77\w$|^B78\w$", "B777_787"),
    (r"^A33\w$|^A34\w$|^A35\w$", "A330_350"),
    (r"^E1[79]\d$|^E7\d\w?$|^E19\d$|^E29\d$", "Ejet"),
]


def aircraft_family(typecode) -> str:
    if isinstance(typecode, str):
        for pat, fam in FAMILY_PATTERNS:
            if re.match(pat, typecode.strip().upper()):
                return fam
    return "unknown"


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def build_airports() -> pd.DataFrame:
    ap = pd.read_csv(RAW / "airports.csv", low_memory=False)
    ap = ap[ap["type"].isin(["large_airport", "medium_airport"])]
    ap = ap[ap["scheduled_service"] == "yes"]  # passenger airports: 98% of observed 7700 landings, no military bases
    ap = ap[ap["ident"].str.fullmatch(r"[A-Z]{4}", na=False)]  # real ICAO codes only (METAR needs them)
    rw = pd.read_csv(RAW / "runways.csv", low_memory=False)
    rw = rw[rw["closed"] == 0].groupby("airport_ident")["length_ft"].max().rename("longest_runway_ft")
    ap = ap.join(rw, on="ident")
    return ap[["ident", "name", "type", "latitude_deg", "longitude_deg", "iso_country", "longest_runway_ft"]]


def build_emergencies() -> pd.DataFrame:
    tr = pd.read_parquet(RAW / "squawk7700_trajectories.parquet.gz",
                         columns=["flight_id", "timestamp", "latitude", "longitude", "altitude", "squawk"])
    tr = tr[(tr["squawk"] == "7700") & tr["latitude"].notna() & tr["longitude"].notna()]
    onset = tr.sort_values("timestamp").groupby("flight_id").first().reset_index()
    onset = onset.rename(columns={"timestamp": "onset_utc", "altitude": "onset_altitude_ft",
                                  "latitude": "onset_lat", "longitude": "onset_lon"}).drop(columns="squawk")
    meta = pd.read_csv(RAW / "squawk7700_metadata.csv")
    df = onset.merge(meta, on="flight_id", how="left")
    df["aircraft_family"] = df["typecode"].map(aircraft_family)
    df["problem"] = df["avh_problem"].fillna(df["tweet_problem"]).fillna("unknown")
    keep = ["flight_id", "callsign", "typecode", "aircraft_family", "onset_utc", "onset_lat", "onset_lon",
            "onset_altitude_ft", "origin", "destination", "landing", "diverted", "problem"]
    return df[keep].sort_values("onset_utc").reset_index(drop=True)


def build_candidates(em: pd.DataFrame, ap: pd.DataFrame) -> pd.DataFrame:
    rows = []
    alat, alon = ap["latitude_deg"].to_numpy(), ap["longitude_deg"].to_numpy()
    for e in em.itertuples():
        d = haversine_km(e.onset_lat, e.onset_lon, alat, alon)
        for k in np.flatnonzero(d <= RADIUS_KM):
            rows.append((e.flight_id, ap["ident"].iat[k], round(float(d[k]), 1), ap["longest_runway_ft"].iat[k]))
    return pd.DataFrame(rows, columns=["flight_id", "ident", "distance_km", "longest_runway_ft"]) \
        .sort_values(["flight_id", "distance_km"]).reset_index(drop=True)


def build_fatigue() -> pd.DataFrame:
    s = pd.read_csv(RAW / "fatigue_at_work.csv", sep=";")
    # Feeling of Fatigue Scale: 30 items scored 1-5 -> total FFS in [30, 150]; rescale to [0, 1].
    s["fatigue"] = ((s["FFS"] - 30) / 120).clip(0, 1)
    return s[["case_id", "age", "job", "FFS", "fatigue"]]


def build_all() -> dict[str, pd.DataFrame]:
    OUT.mkdir(parents=True, exist_ok=True)
    ap = build_airports()
    em = build_emergencies()
    tabs = {"airports": ap, "emergencies": em, "candidates": build_candidates(em, ap), "fatigue": build_fatigue()}
    for name, df in tabs.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
    return tabs


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(OUT / f"{name}.csv")
    if "onset_utc" in df:
        df["onset_utc"] = pd.to_datetime(df["onset_utc"], utc=True)
    return df


if __name__ == "__main__":
    for k, v in build_all().items():
        print(f"{k:12s} {len(v):>7,d} rows")
