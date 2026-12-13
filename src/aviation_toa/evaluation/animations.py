"""Animated GIFs for the presentation: the allocation race and the advisory along a real track. Simulation only."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from ..advisory import options, replay
from ..data.real import RAW, load
from ..simulation.engine import run
from ..simulation.scenarios import generate_scenario
from .figures import COLOR, GRID, INK, INK2, LABEL

SEV_ALPHA = {"critical": 1.0, "high": 0.8, "medium": 0.6, "unknown": 0.6, "low": 0.4}
RED = "#ec4647"


def anim_allocation(cfg: dict, out: Path, seed=7, load_n=15, pool=10, step_s=20, fps=12) -> Path:
    """Same real scenario as the timeline figure, played minute by minute: ours vs first-come-fastest."""
    real = dict(cfg, fatigue_source="survey", flight_source="opensky")
    sc = generate_scenario(load_n, pool, "high", seed, real)
    expiry = {e.emergency_id: e.expires_at_s for e in sc.emergencies}
    runs = {}
    for m in ("adaptive", "fifo_fastest"):
        res = run(sc, m, real)
        ends = {h["emergency_id"]: h["end_s"] for o in res.operators for h in o.history}
        runs[m] = (sorted(o.operator_id for o in res.operators), res.records, ends)
    # end after the last finished job AND the last expiry, so the final frame shows the final counts
    lost = [expiry[i] for _, recs, _ in runs.values() for i, r in recs.items() if r["outcome"] == "expired"]
    t_end = max([v for _, _, e in runs.values() for v in e.values()] + lost + [0.0]) + 60
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    fig.subplots_adjust(top=0.8, bottom=0.14, left=0.07, right=0.98)

    def draw(t):
        for ax, (m, (ops, recs, ends)) in zip(axes, runs.items()):
            ax.clear()
            ax.set_xlim(0, t_end / 60); ax.set_ylim(-0.7, len(ops) + 0.3)
            ax.set_yticks(range(len(ops)), ops); ax.set_xlabel("Simulated minutes")
            ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.axvline(t / 60, color=INK2, lw=1, ls=":")
            helped = waiting = lost = 0
            for eid, r in recs.items():
                if r["onset_s"] > t:
                    continue
                s = r["assistance_start_s"]
                if r["outcome"] == "expired" and expiry[eid] <= t:
                    lost += 1
                    ax.plot(expiry[eid] / 60, len(ops), marker="X", ms=11, color=RED, ls="none")
                elif s is None or s > t:
                    waiting += 1
                else:
                    helped += 1
                    y, e = ops.index(r["operator_id"]), min(ends[eid], t)
                    ax.barh(y, (e - s) / 60, left=s / 60, height=0.6, color=COLOR[m],
                            alpha=SEV_ALPHA[r["severity"]], edgecolor="white", lw=1.5)
                    ax.text((s + e) / 120, y, r["severity"][:4], ha="center", va="center", fontsize=7,
                            color="white" if SEV_ALPHA[r["severity"]] > 0.7 else INK)
            ax.text(0.2, len(ops), "ran out of time →", va="center", fontsize=8, color=RED)
            ax.set_title(f"{LABEL[m]}\nhelped {helped} · waiting {waiting} · ran out of time {lost}", loc="left")
        fig.suptitle(f"Minute {t / 60:4.1f}: {load_n} real emergency flights, {pool} tired experts "
                     "(darker bar = more severe)", x=0.01, ha="left", fontweight="bold")

    frames = list(np.arange(0, t_end + step_s, step_s)) + [t_end] * fps * 3   # hold the last frame 3 s
    return _write(fig, draw, frames, out / "anim_allocation.gif", fps)


def anim_advisory(cfg: dict, out: Path, flight_id="EZY64VZ_20181209", sub=4, fps=8) -> Path:
    """The real flight flies its real track; advice is re-computed every minute, low vs critical severity."""
    em, ap = load("emergencies").set_index("flight_id"), load("airports").set_index("ident")
    f = em.loc[flight_id].to_dict() | {"flight_id": flight_id}
    wx = pd.read_csv(RAW.parent / "processed" / "weather.csv")
    w = wx[wx["flight_id"] == flight_id].drop_duplicates("ident").set_index("ident")
    tr = pd.read_parquet(RAW / "squawk7700_trajectories.parquet.gz", filters=[("flight_id", "==", flight_id)],
                         columns=["timestamp", "latitude", "longitude", "altitude"]).dropna()
    after = tr[tr["timestamp"] >= f["onset_utc"]]
    plans = {s: replay(after, f, ap.reset_index(), w, s, 0.25, cfg) for s in ("low", "critical")}
    o = options(f["onset_lat"], f["onset_lon"], f["onset_altitude_ft"], f, ap.reset_index(), w, cfg)
    div = o[o["option"] != "CONTINUE"]
    pos = after.set_index("timestamp").sort_index()[["latitude", "longitude"]]
    pos = pos[~pos.index.duplicated()]
    times = pd.DatetimeIndex(np.linspace(plans["low"]["t"].iat[0].value, plans["low"]["t"].iat[-1].value,
                                         (len(plans["low"]) - 1) * sub + 1)).tz_localize(pos.index.tz)
    pts = pos.reindex(pos.index.union(times)).interpolate("time").loc[times]
    lat0, lon0 = f["onset_lat"], f["onset_lon"]
    box = (lon0 - 4.5, lon0 + 4.5, lat0 - 2.8, lat0 + 2.8)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    fig.subplots_adjust(top=0.86, bottom=0.12, left=0.05, right=0.99, wspace=0.05)
    keys = [plt.Line2D([], [], marker="*", ms=12, color=RED, ls="none", label="7700 call (real)"),
            plt.Line2D([], [], marker="o", ms=8, color=INK, ls="none", label="Aircraft (real track)"),
            plt.Line2D([], [], marker="o", ms=6, color=COLOR["severity_first"], ls="none", label="Airport options"),
            plt.Line2D([], [], color=COLOR["adaptive"], lw=2, ls="--", label="Current advice")]
    fig.legend(handles=keys, loc="lower right", ncol=4, frameon=False, fontsize=9)

    def draw(k):
        now = pts.index[k]
        for ax, (sev, plan) in zip(axes, plans.items()):
            ax.clear()
            ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
            ax.set_aspect(1 / np.cos(np.radians(lat0))); ax.grid(True, color=GRID, lw=0.8)
            ax.plot(pos["longitude"], pos["latitude"], color=GRID, lw=1.5)
            ax.scatter(div["longitude_deg"], div["latitude_deg"], s=40, color=COLOR["severity_first"],
                       edgecolor="white", lw=1, zorder=3)
            flown = pts.iloc[: k + 1]
            ax.plot(flown["longitude"], flown["latitude"], color=INK2, lw=2)
            ax.plot(lon0, lat0, marker="*", ms=14, color=RED, ls="none")
            lat, lon = pts.iloc[k]
            ax.plot(lon, lat, marker="o", ms=10, color=INK, zorder=6)
            held = plan[plan["t"] <= now]["held"].iat[-1]
            tgt = f["destination"] if held == "CONTINUE" else held.split(":")[-1]
            name = ap.loc[tgt, "name"].replace(" Airport", "") if tgt in ap.index else tgt
            if tgt in ap.index:
                tl, tn = ap.loc[tgt, ["latitude_deg", "longitude_deg"]]
                ax.plot([lon, tn], [lat, tl], color=COLOR["adaptive"], lw=2, ls="--", zorder=5)
                ax.scatter(tn, tl, s=300, facecolor="none", edgecolor=COLOR["adaptive"], lw=2.5, zorder=5)
            verb = "CONTINUE to" if held == "CONTINUE" else "DIVERT to"
            ax.set_title(f"If severity = {sev}\nAdvice: {verb} {name}", loc="left", color=INK)
        mins = (now - pts.index[0]).total_seconds() / 60
        fig.suptitle(f"Real flight {f['callsign']} ({f['typecode']}), {mins:4.1f} min after the 7700 call: "
                     "advice re-checked every minute", x=0.01, ha="left", fontweight="bold")

    frames = list(range(len(pts))) + [len(pts) - 1] * fps * 3
    return _write(fig, draw, frames, out / "anim_advisory.gif", fps)


def _write(fig, draw, frames, path: Path, fps: int) -> Path:
    fig.text(0.01, 0.01, "Severity, ratings and timing are synthetic. Simulation only, not an operational tool.",
             fontsize=8, color=INK2)
    FuncAnimation(fig, draw, frames=frames).save(path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return path


def make_all(cfg: dict, root: Path) -> list[Path]:
    out = root / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return [anim_allocation(cfg, out), anim_advisory(cfg, out)]
