"""Figures for the report and slides (D17): result charts + visual demo (timeline, map). PNG, 200 dpi."""
from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..advisory import advise, options, replay  # noqa: E402
from ..data.real import RAW, load  # noqa: E402
from ..simulation.engine import run  # noqa: E402
from ..simulation.scenarios import generate_scenario  # noqa: E402

# Fixed colour per method (validated categorical palette, fixed order, never cycled).
COLOR = {"adaptive": "#257de0", "fifo_fastest": "#f47230", "severity_first": "#00b894",
         "first_available": "#f2a600"}
LABEL = {"adaptive": "Ours (global matching)", "fifo_fastest": "First come, fastest helper",
         "severity_first": "Most urgent first", "first_available": "First available"}
METHODS = list(COLOR)  # milp is identical to adaptive (checked), so it is not drawn
INK, INK2, GRID, BEFORE = "#191919", "#666666", "#e6e6e6", "#b5b5b5"

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "axes.titlecolor": INK, "figure.dpi": 200})


def _save(fig, out: Path, name: str, note: str):
    fig.text(0.01, -0.04, note, fontsize=7.5, color=INK2, ha="left", va="top")
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out / name


def _hbars(ax, values: dict, fmt: str, title: str, better: str):
    names = list(values)[::-1]
    y = np.arange(len(names))
    ax.barh(y, [values[n] for n in names], color=[COLOR[n] for n in names], height=0.6, edgecolor="white", lw=2)
    for yi, n in zip(y, names):
        ax.text(values[n], yi, " " + format(values[n], fmt), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [LABEL[n] for n in names])
    ax.set_title(f"{title}\n", loc="left")
    ax.text(0, 1.02, better, transform=ax.transAxes, fontsize=8, color=INK2)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(values.values()) * 1.25 or 1)


def fig_methods(summary_by_load: pd.DataFrame, out: Path, tag: str):
    d = summary_by_load[(summary_by_load["variant"] == "default") & (summary_by_load["load"] == 30)].set_index("method")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"wspace": 0.9})
    _hbars(axes[0], {m: 100 * d.at[m, "critical_covered_before_deadline_rate_mean"] for m in METHODS}, ".1f",
           "Critical planes helped in time (%)", "higher is better")
    _hbars(axes[1], {m: d.at[m, "expired_count_mean"] for m in METHODS}, ".2f",
           "Planes that ran out of time (per run)", "lower is better")
    _hbars(axes[2], {m: d.at[m, "workload_cv_mean"] for m in METHODS}, ".2f",
           "Workload unevenness (CV)", "lower = fairer")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle(f"Heavy load: 30 emergencies in 30 min, {tag} data (mean of 90 runs per method)",
                 x=0.01, ha="left", fontweight="bold", y=1.08)
    return _save(fig, out, f"methods_heavy_load_{tag}.png",
                 "Severity, ratings, latency, timing, deadlines and durations are synthetic. Simulation only.")


def fig_load_curve(summary_by_load: pd.DataFrame, out: Path, tag: str):
    d = summary_by_load[summary_by_load["variant"] == "default"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in METHODS:
        s = d[d["method"] == m].sort_values("load")
        ax.plot(s["load"], s["expired_count_mean"], color=COLOR[m], lw=2, marker="o", ms=6, label=LABEL[m])
    ax.set_xticks([5, 15, 30])
    ax.set_xlabel("Emergencies in 30 minutes")
    ax.set_ylabel("Planes that ran out of time (per run)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title(f"More emergencies, more planes left unserved ({tag} data)", loc="left")
    return _save(fig, out, f"load_curve_{tag}.png", "Lower is better. Mean over pools 10/30/50, 3 fatigue levels, 10 seeds. Ours and most-urgent-first overlap.")


def fig_critical_by_experts(runs: pd.DataFrame, out: Path):
    """Part A, 30 emergencies: critical planes helped in time, per number of experts and method."""
    d = runs[(runs["variant"] == "default") & (runs["load"] == 30)]
    t = 100 * d.groupby(["pool", "method"])["critical_covered_before_deadline_rate"].mean().unstack()
    n = int(d.groupby(["pool", "method"]).size().max())
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(t))
    for k, m in enumerate(["adaptive", "severity_first", "fifo_fastest", "first_available"]):
        pos = x + (k - 1.5) * 0.2
        ax.bar(pos, t[m], 0.2, color=COLOR[m], edgecolor="white", lw=2, label=LABEL[m])
        for xi, v in zip(pos, t[m]):
            ax.text(xi, v + 1, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, t.index)
    ax.set_xlabel("Number of experts")
    ax.set_ylabel("Critical aircraft helped in time (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    ax.set_title("Critical aircraft helped in time, 30 emergencies in 30 minutes", loc="left", pad=28)
    return _save(fig, out, "critical_by_experts.png",
                 f"Higher is better. Each bar = mean of {n} runs (3 fatigue levels x 10 seeds), real flights. "
                 "Severity, ratings, latency, timing and deadlines are synthetic. Simulation only.")


def _advisory_onset(cfg, sev_seed=0):
    rng = np.random.default_rng(sev_seed)
    em, ap = load("emergencies"), load("airports")
    wx = pd.read_csv(RAW.parent / "processed" / "weather.csv")
    names = list(cfg["severity_distribution"])
    p = np.array(list(cfg["severity_distribution"].values()), float)
    sev = rng.choice(names, size=len(em), p=p / p.sum())
    rows = []
    for k, f in enumerate(em.to_dict("records")):
        w = wx[wx["flight_id"] == f["flight_id"]].drop_duplicates("ident").set_index("ident")
        o = options(f["onset_lat"], f["onset_lon"], f["onset_altitude_ft"], f, ap, w, cfg)
        rows.append((str(sev[k]), advise(o, f["aircraft_family"], str(sev[k]), 0.25, cfg).recommendation))
    return pd.DataFrame(rows, columns=["severity", "rec"])


def fig_advisory_fix(cfg: dict, out: Path):
    """Before (one weight set, no continuity goal) vs after (per-severity weights). Recomputed, not hard-coded."""
    old = copy.deepcopy(cfg)
    single = {"time": 0.40, "runway": 0.20, "weather": 0.15, "data": 0.15, "load": 0.10, "continuity": 0.0}
    old["advisory"]["weights"] = {s: single for s in cfg["advisory"]["weights"]}
    order = ["critical", "high", "medium", "unknown", "low"]
    res = {}
    for name, c in (("before", old), ("after", cfg)):
        d = _advisory_onset(c)
        res[name] = d.assign(cont=d["rec"] == "CONTINUE").groupby("severity")["cont"].mean().reindex(order) * 100
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(order))
    for k, (name, col) in enumerate((("before", BEFORE), ("after", COLOR["adaptive"]))):
        bars = ax.bar(x + (k - 0.5) * 0.36, res[name], 0.34, color=col, edgecolor="white", lw=2,
                      label="Before: one weight set" if name == "before" else "After: weights per danger level")
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}%",
                    ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [o.capitalize() for o in order])
    ax.set_xlabel("Danger level (synthetic)")
    ax.set_ylabel("Advice = CONTINUE (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Landing advisor: danger level now changes the advice", loc="left")
    return _save(fig, out, "advisory_before_after.png", "832 real 7700 flights, advice at emergency onset. Simulation only.")


def fig_hysteresis(per_flight: pd.DataFrame, out: Path):
    vals = {"Without the 0.1 rule": per_flight["switches_raw"].mean(),
            "With the 0.1 rule": per_flight["switches_hysteresis"].mean()}
    fig, ax = plt.subplots(figsize=(6, 2.7))
    fig.subplots_adjust(bottom=0.2)   # room for the axis name above the note
    y = [1, 0]
    ax.barh(y, list(vals.values()), color=[BEFORE, COLOR["adaptive"]], height=0.55, edgecolor="white", lw=2)
    for yi, v in zip(y, vals.values()):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, list(vals))
    ax.set_xlim(0, max(vals.values()) * 1.3)
    ax.set_xlabel("Average recommendation changes per flight")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Advice changes per flight while replaying the real track", loc="left")
    return _save(fig, out, "advisory_hysteresis.png", f"Mean over {per_flight['switches_raw'].count():,} replays of flights with an expert "
                 f"({per_flight['seed'].nunique()} seeds), re-advised every minute for up to 30 minutes.")


def fig_timeline(cfg: dict, out: Path, seed=7, load_n=15, pool=10):
    """Gantt chart of one real-data scenario: who helped which plane, and when (D17 visual demo)."""
    real = dict(cfg, fatigue_source="survey", flight_source="opensky")
    sc = generate_scenario(load_n, pool, "high", seed, real)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True, sharex=True)
    sev_alpha = {"critical": 1.0, "high": 0.8, "medium": 0.6, "unknown": 0.6, "low": 0.4}
    for ax, m in zip(axes, ("adaptive", "fifo_fastest")):
        res = run(sc, m, real)
        ops = sorted(o.operator_id for o in res.operators)
        for eid, r in res.records.items():
            if r["operator_id"] is None:
                continue
            y = ops.index(r["operator_id"])
            end = next(h["end_s"] for o in res.operators for h in o.history if h["emergency_id"] == eid)
            ax.barh(y, (end - r["assistance_start_s"]) / 60, left=r["assistance_start_s"] / 60, height=0.6,
                    color=COLOR[m], alpha=sev_alpha[r["severity"]], edgecolor="white", lw=1.5)
            ax.text((r["assistance_start_s"] + end) / 120, y, r["severity"][:4], ha="center", va="center",
                    fontsize=6.5, color="white" if sev_alpha[r["severity"]] > 0.7 else INK)
        miss = [e for e, r in res.records.items() if r["outcome"] == "expired"]
        ax.set_yticks(range(len(ops)), ops)
        ax.set_xlabel("Simulated minutes")
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{LABEL[m]}: {len(miss)} plane(s) ran out of time", loc="left")
    fig.suptitle(f"Who helped whom: {load_n} real emergency flights, {pool} operators, high fatigue (seed {seed})",
                 x=0.01, ha="left", fontweight="bold", y=1.02)
    return _save(fig, out, "demo_timeline.png",
                 "Each bar = one operator helping one plane; darker = more severe; label = severity. Simulation only.")


def _map_panel(ax, f, o, adv, ap, tr, cfg, severity):
    rmin = cfg["advisory"]["min_runway_ft"][f["aircraft_family"]]
    lat0, lon0 = f["onset_lat"], f["onset_lon"]
    box = (lon0 - 4.5, lon0 + 4.5, lat0 - 2.8, lat0 + 2.8)
    t = tr[tr["longitude"].between(box[0], box[1]) & tr["latitude"].between(box[2], box[3])]
    ax.plot(t["longitude"], t["latitude"], color=INK2, lw=1.5, label="Real track (OpenSky)")
    ax.plot(lon0, lat0, marker="*", ms=16, color="#ec4647", ls="none", label="Emergency (7700) starts")
    div = o[o["option"] != "CONTINUE"]
    short = div["longest_runway_ft"] < rmin
    ax.scatter(div.loc[~short, "longitude_deg"], div.loc[~short, "latitude_deg"], s=55, color=COLOR["severity_first"],
               edgecolor="white", lw=1.5, zorder=3, label="Airport option")
    ax.scatter(div.loc[short, "longitude_deg"], div.loc[short, "latitude_deg"], s=55, marker="x", color=INK2,
               zorder=3, label=f"Excluded: runway < {rmin:,} ft")
    rec = adv.recommendation
    target = f["destination"] if rec == "CONTINUE" else rec.split(":")[-1]
    tg = ap[ap["ident"] == target]
    for r in div.itertuples():
        if r.ident != target:
            ax.annotate(r.ident, (r.longitude_deg, r.latitude_deg), xytext=(4, 4), textcoords="offset points",
                        fontsize=6.5, color=INK2)
    if len(tg):
        name = tg["name"].iat[0].replace(" Airport", "")
        ax.scatter(tg["longitude_deg"], tg["latitude_deg"], s=320, facecolor="none", edgecolor=COLOR["adaptive"],
                   lw=2.5, zorder=4, label="Advice")
        ax.annotate(f"{rec if rec == 'CONTINUE' else 'DIVERT'}: {name}", (tg["longitude_deg"].iat[0],
                    tg["latitude_deg"].iat[0]), xytext=(10, -14), textcoords="offset points", fontsize=8.5,
                    fontweight="bold", color=COLOR["adaptive"])
    land = ap[ap["ident"] == f["landing"]]
    if len(land):
        ax.scatter(land["longitude_deg"], land["latitude_deg"], s=110, marker="s", facecolor="none", edgecolor=INK,
                   lw=1.5, zorder=5, label="Real landing")
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
    ax.set_aspect(1 / np.cos(np.radians(lat0)))
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_xlabel("Longitude")
    why = adv.reasons
    ax.set_title(f"If severity = {severity}\n", loc="left")
    ax.text(0, 1.015, f"time {why.get('time_min')} min · excluded {sum(adv.excluded.values())} · score {adv.score}",
            transform=ax.transAxes, fontsize=8, color=INK2)


def fig_map(cfg: dict, out: Path, flight_id="EZY64VZ_20181209"):
    """One real flight, advised twice: as a low-danger case and as a critical case."""
    em, ap = load("emergencies").set_index("flight_id"), load("airports")
    f = em.loc[flight_id].to_dict() | {"flight_id": flight_id}
    wx = pd.read_csv(RAW.parent / "processed" / "weather.csv")
    w = wx[wx["flight_id"] == flight_id].drop_duplicates("ident").set_index("ident")
    tr = pd.read_parquet(RAW / "squawk7700_trajectories.parquet.gz", filters=[("flight_id", "==", flight_id)],
                         columns=["timestamp", "latitude", "longitude", "altitude"]).dropna()
    o = options(f["onset_lat"], f["onset_lon"], f["onset_altitude_ft"], f, ap, w, cfg)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    for ax, sev in zip(axes, ("low", "critical")):
        _map_panel(ax, f, o, advise(o, f["aircraft_family"], sev, 0.25, cfg), ap, tr, cfg, sev)
    axes[0].set_ylabel("Latitude")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Same real flight, two danger levels: {f['callsign']} ({f['typecode']}), "
                 f"{pd.Timestamp(f['onset_utc']):%d %b %Y %H:%M} UTC, destination {f['destination']}",
                 x=0.01, ha="left", fontweight="bold", y=1.0)
    return _save(fig, out, "demo_map.png", f"Options = passenger airports within {cfg['advisory']['radius_km']} km "
                 "at onset, with real runways and real weather. Severity is synthetic. Simulation only.")


def make_all(cfg: dict, root: Path) -> list[Path]:
    out = root / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    made = []
    p = root / "reports" / "results" / "real" / "summary_by_load.csv"
    if p.exists():
        s = pd.read_csv(p)
        made += [fig_methods(s, out, "real"), fig_load_curve(s, out, "real")]
    p = root / "reports" / "results" / "real" / "runs.csv"
    if p.exists():
        made.append(fig_critical_by_experts(pd.read_csv(p), out))
    pf = root / "reports" / "results" / "advisory" / "per_flight.csv"
    if pf.exists():
        made.append(fig_hysteresis(pd.read_csv(pf), out))
    made += [fig_advisory_fix(cfg, out), fig_timeline(cfg, out), fig_map(cfg, out)]
    return made
