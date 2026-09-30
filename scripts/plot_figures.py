"""Draw the four paper figures from results/results.json and the OpenStreetMap data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "results.json"
OSM = ROOT / "data" / "osm"
FIGURES = ROOT / "figures"

from skysim.dataset import DRONE_HEIGHTS_M, GROUND_HEIGHT_M
from skysim.experiments import REPORT_COUNTS as REPORT_COUNT_VALUES

HEIGHTS = [str(h) for h in [GROUND_HEIGHT_M] + DRONE_HEIGHTS_M]
DRONE_HEIGHTS = HEIGHTS[1:]
REPORT_COUNTS = [str(k) for k in REPORT_COUNT_VALUES]
APPROACH_EXTENSION_KM = 10

# Sensing radii from Table III: 3.5 GHz, fluctuating target, 20/30/40 dB integration gain.
RADAR_TABLE = "3.5 GHz macro (78.8 dBm EIRP, 25 dBi)"

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / name, dpi=300)
    plt.close(fig)


def log_height_axis(ax, ticks, labels):
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)


def features_by_height(results):
    stats = results["stats"]
    fig, (cells_ax, sinr_ax) = plt.subplots(1, 2, figsize=(3.4, 1.9))
    heights = [float(h) for h in HEIGHTS]

    for scenario, style, label in (("UMa", "-o", "Urban, 2 GHz"), ("RMa", "--s", "Rural, 0.8 GHz")):
        cells_ax.plot(heights, [stats[scenario][h]["cells6"] for h in HEIGHTS], style, ms=3, label=label)
        sinr_ax.plot(heights, [stats[scenario][h]["sinr"] for h in HEIGHTS], style, ms=3, label=label)

    for ax, ylabel in ((cells_ax, "Mean cells within 6 dB"), (sinr_ax, "Median SINR [dB]")):
        log_height_axis(ax, [1.5, 15, 60, 300], ["1.5", "15", "60", "300"])
        ax.set_xlabel("UE height [m]")
        ax.set_ylabel(ylabel)

    sinr_ax.legend(fontsize=5.5, loc="lower left")
    save(fig, "fig1_features.png")


def detection_by_height(results):
    per_height = results["E2"]
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    heights = [float(h) for h in DRONE_HEIGHTS]

    for model, style in (("Logistic regression", "-^"), ("Decision tree", "-s"), ("Random forest", "-o")):
        ax.plot(heights, [per_height["UMa"][model][h] for h in DRONE_HEIGHTS], style, ms=3, label=f"{model}, urban")
    ax.plot(
        heights,
        [per_height["RMa"]["Random forest"][h] for h in DRONE_HEIGHTS],
        "--o",
        ms=3,
        color="gray",
        label="Random forest, rural",
    )

    log_height_axis(ax, heights, DRONE_HEIGHTS)
    ax.set_xlabel("Drone height [m]")
    ax.set_ylabel("Detection probability\nat 1% false alarms")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=5.5, loc="lower right")
    save(fig, "fig2_detection.png")


def report_averaging(results):
    averaging = results["E4"]
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    counts = [int(k) for k in REPORT_COUNTS]

    ax.plot(counts, [averaging[k]["15"] for k in REPORT_COUNTS], "-o", ms=3, label="Drone at 15 m")
    ax.plot(counts, [averaging[k]["30"] for k in REPORT_COUNTS], "-s", ms=3, label="Drone at 30 m")

    ax.set_xscale("log", base=2)
    ax.set_xticks(counts)
    ax.set_xticklabels(REPORT_COUNTS)
    ax.set_xlabel("Number of combined measurement reports K")
    ax.set_ylabel("Detection prob.\nat 1% false alarms")
    ax.set_ylim(0, 1.03)
    ax.legend(fontsize=6)
    save(fig, "fig3_time.png")


def split_airport(results):
    """Fig. 4 and the share of the Split approach path within reach of mapped mobile sites."""
    radii_km = [round(results["B"][RADAR_TABLE][f"Sw1 {gain} dB"], 1) for gain in (20, 30, 40)]
    towers = pd.read_csv(OSM / "towers_LDSP.csv")
    runways = pd.read_csv(OSM / "runways.csv")
    runway = runways[runways.rwy == "05/23"].iloc[0]

    lat0, lon0 = (runway.lat1 + runway.lat2) / 2, (runway.lon1 + runway.lon2) / 2

    def to_km(lat, lon):
        return (
            (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)),
            (np.asarray(lat) - lat0) * 110.57,
        )

    mobile = towers[towers.tags.str.contains("mobile_phone", na=False)]
    other = towers[~towers.index.isin(mobile.index) & towers.tags.str.contains("tower:type=communication", na=False)]

    x1, y1 = to_km(runway.lat1, runway.lon1)
    x2, y2 = to_km(runway.lat2, runway.lon2)
    direction = np.array([x2 - x1, y2 - y1])
    direction /= np.linalg.norm(direction)
    start = np.array([x1, y1]) - direction * APPROACH_EXTENSION_KM
    end = np.array([x2, y2]) + direction * APPROACH_EXTENSION_KM

    mx, my = to_km(mobile.lat, mobile.lon)
    ox, oy = to_km(other.lat, other.lon)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot([start[0], end[0]], [start[1], end[1]], "k--", lw=0.8, label=f"Runway 05/23 + {APPROACH_EXTENSION_KM} km approach/departure paths")
    ax.plot([x1, x2], [y1, y2], "k-", lw=3)
    for x, y in zip(mx, my):
        ax.add_patch(plt.Circle((x, y), radii_km[0], color="tab:blue", alpha=0.12, lw=0))
    ax.plot(mx, my, "^", color="tab:blue", ms=4, label=f"Mapped mobile sites (OSM) with {radii_km[0]} km radius")
    ax.plot(ox, oy, "x", color="gray", ms=3, label="Other communication towers (OSM)")
    ax.set_aspect("equal")
    ax.set_xlim(-16, 16)
    ax.set_ylim(-12, 12)
    ax.set_xlabel("East [km]")
    ax.set_ylabel("North [km]")
    ax.legend(fontsize=5, loc="lower right")
    save(fig, "fig4_split.png")

    path = start + np.linspace(0, 1, 2000)[:, None] * (end - start)
    nearest = np.min(np.hypot(path[:, 0][:, None] - mx[None, :], path[:, 1][:, None] - my[None, :]), axis=1)
    for radius in radii_km:
        print(f"Approach path within {radius} km of a mapped mobile site: {(nearest <= radius).mean():.1%}")
    print(f"Mapped mobile sites: {len(mobile)}, path length: {np.linalg.norm(end - start):.1f} km")


def main():
    FIGURES.mkdir(exist_ok=True)
    results = json.loads(RESULTS.read_text())

    features_by_height(results)
    detection_by_height(results)
    report_averaging(results)
    split_airport(results)


if __name__ == "__main__":
    main()
