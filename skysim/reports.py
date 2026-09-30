"""Simulated measurement reports and the six detection features."""

import numpy as np

from skysim.antenna import bs_gain_db
from skysim.channel import (
    building_entry_loss_db,
    los_probability_aerial,
    los_probability_ground,
    path_loss_db,
    uses_aerial_model,
)
from skysim.scenarios import SCENARIOS, cells

FEATURES = [
    "Serving RSRP",
    "RSRP gap top-2",
    "Std of top-8 RSRP",
    "RSSI",
    "Cells within 6 dB",
    "SINR",
]

REPORTED_CELLS = 8
RESOURCE_ELEMENTS = 600
SUBCARRIER_HZ = 15e3
UE_NOISE_FIGURE_DB = 9
MEASUREMENT_ERROR_DB = 1.0
INDOOR_LOSS_STD_DB = 4.4
MAX_INDOOR_DISTANCE_M = 25
MIN_DISTANCE_M = 10


def _features(rsrp_dbm: np.ndarray) -> np.ndarray:
    """Six features per report from the RSRP of every cell."""
    ranked = -np.sort(-rsrp_dbm, axis=1)
    noise_dbm = -174 + 10 * np.log10(SUBCARRIER_HZ) + UE_NOISE_FIGURE_DB
    linear = 10 ** (ranked / 10)

    # RSSI (per resource block, 12 subcarriers, TS 36.214) and SINR include every cell,
    # not only the reported ones.
    rssi = 10 * np.log10(12 * (linear.sum(axis=1) + 10 ** (noise_dbm / 10)))
    sinr = ranked[:, 0] - 10 * np.log10(linear[:, 1:].sum(axis=1) + 10 ** (noise_dbm / 10))

    reported = ranked[:, :REPORTED_CELLS]
    within_6_db = (reported >= reported[:, [0]] - 6).sum(axis=1)

    return np.column_stack(
        [reported[:, 0], reported[:, 0] - reported[:, 1], reported.std(axis=1), rssi, within_6_db, sinr]
    )


def reports(
    rng: np.random.Generator,
    scenario_name: str,
    height_m: float,
    n: int,
    indoor: bool = False,
    k: int = 1,
    step_m: float = 25.0,
) -> np.ndarray:
    """Features of k consecutive reports for n users at one height, shape (n, k, features).

    Users move step_m between reports. Line-of-sight state and shadowing are redrawn for
    every report (TR 36.777 A.2.4 redraws shadowing every 25 m), which makes the reports
    independent and is optimistic compared with a real network.
    """
    sc = SCENARIOS[scenario_name]
    cell = cells(sc.isd_m)
    site = cell[:, 3].astype(int)
    n_sites = site.max() + 1
    aerial = uses_aerial_model(sc.urban, height_m)

    radius = sc.isd_m * np.sqrt(rng.random(n))
    angle = rng.random(n) * 2 * np.pi
    heading = rng.random(n) * 2 * np.pi

    out = []
    for step in range(k):
        x = radius * np.cos(angle) + step * step_m * np.cos(heading)
        y = radius * np.sin(angle) + step * step_m * np.sin(heading)

        dx = x[:, None] - cell[None, :, 0]
        dy = y[:, None] - cell[None, :, 1]
        dz = height_m - sc.bs_height_m
        d2d = np.maximum(np.hypot(dx, dy), MIN_DISTANCE_M)
        d3d = np.sqrt(d2d**2 + dz**2)

        # Line of sight and shadowing are drawn per site and shared by its three sectors.
        p_los = (
            los_probability_aerial(sc.urban, d2d, height_m)
            if aerial
            else los_probability_ground(sc.urban, d2d, height_m)
        )
        los = rng.random((n, n_sites))[:, site] < p_los
        loss, (sigma_los, sigma_nlos) = path_loss_db(
            sc.urban, d3d, height_m, sc.bs_height_m, sc.carrier_ghz, los
        )
        shadowing = rng.normal(0, 1, (n, n_sites))[:, site]
        loss = loss + np.where(los, sigma_los, sigma_nlos) * shadowing

        if indoor:
            loss = (
                loss
                + building_entry_loss_db(sc.carrier_ghz)
                + 0.5 * MAX_INDOOR_DISTANCE_M * rng.random((n, 1))
                + rng.normal(0, INDOOR_LOSS_STD_DB, (n, 1))
            )

        gain = bs_gain_db(dx, dy, np.full_like(dx, dz), cell[None, :, 2], sc.tilt_deg)
        rsrp = sc.bs_power_dbm - 10 * np.log10(RESOURCE_ELEMENTS) + gain - loss
        rsrp = rsrp + rng.normal(0, MEASUREMENT_ERROR_DB, rsrp.shape)

        out.append(_features(rsrp))

    return np.stack(out, axis=1)
