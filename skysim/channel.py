"""Line-of-sight probability, path loss and shadow fading.

Aerial users follow 3GPP TR 36.777 Annex B, ground users TR 38.901.
The urban model switches to the aerial tables above 22.5 m, the rural one above 10 m.
"""

import numpy as np

URBAN_AERIAL_FROM_M = 22.5
RURAL_AERIAL_FROM_M = 10.0

# Default rural street width and building height from TR 38.901 Table 7.4.1-1.
RURAL_STREET_WIDTH_M = 20
RURAL_BUILDING_HEIGHT_M = 5


def uses_aerial_model(urban: bool, height_m: float) -> bool:
    return height_m > (URBAN_AERIAL_FROM_M if urban else RURAL_AERIAL_FROM_M)


def los_probability_ground(urban: bool, d2d, height_m):
    if urban:
        c = 0 if height_m <= 13 else ((height_m - 13) / 10) ** 1.5
        p = np.where(
            d2d <= 18,
            1,
            (18 / d2d + np.exp(-d2d / 63) * (1 - 18 / d2d))
            * (1 + c * 1.25 * (d2d / 100) ** 3 * np.exp(-d2d / 150)),
        )
    else:
        p = np.where(d2d <= 10, 1, np.exp(-(d2d - 10) / 1000))

    return np.clip(p, 0, 1)


def los_probability_aerial(urban: bool, d2d, height_m):
    """TR 36.777 Table B-1."""
    if urban:
        if height_m > 100:
            return np.ones_like(d2d)
        p1 = 4300 * np.log10(height_m) - 3800
        d1 = max(460 * np.log10(height_m) - 700, 18)
    else:
        if height_m > 40:
            return np.ones_like(d2d)
        p1 = max(15021 * np.log10(height_m) - 16053, 1000)
        d1 = max(1350.8 * np.log10(height_m) - 1602, 18)

    return np.where(d2d <= d1, 1, d1 / d2d + np.exp(-d2d / p1) * (1 - d1 / d2d))


def path_loss_db(urban: bool, d3d, height_m, bs_height_m, fc_ghz, los):
    """Path loss for each link plus the (LoS, NLoS) shadow-fading std in dB."""
    free_space = 20 * np.log10(40 * np.pi * fc_ghz / 3)
    aerial = uses_aerial_model(urban, height_m)
    w, hb = RURAL_STREET_WIDTH_M, RURAL_BUILDING_HEIGHT_M

    if urban and not aerial:
        # TR 38.901 UMa, breakpoint distance ignored.
        los_pl = 28 + 22 * np.log10(d3d) + 20 * np.log10(fc_ghz)
        nlos_pl = np.maximum(
            los_pl, 13.54 + 39.08 * np.log10(d3d) + 20 * np.log10(fc_ghz) - 0.6 * (height_m - 1.5)
        )
        sigma = (4, 6)
    elif urban:
        los_pl = 28 + 22 * np.log10(d3d) + 20 * np.log10(fc_ghz)
        nlos_pl = -17.5 + (46 - 7 * np.log10(height_m)) * np.log10(d3d) + free_space
        sigma = (4.64 * np.exp(-0.0066 * height_m), 6)
    elif not aerial:
        # TR 38.901 RMa.
        los_pl = (
            20 * np.log10(40 * np.pi * d3d * fc_ghz / 3)
            + min(0.03 * hb**1.72, 10) * np.log10(d3d)
            - min(0.044 * hb**1.72, 14.77)
            + 0.002 * np.log10(hb) * d3d
        )
        nlos_pl = np.maximum(
            los_pl,
            161.04
            - 7.1 * np.log10(w)
            + 7.5 * np.log10(hb)
            - (24.37 - 3.7 * (hb / bs_height_m) ** 2) * np.log10(bs_height_m)
            + (43.42 - 3.1 * np.log10(bs_height_m)) * (np.log10(d3d) - 3)
            + 20 * np.log10(fc_ghz)
            - (3.2 * np.log10(11.75 * height_m) ** 2 - 4.97),
        )
        sigma = (4, 8)
    else:
        los_pl = np.maximum(23.9 - 1.8 * np.log10(height_m), 20) * np.log10(d3d) + free_space
        nlos_pl = np.maximum(los_pl, -12 + (35 - 5.3 * np.log10(height_m)) * np.log10(d3d) + free_space)
        sigma = (4.2 * np.exp(-0.0046 * height_m), 6)

    return np.where(los, los_pl, nlos_pl), sigma


def building_entry_loss_db(fc_ghz: float) -> float:
    """TR 38.901 low-loss building model (30% glass, 70% concrete)."""
    glass = 2 + 0.2 * fc_ghz
    concrete = 5 + 4 * fc_ghz

    return 5 - 10 * np.log10(0.3 * 10 ** (-glass / 10) + 0.7 * 10 ** (-concrete / 10))
