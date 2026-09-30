"""Network layouts from 3GPP TR 36.777, Table A.1-1."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str
    isd_m: float
    bs_height_m: float
    carrier_ghz: float
    bs_power_dbm: float
    tilt_deg: float
    indoor_share: float
    urban: bool


SCENARIOS = {
    "UMa": Scenario("UMa", isd_m=500, bs_height_m=25, carrier_ghz=2.0, bs_power_dbm=46, tilt_deg=10, indoor_share=0.8, urban=True),
    "RMa": Scenario("RMa", isd_m=1732, bs_height_m=35, carrier_ghz=0.8, bs_power_dbm=46, tilt_deg=6, indoor_share=0.5, urban=False),
    # 3.5 GHz lies outside the range TR 36.777 was calibrated for; used as an extrapolation.
    "UMa35": Scenario("UMa35", isd_m=500, bs_height_m=25, carrier_ghz=3.5, bs_power_dbm=46, tilt_deg=10, indoor_share=0.8, urban=True),
}

SECTOR_AZIMUTHS_DEG = (30, 150, 270)


def hex_sites(isd_m: float) -> np.ndarray:
    """19 site positions (two rings around a centre site) on a hexagonal grid."""
    axial = [(q, r) for q in range(-2, 3) for r in range(-2, 3) if abs(q + r) <= 2]

    return np.array([(isd_m * (q + r / 2), isd_m * r * np.sqrt(3) / 2) for q, r in axial])


def cells(isd_m: float) -> np.ndarray:
    """One row per cell: x, y, sector azimuth, site index."""
    return np.array(
        [(x, y, az, i) for i, (x, y) in enumerate(hex_sites(isd_m)) for az in SECTOR_AZIMUTHS_DEG]
    )
