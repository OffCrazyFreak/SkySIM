"""Noise-limited monostatic radar range of a base station sensing a small drone (ISAC)."""

import numpy as np

BOLTZMANN = 1.380649e-23
REFERENCE_TEMPERATURE_K = 290

# 3GPP TR 38.901 V19.2.0, Table 7.9.2.1-1: mean RCS of a small UAV.
SMALL_UAV_RCS_DBSM = -12.81

# Required SNR for 90% detection at a 1e-6 false-alarm probability.
REQUIRED_SNR_DB = {"Sw0": 13.1, "Sw1": 21.1}
INTEGRATION_GAINS_DB = (20, 30, 40)

BASE_STATIONS = {
    # 240 W with 25 dBi gain (Huawei AAU5639w datasheet).
    "3.5 GHz macro (78.8 dBm EIRP, 25 dBi)": dict(eirp_dbm=78.8, rx_gain_dbi=25, fc_ghz=3.5, bw_hz=100e6, nf_db=5),
    "26 GHz mmWave (62 dBm EIRP, 25 dBi)": dict(eirp_dbm=62, rx_gain_dbi=25, fc_ghz=26, bw_hz=400e6, nf_db=7),
}


def max_range_m(eirp_dbm, rx_gain_dbi, fc_ghz, bw_hz, nf_db, snr_db, integration_db, rcs_dbsm=SMALL_UAV_RCS_DBSM):
    wavelength = 3e8 / (fc_ghz * 1e9)
    eirp_w = 10 ** ((eirp_dbm - 30) / 10)
    noise_w = BOLTZMANN * REFERENCE_TEMPERATURE_K * bw_hz * 10 ** (nf_db / 10)
    snr = 10 ** ((snr_db - integration_db) / 10)

    return (
        eirp_w * 10 ** (rx_gain_dbi / 10) * wavelength**2 * 10 ** (rcs_dbsm / 10)
        / ((4 * np.pi) ** 3 * noise_w * snr)
    ) ** 0.25


def range_table_km():
    return {
        name: {
            f"{target} {gain} dB": float(max_range_m(snr_db=snr, integration_db=gain, **bs) / 1e3)
            for target, snr in REQUIRED_SNR_DB.items()
            for gain in INTEGRATION_GAINS_DB
        }
        for name, bs in BASE_STATIONS.items()
    }
