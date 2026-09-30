"""Base-station antenna gain: 3GPP element pattern and an 8-element vertical array."""

import numpy as np

ELEMENTS = 8
SPACING_WAVELENGTHS = 0.8
ELEMENT_GAIN_DBI = 8


def bs_gain_db(dx, dy, dz, azimuth_deg, tilt_deg):
    """Gain towards a user at offset (dx, dy, dz) from the antenna, in dB."""
    phi = (np.degrees(np.arctan2(dy, dx)) - azimuth_deg + 180) % 360 - 180
    horizontal = -np.minimum(12 * (phi / 65) ** 2, 30)

    # Depression angle: positive when the user is below the antenna.
    theta = np.degrees(np.arctan2(-dz, np.hypot(dx, dy)))
    vertical = -np.minimum(12 * (theta / 65) ** 2, 30)
    element = np.maximum(horizontal + vertical, -30)

    psi = 2 * np.pi * SPACING_WAVELENGTHS * (np.sin(np.radians(theta)) - np.sin(np.radians(tilt_deg)))
    array_factor = np.abs(sum(np.exp(1j * n * psi) for n in range(ELEMENTS))) / ELEMENTS
    array_gain = 20 * np.log10(np.maximum(array_factor, 1e-4)) + 10 * np.log10(ELEMENTS)

    return ELEMENT_GAIN_DBI + element + array_gain
