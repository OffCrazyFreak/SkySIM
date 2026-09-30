"""Labelled datasets: ground users (label 0) and drones (label 1)."""

import numpy as np

from skysim.reports import reports
from skysim.scenarios import SCENARIOS

DRONE_HEIGHTS_M = [15, 30, 60, 120, 300]
FLOOR_HEIGHT_M = 3
GROUND_HEIGHT_M = 1.5
URBAN_FLOORS = range(1, 9)
TALL_BUILDING_FLOORS = (9, 10, 11)


def floor_height(floor: int) -> float:
    return FLOOR_HEIGHT_M * (floor - 1) + GROUND_HEIGHT_M


def dataset(
    rng: np.random.Generator, scenario_name: str, drones_per_height: int, k: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, labels and a tag per user ('ground', 'indoor' or 'd<height>').

    Ground users match the total number of drones. Rural indoor users stay at ground
    level, as in TR 38.901.
    """
    sc = SCENARIOS[scenario_name]
    n_ground = drones_per_height * len(DRONE_HEIGHTS_M)
    n_indoor = int(n_ground * sc.indoor_share)

    features = [reports(rng, scenario_name, GROUND_HEIGHT_M, n_ground - n_indoor, k=k)]
    labels = [0] * (n_ground - n_indoor)
    tags = ["ground"] * (n_ground - n_indoor)

    floors = (
        rng.integers(URBAN_FLOORS.start, URBAN_FLOORS.stop, n_indoor) if sc.urban else np.ones(n_indoor, int)
    )
    for floor in URBAN_FLOORS:
        count = int((floors == floor).sum())
        if count:
            features.append(reports(rng, scenario_name, floor_height(floor), count, indoor=True, k=k))
            labels += [0] * count
            tags += ["indoor"] * count

    for height in DRONE_HEIGHTS_M:
        features.append(reports(rng, scenario_name, height, drones_per_height, k=k))
        labels += [1] * drones_per_height
        tags += [f"d{height}"] * drones_per_height

    return np.vstack(features), np.array(labels), np.array(tags)


def tall_building_users(rng: np.random.Generator, scenario_name: str, n: int, k: int = 1) -> np.ndarray:
    """Indoor users on floors 9 to 11, never used for training."""
    return np.vstack(
        [
            reports(rng, scenario_name, floor_height(floor), n // len(TALL_BUILDING_FLOORS), indoor=True, k=k)
            for floor in TALL_BUILDING_FLOORS
        ]
    )
