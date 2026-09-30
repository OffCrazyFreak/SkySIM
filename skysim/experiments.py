"""The experiments reported in the paper. Every function draws from the same generator,
so running them in the order of `run_all` reproduces results/results.json exactly."""

import numpy as np

from skysim.dataset import DRONE_HEIGHTS_M, GROUND_HEIGHT_M, dataset, tall_building_users
from skysim.detection import RANDOM_FOREST, classifiers, detection_rate, random_forest, threshold
from skysim.radar import range_table_km
from skysim.reports import FEATURES, reports

SEED = 2026
DRONES_PER_HEIGHT = 4000
FEATURE_SAMPLE = 3000
AVERAGING_DRONES_PER_HEIGHT = 3000
REPORT_COUNTS = (1, 2, 4, 8, 16)
TRANSFER_CASES = [("UMa", "RMa"), ("RMa", "UMa"), ("UMa", "UMa35")]
FEATURE_SUBSETS = [
    ("Cells within 6 dB only", [4]),
    ("RSRP gap + cells within 6 dB", [1, 4]),
    ("Rydén et al. set (serving RSRP, gap, std, RSSI)", [0, 1, 2, 3]),
    ("All six features", list(range(6))),
]


def single_report(features):
    return features[:, 0, :]


def rates_above(limit, scores, tags):
    """Share of drones at each height whose score exceeds `limit`."""
    return {str(h): float((scores[tags == f"d{h}"] > limit).mean()) for h in DRONE_HEIGHTS_M}


def per_height(ground_scores, scores, tags):
    return rates_above(threshold(ground_scores), scores, tags)


def feature_statistics(rng):
    """Fig. 1: how the measurements change with height."""
    stats = {}
    for scenario in ("UMa", "RMa"):
        stats[scenario] = {}
        for height in [GROUND_HEIGHT_M] + DRONE_HEIGHTS_M:
            f = single_report(reports(rng, scenario, height, FEATURE_SAMPLE))
            stats[scenario][str(height)] = dict(
                cells6=float(f[:, 4].mean()), sinr=float(np.median(f[:, 5])), rsrp=float(np.median(f[:, 0]))
            )

    return stats


def detection_per_height(rng):
    """Fig. 2 and the high-floor test. Returns results and the trained random forests."""
    results, forests = {}, {}
    for scenario in ("UMa", "RMa", "UMa35"):
        x_train, y_train, _ = dataset(rng, scenario, DRONES_PER_HEIGHT)
        x_test, y_test, tags = dataset(rng, scenario, DRONES_PER_HEIGHT)
        x_tall = single_report(tall_building_users(rng, scenario, FEATURE_SAMPLE))

        results[scenario] = {}
        for name, model in classifiers().items():
            model.fit(single_report(x_train), y_train)
            scores = model.predict_proba(single_report(x_test))[:, 1]
            ground = scores[y_test == 0]

            result = per_height(ground, scores, tags)
            result["tall_fa"] = float((model.predict_proba(x_tall)[:, 1] > threshold(ground)).mean())
            results[scenario][name] = result

            if name == RANDOM_FOREST:
                forests[scenario] = model

        results[scenario]["importance"] = dict(zip(FEATURES, map(float, forests[scenario].feature_importances_)))

    return results, forests


def transfer(rng, forests):
    """Table II, transfer rows: apply a detector, with its own threshold, in another scenario."""
    results = {}
    for train_scenario, test_scenario in TRANSFER_CASES:
        model = forests[train_scenario]
        x_test, y_test, tags = dataset(rng, test_scenario, DRONES_PER_HEIGHT)
        scores = model.predict_proba(single_report(x_test))[:, 1]

        # The threshold is set on fresh data from the training scenario, as an operator would.
        x_val, y_val, _ = dataset(rng, train_scenario, DRONES_PER_HEIGHT)
        val_scores = model.predict_proba(single_report(x_val))[:, 1]
        limit = threshold(val_scores[y_val == 0])

        result = {"fa": float((scores[y_test == 0] > limit).mean())}
        result.update(rates_above(limit, scores, tags))
        results[f"{train_scenario}->{test_scenario}"] = result

    return results


def report_averaging(rng, forest):
    """Fig. 3: average the forest's score over k consecutive reports of the same user."""
    results = {}
    for k in REPORT_COUNTS:
        x, y, tags = dataset(rng, "UMa", AVERAGING_DRONES_PER_HEIGHT, k=k)
        scores = forest.predict_proba(x.reshape(-1, x.shape[2]))[:, 1].reshape(x.shape[0], k).mean(axis=1)
        results[k] = per_height(scores[y == 0], scores, tags)

    return results


def feature_subsets(rng):
    """Table II, feature row: smaller feature sets in the urban scenario."""
    x_train, y_train, _ = dataset(rng, "UMa", DRONES_PER_HEIGHT)
    x_test, y_test, tags = dataset(rng, "UMa", DRONES_PER_HEIGHT)

    results = {}
    for label, columns in FEATURE_SUBSETS:
        model = random_forest().fit(x_train[:, 0, columns], y_train)
        scores = model.predict_proba(x_test[:, 0, columns])[:, 1]
        results[label] = per_height(scores[y_test == 0], scores, tags)

    return results


def run_all():
    rng = np.random.default_rng(SEED)
    stats = feature_statistics(rng)
    per_height_results, forests = detection_per_height(rng)

    return {
        "stats": stats,
        "E2": per_height_results,
        "E3": transfer(rng, forests),
        "E4": report_averaging(rng, forests["UMa"]),
        "E5": feature_subsets(rng),
        "B": range_table_km(),
    }
