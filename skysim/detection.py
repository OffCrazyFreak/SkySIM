"""Classifiers and the fixed false-alarm operating point."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FALSE_ALARM_RATE = 0.01
RANDOM_FOREST = "Random forest"


def random_forest():
    return RandomForestClassifier(300, min_samples_leaf=5, n_jobs=-1, random_state=0)


def classifiers():
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision tree": DecisionTreeClassifier(max_depth=6, random_state=0),
        RANDOM_FOREST: random_forest(),
    }


def threshold(ground_scores, rate=FALSE_ALARM_RATE):
    """Score above which exactly `rate` of ground users are flagged."""
    return np.quantile(ground_scores, 1 - rate)


def detection_rate(ground_scores, drone_scores, rate=FALSE_ALARM_RATE):
    return (drone_scores > threshold(ground_scores, rate)).mean()
