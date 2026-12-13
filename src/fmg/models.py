"""Model zoo. Hyperparameters follow paper Section 3.2 where stated; others are defaults."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

MODELS = ("LR", "RF", "HGB", "XGB", "LGB", "MLP")
NATIVE_NAN = ("HGB", "XGB", "LGB")


def build(name: str, seed: int, n_jobs: int = 2):
    if name == "LR":
        return LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=n_jobs)
    if name == "HGB":
        return HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    if name == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, eval_metric="logloss", random_state=seed,
                             n_jobs=n_jobs, verbosity=0)
    if name == "LGB":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100, random_state=seed, n_jobs=n_jobs, verbosity=-1)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(50, 30), max_iter=500, early_stopping=True,
                             random_state=seed)
    raise ValueError(name)
