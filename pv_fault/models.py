"""Modelli: gemello digitale (potenza attesa) e previsore di insorgenza guasti.

Per entrambi i compiti si confrontano più candidati; la scelta avviene SOLO sul
set di validazione dell'impianto di addestramento (vedi scripts/run_experiments.py).
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import FORECAST_FEATURES, TWIN_FEATURES


# ---------------------------------------------------------------------------
# Gemello digitale: P_NORM atteso dato meteo e ora
# ---------------------------------------------------------------------------
class PhysicalBaseline:
    """P = a * G * (1 + gamma * (Tmod - 25)) + b, con gamma tipico c-Si = -0.4 %/°C."""
    gamma = -0.004

    def _z(self, X):
        return (X["IRRADIATION"] * (1 + self.gamma * (X["MODULE_TEMPERATURE"] - 25))).to_frame()

    def fit(self, X: pd.DataFrame, y):
        self.lr = LinearRegression().fit(self._z(X), y)
        return self

    def predict(self, X: pd.DataFrame):
        return self.lr.predict(self._z(X))


class HybridTwin:
    """Modello fisico + LightGBM sul residuo (il ML corregge solo ciò che la fisica non spiega)."""

    def fit(self, X, y):
        self.phys = PhysicalBaseline().fit(X, y)
        self.ml = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=7,
                                min_child_samples=100, random_state=C.RANDOM_STATE,
                                deterministic=True, force_row_wise=True, verbose=-1)
        self.ml.fit(X[TWIN_FEATURES], np.asarray(y) - self.phys.predict(X))
        return self

    def predict(self, X):
        return self.phys.predict(X) + self.ml.predict(X[TWIN_FEATURES])


def _lgbm_twin():
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                         subsample=0.8, subsample_freq=1, random_state=C.RANDOM_STATE,
                         deterministic=True, force_row_wise=True, verbose=-1)


TWIN_CANDIDATES = {
    "fisico": PhysicalBaseline,
    "lightgbm": _lgbm_twin,
    "ibrido_fisico+lightgbm": HybridTwin,
}


def twin_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Solo istanti diurni etichettati NORMALE e con meteo completo."""
    ok = (df["LABEL"] == 0) & df[TWIN_FEATURES].notna().all(axis=1) & df["P_NORM"].notna()
    return df[ok]


def fit_twin(df: pd.DataFrame, kind: str = "ibrido_fisico+lightgbm"):
    rows = twin_training_rows(df)
    return TWIN_CANDIDATES[kind]().fit(rows[TWIN_FEATURES], rows["P_NORM"])


# ---------------------------------------------------------------------------
# Previsore di insorgenza: candidati
# ---------------------------------------------------------------------------
def classifier_candidates() -> dict:
    """Nome -> funzione che crea un classificatore non addestrato."""
    def logistic(c):
        return lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     LogisticRegression(C=c, max_iter=2000))

    def forest(cls, leaf, weight=None):
        return lambda: make_pipeline(SimpleImputer(strategy="median"), cls(
            n_estimators=300, min_samples_leaf=leaf, max_features="sqrt", class_weight=weight,
            n_jobs=-1, random_state=C.RANDOM_STATE))

    def lgbm(leaves, mcs):
        return lambda: LGBMClassifier(
            objective="multiclass", n_estimators=300, learning_rate=0.03, num_leaves=leaves,
            min_child_samples=mcs, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_lambda=1.0, random_state=C.RANDOM_STATE, deterministic=True, force_row_wise=True,
            verbose=-1)

    cands = {"logistica_C0.1": logistic(0.1), "logistica_C1": logistic(1.0)}
    for leaf in (20, 50, 100):
        cands[f"random_forest_leaf{leaf}"] = forest(RandomForestClassifier, leaf)
    cands["random_forest_leaf50_bil"] = forest(RandomForestClassifier, 50, "balanced_subsample")
    for leaf in (10, 20, 50):
        cands[f"extra_trees_leaf{leaf}"] = forest(ExtraTreesClassifier, leaf)
    for leaf in (20, 50):
        cands[f"extra_trees_leaf{leaf}_bil"] = forest(ExtraTreesClassifier, leaf, "balanced_subsample")
    for leaves, mcs in product((7, 15, 31), (50, 200)):
        cands[f"lightgbm_l{leaves}_m{mcs}"] = lgbm(leaves, mcs)
    return cands


class Forecaster:
    """Classificatore di insorgenza con la sua lista di feature, la calibrazione e la soglia.

    La calibrazione (Platt) riporta P(guasto elettrico) a una probabilità vera: senza,
    i modelli con pesi bilanciati danno valori gonfiati e poco leggibili.
    """

    def __init__(self, name: str, features: list, threshold: float | None = None,
                 calibration: tuple[float, float] | None = None):
        self.name, self.features = name, list(features)
        self.threshold, self.calibration = threshold, calibration

    def fit(self, samples: pd.DataFrame):
        # solo istanti in stato NORMALE: il modello impara l'insorgenza, non la durata
        s = samples[samples["STATE"] == 0]
        self.clf = classifier_candidates()[self.name]()
        self.clf.fit(s[self.features], s["TARGET"].astype(int))
        self.classes_ = np.asarray(self.clf.classes_).astype(int)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilità per tutte e 4 le classi (anche quelle non viste in addestramento)."""
        out = np.zeros((len(X), len(C.CLASS_NAMES)))
        out[:, self.classes_] = self.clf.predict_proba(X[self.features])
        if self.calibration is not None:
            raw = np.clip(out[:, 1] + out[:, 2], 1e-4, 1 - 1e-4)
            cal = calibrate(raw, self.calibration)
            out[:, [1, 2]] *= (cal / raw)[:, None]
            out[:, [0, 3]] *= ((1 - cal) / (1 - raw))[:, None]
        return out


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_calibration(y_bin, score) -> tuple[float, float]:
    """Platt scaling sul logit del punteggio: monotona, quindi non cambia l'ordinamento (né l'AP)."""
    lr = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(score)[:, None], np.asarray(y_bin).astype(int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def calibrate(score, calibration: tuple[float, float]) -> np.ndarray:
    a, b = calibration
    return 1 / (1 + np.exp(-(a * _logit(score) + b)))


def fit_classifier(samples: pd.DataFrame, name: str, features: list = FORECAST_FEATURES,
                   threshold: float | None = None, calibration=None) -> Forecaster:
    return Forecaster(name, features, threshold, calibration).fit(samples)


def predict_proba_full(model: Forecaster, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)


def electrical_risk(proba: np.ndarray) -> np.ndarray:
    """P(fermo o sottoprestazione entro l'orizzonte)."""
    return proba[:, 1] + proba[:, 2]


# ---------------------------------------------------------------------------
# Sistema completo
# ---------------------------------------------------------------------------
def predict_hybrid(model: Forecaster, X: pd.DataFrame,
                   threshold: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(classe prevista a +H, probabilità).

    * inverter già in stato anomalo -> persistenza;
    * inverter normale -> allarme se P(guasto elettrico) >= soglia, con la classe
      elettrica più probabile, altrimenti NORMALE. La perdita di comunicazione non
      viene prevista: dipende dalla rete dati, non dall'inverter.
    """
    thr = model.threshold if threshold is None else threshold
    proba = model.predict_proba(X)
    p_el = electrical_risk(proba)
    el_cls = np.where(proba[:, 2] >= proba[:, 1], 2, 1)
    yhat = np.where(p_el >= (0.5 if thr is None else thr), el_cls, 0)
    state = X["STATE"].astype(int).values
    ongoing = state > 0
    yhat = np.where(ongoing, state, yhat)
    proba[ongoing] = np.eye(len(C.CLASS_NAMES))[state[ongoing]]
    return yhat, proba


def persistence_baseline(samples: pd.DataFrame) -> np.ndarray:
    """Baseline banale: 'nelle prossime 2 ore succederà ciò che succede adesso'."""
    return samples["STATE"].astype(int).values
