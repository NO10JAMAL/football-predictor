"""Lightweight runtime loader & predictor for locally trained ML artifacts (data/models/ml_bundle.joblib).

Supports both Track B (with market odds) and Track A (pure fundamentals fallback) with zero
training-serving skew, and degrades gracefully when no artifact has been trained yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from football_predictor.domain.config_loader import find_project_root
from football_predictor.domain.schemas import CanonicalMatchContext, OutcomeProbabilities
from football_predictor.engine.dixon_coles import dixon_coles_1x2_ou_fast
from football_predictor.engine.ml_features import extract_feature_dict, feature_dict_to_vector

DEFAULT_MODEL_PATH = Path("data") / "models" / "ml_bundle.joblib"


def normalize_probs_array(arr: np.ndarray) -> np.ndarray:
    """Clip and row-normalize an (N, 3) or (3,) probability array in [H, D, A] order."""
    p = np.clip(np.asarray(arr, dtype=np.float64), 1e-6, 1.0)
    if p.ndim == 1:
        return p / float(p.sum())
    return p / p.sum(axis=1, keepdims=True)


def log_linear_blend(prob_list: list[np.ndarray], weights: list[float], temperature: float = 1.0) -> np.ndarray:
    """Weighted geometric mean (log-probability linear pool) + optional temperature scaling."""
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return normalize_probs_array(prob_list[0])
    w = w / w_sum
    log_mix = np.zeros_like(np.asarray(prob_list[0], dtype=np.float64))
    for probs, wi in zip(prob_list, w):
        if wi <= 0.0:
            continue
        log_mix += wi * np.log(np.clip(probs, 1e-6, 1.0))
    log_mix /= max(0.25, float(temperature))
    log_mix -= log_mix.max(axis=-1, keepdims=True)
    exp_p = np.exp(log_mix)
    return normalize_probs_array(exp_p)


def predict_poisson_dc_probs(
    model_home: Any,
    model_away: Any,
    X: np.ndarray,
    rho: float = -0.11,
) -> np.ndarray:
    """Map predicted (lambda_home, lambda_away) from Poisson regressors into Dixon-Coles 1X2 probs."""
    lh_arr = np.clip(model_home.predict(X), 0.15, 4.80)
    la_arr = np.clip(model_away.predict(X), 0.15, 4.80)
    out = np.zeros((len(lh_arr), 3), dtype=np.float64)
    for i in range(len(lh_arr)):
        ph, pd, pa, _ = dixon_coles_1x2_ou_fast(float(lh_arr[i]), float(la_arr[i]), rho=rho)
        out[i, 0] = ph
        out[i, 1] = pd
        out[i, 2] = pa
    return normalize_probs_array(out)


@dataclass(frozen=True)
class MLInferenceOutput:
    track: str  # "market" | "fundamental"
    ml_probs: OutcomeProbabilities
    ml_model_name: str
    blended_base_probs: OutcomeProbabilities
    formula_weight: float
    ml_weight: float
    bundle_version: str
    trained_matches: int


class LocalMLPredictor:
    """Loads locally trained ML bundle from d:/search/football/data/models/ml_bundle.joblib."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        if model_path is not None:
            self.model_path = Path(model_path)
        else:
            self.model_path = find_project_root() / DEFAULT_MODEL_PATH
        self._bundle: dict[str, Any] | None = None
        self._loaded = False

    def is_available(self) -> bool:
        self._ensure_loaded()
        return self._bundle is not None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.model_path.exists():
            return
        try:
            obj = joblib.load(self.model_path)
            if isinstance(obj, dict) and "tracks" in obj:
                self._bundle = obj
        except Exception:
            self._bundle = None

    def reload(self) -> bool:
        self._loaded = False
        self._bundle = None
        self._ensure_loaded()
        return self._bundle is not None

    def predict(
        self,
        ctx: CanonicalMatchContext,
        params: dict[str, Any],
        formula_base_probs: OutcomeProbabilities,
        has_market_odds: bool,
        precomputed_market_probs: OutcomeProbabilities | None = None,
        precomputed_market_lambdas: tuple[float, float] | None = None,
    ) -> MLInferenceOutput | None:
        """Return standalone ML 1X2 probs and validated Formula+ML blended probs for the active track."""
        self._ensure_loaded()
        if self._bundle is None:
            return None

        track_key = "market" if has_market_odds else "fundamental"
        track_cfg = self._bundle.get("tracks", {}).get(track_key)
        if not isinstance(track_cfg, dict) or not track_cfg.get("enabled", False):
            return None

        feat_dict = extract_feature_dict(
            ctx,
            params,
            precomputed_market_probs=precomputed_market_probs,
            precomputed_market_lambdas=precomputed_market_lambdas,
        )
        saved_names = track_cfg.get("feature_names")
        if isinstance(saved_names, list) and saved_names:
            X = np.array([float(feat_dict.get(k, 0.0)) for k in saved_names], dtype=np.float64).reshape(1, -1)
        else:
            X = feature_dict_to_vector(feat_dict, include_market=has_market_odds).reshape(1, -1)

        # Guard against stale artifact feature-dimension mismatch gracefully
        expected_n = track_cfg.get("n_features")
        if expected_n is not None and int(expected_n) != X.shape[1]:
            return None

        # Compute each component ML model's [H, D, A] probability vector
        models_dict: dict[str, Any] = track_cfg.get("models", {})
        component_probs: dict[str, np.ndarray] = {}
        for mname, mobj in models_dict.items():
            try:
                if mname == "lgb_poisson":
                    p = predict_poisson_dc_probs(
                        mobj["home"], mobj["away"], X, rho=float(mobj.get("rho", -0.11))
                    )[0]
                else:
                    p = normalize_probs_array(mobj.predict_proba(X)[0])
                component_probs[mname] = p
            except Exception:
                continue

        if not component_probs:
            return None

        # Standalone ML prediction (weighted ML sub-ensemble or best ML model)
        ml_only_weights: dict[str, float] = track_cfg.get("ml_only_weights", {})
        ml_p_list: list[np.ndarray] = []
        ml_w_list: list[float] = []
        for mname, w in ml_only_weights.items():
            if mname in component_probs and w > 0:
                ml_p_list.append(component_probs[mname])
                ml_w_list.append(float(w))
        if not ml_p_list:
            first_key = next(iter(component_probs.keys()))
            ml_vec = component_probs[first_key]
        else:
            ml_vec = log_linear_blend(ml_p_list, ml_w_list, temperature=1.0)

        # Full Formula + ML validated blend (weights learned strictly on Val 24/25)
        f_vec = normalize_probs_array(
            np.array([formula_base_probs.home, formula_base_probs.draw, formula_base_probs.away], dtype=np.float64)
        )
        blend_weights: dict[str, float] = track_cfg.get("blend_weights", {"formula": 1.0})
        blend_temp = float(track_cfg.get("blend_temperature", 1.0))

        b_probs: list[np.ndarray] = [f_vec]
        b_weights: list[float] = [float(blend_weights.get("formula", 0.0))]
        for mname, p in component_probs.items():
            w = float(blend_weights.get(mname, 0.0))
            if w > 0:
                b_probs.append(p)
                b_weights.append(w)

        blended_vec = log_linear_blend(b_probs, b_weights, temperature=blend_temp)
        total_w = sum(b_weights) or 1.0
        f_share = float(b_weights[0]) / total_w
        ml_share = 1.0 - f_share

        return MLInferenceOutput(
            track=track_key,
            ml_probs=OutcomeProbabilities(
                home=round(float(ml_vec[0]), 5),
                draw=round(float(ml_vec[1]), 5),
                away=round(float(ml_vec[2]), 5),
            ),
            ml_model_name=str(track_cfg.get("display_name", "ML Ensemble")),
            blended_base_probs=OutcomeProbabilities(
                home=round(float(blended_vec[0]), 5),
                draw=round(float(blended_vec[1]), 5),
                away=round(float(blended_vec[2]), 5),
            ),
            formula_weight=round(f_share, 4),
            ml_weight=round(ml_share, 4),
            bundle_version=str(self._bundle.get("version", "ml-v1")),
            trained_matches=int(self._bundle.get("trained_matches", 0)),
        )


_GLOBAL_ML_PREDICTOR: LocalMLPredictor | None = None


def get_default_ml_predictor() -> LocalMLPredictor:
    global _GLOBAL_ML_PREDICTOR
    if _GLOBAL_ML_PREDICTOR is None:
        _GLOBAL_ML_PREDICTOR = LocalMLPredictor()
    return _GLOBAL_ML_PREDICTOR
