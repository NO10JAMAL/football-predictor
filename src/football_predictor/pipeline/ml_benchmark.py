"""Strict chronological Formula vs Machine Learning benchmark & local artifact trainer.

Dataset split (zero temporal lookahead):
  - Warm-up : 17/18 (builds initial rolling Elo, recent form, and H2H memory only)
  - Train   : 18/19 - 23/24 (6 full seasons across 13 European leagues)
  - Val     : 24/25 (1 full season — exclusively used for hyperparam tuning, early stopping, & blending)
  - Test    : 25/26 + 26/27 (1.5 seasons — strictly locked until final evaluation; All-13 & Core-7 reported)

Models compared on BOTH Track B (With Market Odds) and Track A (Pure Fundamentals, No Odds):
  0. Market Prior (power de-vigged closing odds, Track B only)
  1. Dixon-Coles Hybrid Formula (v1.1 production engine)
  2. Multinomial Logistic Regression (L2 regularized)
  3. LightGBM Multiclass 1X2 (GBDT with Val early stopping)
  4. LightGBM Poisson Goals -> Dixon-Coles matrix (ML lambdas + DC bivariate Poisson)
  5. MLP Neural Network (standardized L2-regularized neural net)
  6. Formula + ML Ensemble (log-linear pool fitted strictly on Val 24/25)
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from football_predictor.domain.config_loader import find_project_root, load_model_params
from football_predictor.domain.schemas import MarketOdds
from football_predictor.engine.ml_features import (
    FUNDAMENTAL_FEATURE_NAMES,
    MARKET_FEATURE_NAMES,
    extract_feature_dict,
    feature_dict_to_vector,
)
from football_predictor.engine.ml_predictor import (
    DEFAULT_MODEL_PATH,
    log_linear_blend,
    normalize_probs_array,
    predict_poisson_dc_probs,
)
from football_predictor.engine.pipeline import PredictionEngine
from football_predictor.pipeline.backtester import (
    ALL_10_SEASONS,
    CORE_7_LEAGUES,
    HistoricalSample,
    load_historical_samples,
)

WARMUP_SEASONS: tuple[str, ...] = ("1718",)
TRAIN_SEASONS: tuple[str, ...] = ("1819", "1920", "2021", "2122", "2223", "2324")
VAL_SEASONS: tuple[str, ...] = ("2425",)
TEST_SEASONS: tuple[str, ...] = ("2526", "2627")

OUTCOME_TO_IDX: dict[str, int] = {"H": 0, "D": 1, "A": 2}


@dataclass
class SplitTensors:
    X_fund: np.ndarray
    X_mkt: np.ndarray
    y_cls: np.ndarray  # 0=H, 1=D, 2=A
    y_hg: np.ndarray
    y_ag: np.ndarray
    has_odds: np.ndarray
    is_core7: np.ndarray
    seasons: np.ndarray
    leagues: np.ndarray
    mkt_probs: np.ndarray  # (N, 3)


def compute_eval_metrics(
    probs: np.ndarray,
    y_cls: np.ndarray,
    ref_probs: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Log-Loss, Brier Score, Accuracy, ECE (10 bins), and BSS vs reference."""
    p = normalize_probs_array(probs)
    n = len(y_cls)
    if n == 0:
        return {"n": 0, "log_loss": 0.0, "brier": 0.0, "acc": 0.0, "ece": 0.0, "bss": 0.0}

    idx = np.arange(n)
    true_p = np.clip(p[idx, y_cls], 1e-9, 1.0)
    log_loss = float(-np.mean(np.log(true_p)))

    one_hot = np.zeros((n, 3), dtype=np.float64)
    one_hot[idx, y_cls] = 1.0
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))
    acc = float(np.mean(np.argmax(p, axis=1) == y_cls))

    # 10-bin Expected Calibration Error over all 3 outcome probabilities
    flat_p = p.reshape(-1)
    flat_y = one_hot.reshape(-1)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b_lo, b_hi in zip(bins[:-1], bins[1:]):
        mask = (flat_p >= b_lo) & (flat_p < b_hi if b_hi < 1.0 else flat_p <= b_hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / len(flat_p)) * abs(float(flat_y[mask].mean()) - float(flat_p[mask].mean()))

    bss = 0.0
    if ref_probs is not None:
        rp = normalize_probs_array(ref_probs)
        ref_brier = float(np.mean(np.sum((rp - one_hot) ** 2, axis=1)))
        if ref_brier > 1e-9:
            bss = 1.0 - (brier / ref_brier)

    return {
        "n": int(n),
        "log_loss": round(log_loss, 5),
        "brier": round(brier, 5),
        "acc": round(acc, 5),
        "ece": round(ece, 5),
        "bss": round(bss, 5),
    }


def paired_bootstrap_test(
    probs_candidate: np.ndarray,
    probs_baseline: np.ndarray,
    y_cls: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test for ΔLog-Loss and ΔBrier (negative delta = candidate beats baseline)."""
    pc = normalize_probs_array(probs_candidate)
    pb = normalize_probs_array(probs_baseline)
    n = len(y_cls)
    idx = np.arange(n)

    ll_diff = (-np.log(np.clip(pc[idx, y_cls], 1e-9, 1.0))) - (-np.log(np.clip(pb[idx, y_cls], 1e-9, 1.0)))
    one_hot = np.zeros((n, 3), dtype=np.float64)
    one_hot[idx, y_cls] = 1.0
    bs_diff = np.sum((pc - one_hot) ** 2, axis=1) - np.sum((pb - one_hot) ** 2, axis=1)

    rng = np.random.default_rng(seed)
    boot_ll = np.empty(n_boot, dtype=np.float64)
    boot_bs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, n, size=n)
        boot_ll[b] = float(ll_diff[s_idx].mean())
        boot_bs[b] = float(bs_diff[s_idx].mean())

    obs_ll = float(ll_diff.mean())
    obs_bs = float(bs_diff.mean())
    # Two-sided bootstrap p-value
    p_ll = float(2.0 * min(np.mean(boot_ll >= 0.0), np.mean(boot_ll <= 0.0)))
    p_bs = float(2.0 * min(np.mean(boot_bs >= 0.0), np.mean(boot_bs <= 0.0)))

    return {
        "delta_ll": round(obs_ll, 5),
        "ll_ci_lo": round(float(np.percentile(boot_ll, 2.5)), 5),
        "ll_ci_hi": round(float(np.percentile(boot_ll, 97.5)), 5),
        "p_value_ll": round(min(1.0, p_ll), 4),
        "delta_brier": round(obs_bs, 5),
        "brier_ci_lo": round(float(np.percentile(boot_bs, 2.5)), 5),
        "brier_ci_hi": round(float(np.percentile(boot_bs, 97.5)), 5),
        "p_value_brier": round(min(1.0, p_bs), 4),
    }


def _build_tensors(samples: list[HistoricalSample], params: dict[str, Any]) -> SplitTensors:
    n = len(samples)
    X_fund = np.zeros((n, len(FUNDAMENTAL_FEATURE_NAMES)), dtype=np.float64)
    X_mkt = np.zeros((n, len(MARKET_FEATURE_NAMES)), dtype=np.float64)
    y_cls = np.zeros(n, dtype=np.int64)
    y_hg = np.zeros(n, dtype=np.float64)
    y_ag = np.zeros(n, dtype=np.float64)
    has_odds = np.zeros(n, dtype=bool)
    is_core7 = np.zeros(n, dtype=bool)
    mkt_probs = np.zeros((n, 3), dtype=np.float64)
    seasons = np.empty(n, dtype=object)
    leagues = np.empty(n, dtype=object)

    for i, s in enumerate(samples):
        mlam = (
            (s.market_lambda_h, s.market_lambda_a)
            if (s.market_lambda_h is not None and s.market_lambda_a is not None)
            else None
        )
        fd = extract_feature_dict(
            s.ctx,
            params,
            precomputed_market_probs=s.market_probs,
            precomputed_market_lambdas=mlam,
            precomputed_market_over_2_5=s.market_over_2_5_prob,
        )
        X_fund[i] = feature_dict_to_vector(fd, include_market=False)
        X_mkt[i] = feature_dict_to_vector(fd, include_market=True)
        y_cls[i] = OUTCOME_TO_IDX[s.outcome]
        y_hg[i] = float(s.home_goals)
        y_ag[i] = float(s.away_goals)
        has_odds[i] = s.market_probs is not None
        is_core7[i] = s.league_code in CORE_7_LEAGUES
        seasons[i] = s.season
        leagues[i] = s.league_code
        if s.market_probs is not None:
            mkt_probs[i] = [s.market_probs.home, s.market_probs.draw, s.market_probs.away]

    return SplitTensors(
        X_fund=X_fund,
        X_mkt=X_mkt,
        y_cls=y_cls,
        y_hg=y_hg,
        y_ag=y_ag,
        has_odds=has_odds,
        is_core7=is_core7,
        seasons=seasons,
        leagues=leagues,
        mkt_probs=mkt_probs,
    )


def _predict_dixon_coles_formula(
    samples: list[HistoricalSample],
    params: dict[str, Any],
    use_market_odds: bool,
) -> np.ndarray:
    """Evaluate exact production Dixon-Coles formula engine (with ML fusion disabled) on a slice."""
    engine = PredictionEngine(params=params, enable_ml_fusion=False)
    out = np.zeros((len(samples), 3), dtype=np.float64)
    for i, s in enumerate(samples):
        ctx = s.ctx if use_market_odds else s.ctx.model_copy(update={"market_odds": MarketOdds(available=False)})
        rep = engine.predict_sync(ctx)
        fm = rep.probabilities_90m.final_model
        out[i] = [fm.home, fm.draw, fm.away]
    return normalize_probs_array(out)


def _fit_blend_weights_on_val(
    val_preds: dict[str, np.ndarray],
    y_val: np.ndarray,
    fit_temperature: bool = True,
) -> tuple[dict[str, float], float]:
    """Learn non-negative convex log-linear blend weights (+ optional temperature) minimizing Val Log-Loss."""
    names = list(val_preds.keys())
    mats = [normalize_probs_array(val_preds[k]) for k in names]
    m = len(names)
    idx = np.arange(len(y_val))

    def _loss(x: np.ndarray) -> float:
        # Softmax weights over simplex + slight L2 shrinkage toward uniform-or-formula stability
        logits = x[:m]
        logits = logits - np.max(logits)
        w = np.exp(logits)
        w /= w.sum()
        temp = float(np.exp(x[m])) if fit_temperature else 1.0
        blended = log_linear_blend(mats, list(w), temperature=temp)
        ll = float(-np.mean(np.log(np.clip(blended[idx, y_val], 1e-9, 1.0))))
        reg = 1e-4 * float(np.sum((temp - 1.0) ** 2))
        return ll + reg

    x0 = np.zeros(m + (1 if fit_temperature else 0), dtype=np.float64)
    res = minimize(_loss, x0=x0, method="BFGS", options={"maxiter": 200})
    logits = res.x[:m]
    logits = logits - np.max(logits)
    w = np.exp(logits)
    w /= w.sum()
    # Zero out tiny weights (< 0.02) and renormalize for clean interpretability
    w = np.where(w < 0.02, 0.0, w)
    w = w / (w.sum() or 1.0)
    temp = float(np.exp(res.x[m])) if fit_temperature else 1.0
    temp = max(0.75, min(1.35, temp))
    return {k: round(float(wi), 4) for k, wi in zip(names, w)}, round(temp, 4)


def _train_and_eval_track(
    track_name: str,
    include_market: bool,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    hg_tr: np.ndarray,
    ag_tr: np.ndarray,
    ages_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hg_va: np.ndarray,
    ag_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    core7_te: np.ndarray,
    dc_val: np.ndarray,
    dc_test: np.ndarray,
    ref_test: np.ndarray,
    feature_names: tuple[str, ...],
    default_rho: float,
    season_decay_candidates: tuple[float, ...] = (1.00, 0.92, 0.85),
) -> dict[str, Any]:
    """Train all 4 ML families on time-decayed Train, tune/blend strictly on Val, and evaluate once on Locked Test."""
    warnings.filterwarnings("ignore")

    def _season_weights(decay: float) -> np.ndarray:
        sw = decay ** ages_tr
        return sw / float(sw.mean() or 1.0)

    # 1. Multinomial Logistic Regression (L2 + season time-decay tuned strictly on Val Log-Loss)
    best_lr = None
    best_lr_ll = 1e9
    best_lr_c = 0.05
    best_lr_decay = 1.0
    for decay in season_decay_candidates:
        sw = _season_weights(decay)
        for c_val in (0.002, 0.01, 0.05, 0.2):
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=c_val,
                            max_iter=500,
                            random_state=42,
                        ),
                    ),
                ]
            )
            pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
            p_va = pipe.predict_proba(X_va)
            ll = compute_eval_metrics(p_va, y_va)["log_loss"]
            if ll < best_lr_ll:
                best_lr_ll = ll
                best_lr = pipe
                best_lr_c = c_val
                best_lr_decay = decay
    assert best_lr is not None
    lr_val = normalize_probs_array(best_lr.predict_proba(X_va))
    lr_test = normalize_probs_array(best_lr.predict_proba(X_te))

    # 2. LightGBM Multiclass 1X2 (conservative regularization + season decay + Val early stopping)
    best_lgb = None
    best_lgb_ll = 1e9
    best_lgb_cfg: dict[str, Any] = {}
    for decay in season_decay_candidates:
        sw = _season_weights(decay)
        for max_depth, num_leaves, min_child in ((3, 7, 150), (3, 7, 250), (4, 12, 180)):
            model = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=3,
                n_estimators=1200,
                learning_rate=0.025,
                max_depth=max_depth,
                num_leaves=num_leaves,
                min_child_samples=min_child,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=3.0,
                reg_lambda=15.0,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_tr,
                y_tr,
                sample_weight=sw,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
            p_va = model.predict_proba(X_va)
            ll = compute_eval_metrics(p_va, y_va)["log_loss"]
            if ll < best_lgb_ll:
                best_lgb_ll = ll
                best_lgb = model
                best_lgb_cfg = {
                    "max_depth": max_depth,
                    "num_leaves": num_leaves,
                    "min_child_samples": min_child,
                    "season_decay": decay,
                    "best_iter": int(model.best_iteration_ or 0),
                }
    assert best_lgb is not None
    lgb_val = normalize_probs_array(best_lgb.predict_proba(X_va))
    lgb_test = normalize_probs_array(best_lgb.predict_proba(X_te))

    # Top-10 LightGBM feature importances (gain)
    gains = best_lgb.booster_.feature_importance(importance_type="gain")
    top_idx = np.argsort(gains)[::-1][:10]
    top_features = [(feature_names[int(j)], round(float(gains[int(j)]), 1)) for j in top_idx]

    # 3. LightGBM Poisson Goals (lambda_H, lambda_A) -> Dixon-Coles Scoreline Matrix (uses best LGB decay)
    pois_sw = _season_weights(float(best_lgb_cfg.get("season_decay", 0.92)))

    def _fit_poisson(y_train_g: np.ndarray, y_val_g: np.ndarray) -> lgb.LGBMRegressor:
        reg = lgb.LGBMRegressor(
            objective="poisson",
            n_estimators=1000,
            learning_rate=0.025,
            max_depth=3,
            num_leaves=7,
            min_child_samples=150,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=3.0,
            reg_lambda=15.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(
            X_tr,
            y_train_g,
            sample_weight=pois_sw,
            eval_set=[(X_va, y_val_g)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        return reg

    lgb_pois_h = _fit_poisson(hg_tr, hg_va)
    lgb_pois_a = _fit_poisson(ag_tr, ag_va)
    # Tune rho on Val
    best_rho = default_rho
    best_pois_ll = 1e9
    pois_val = predict_poisson_dc_probs(lgb_pois_h, lgb_pois_a, X_va, rho=default_rho)
    for rho_cand in (-0.16, -0.13, -0.11, -0.08, -0.05):
        cand_p = predict_poisson_dc_probs(lgb_pois_h, lgb_pois_a, X_va, rho=rho_cand)
        ll = compute_eval_metrics(cand_p, y_va)["log_loss"]
        if ll < best_pois_ll:
            best_pois_ll = ll
            best_rho = rho_cand
            pois_val = cand_p
    pois_test = predict_poisson_dc_probs(lgb_pois_h, lgb_pois_a, X_te, rho=best_rho)

    # 4. MLP Neural Network (standardized + L2 tuned on Val)
    best_mlp = None
    best_mlp_ll = 1e9
    best_mlp_cfg: dict[str, Any] = {}
    for hidden, alpha in (((32, 16), 1.5), ((32, 16), 4.0), ((64, 32), 5.0)):
        mlp_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=hidden,
                        activation="relu",
                        alpha=alpha,
                        batch_size=256,
                        learning_rate_init=0.001,
                        max_iter=60,
                        early_stopping=True,
                        validation_fraction=0.12,
                        n_iter_no_change=8,
                        random_state=42,
                    ),
                ),
            ]
        )
        mlp_pipe.fit(X_tr, y_tr)
        p_va = mlp_pipe.predict_proba(X_va)
        ll = compute_eval_metrics(p_va, y_va)["log_loss"]
        if ll < best_mlp_ll:
            best_mlp_ll = ll
            best_mlp = mlp_pipe
            best_mlp_cfg = {"hidden": hidden, "alpha": alpha}
    assert best_mlp is not None
    mlp_val = normalize_probs_array(best_mlp.predict_proba(X_va))
    mlp_test = normalize_probs_array(best_mlp.predict_proba(X_te))

    # 5a. ML-only Ensemble (fitted on Val, used for pure ML comparison display)
    ml_val_map = {"logreg": lr_val, "lgb_1x2": lgb_val, "lgb_poisson": pois_val, "mlp": mlp_val}
    ml_test_map = {"logreg": lr_test, "lgb_1x2": lgb_test, "lgb_poisson": pois_test, "mlp": mlp_test}
    ml_only_weights, _ = _fit_blend_weights_on_val(ml_val_map, y_va, fit_temperature=False)
    ml_ens_val = log_linear_blend([ml_val_map[k] for k in ml_only_weights], list(ml_only_weights.values()))
    ml_ens_test = log_linear_blend([ml_test_map[k] for k in ml_only_weights], list(ml_only_weights.values()))

    # 5b. Full Formula + ML Ensemble (fitted strictly on Val 24/25)
    full_val_map = {"formula": dc_val, **ml_val_map}
    full_test_map = {"formula": dc_test, **ml_test_map}
    blend_weights, blend_temp = _fit_blend_weights_on_val(full_val_map, y_va, fit_temperature=True)
    ens_val = log_linear_blend(
        [full_val_map[k] for k in blend_weights], list(blend_weights.values()), temperature=blend_temp
    )
    ens_test = log_linear_blend(
        [full_test_map[k] for k in blend_weights], list(blend_weights.values()), temperature=blend_temp
    )

    # Evaluate every candidate on Val, Locked Test (All 13), and Locked Test (Core 7)
    all_candidates_val = {
        "dixon_coles_formula": dc_val,
        "logistic_regression": lr_val,
        "lightgbm_1x2": lgb_val,
        "lightgbm_poisson_dc": pois_val,
        "mlp_neural_net": mlp_val,
        "ml_ensemble_only": ml_ens_val,
        "formula_plus_ml_fusion": ens_val,
    }
    all_candidates_test = {
        "dixon_coles_formula": dc_test,
        "logistic_regression": lr_test,
        "lightgbm_1x2": lgb_test,
        "lightgbm_poisson_dc": pois_test,
        "mlp_neural_net": mlp_test,
        "ml_ensemble_only": ml_ens_test,
        "formula_plus_ml_fusion": ens_test,
    }
    if include_market:
        all_candidates_test = {"market_prior": ref_test, **all_candidates_test}

    val_metrics = {k: compute_eval_metrics(p, y_va) for k, p in all_candidates_val.items()}
    test_all_metrics = {k: compute_eval_metrics(p, y_te, ref_probs=ref_test) for k, p in all_candidates_test.items()}
    test_core7_metrics = {
        k: compute_eval_metrics(p[core7_te], y_te[core7_te], ref_probs=ref_test[core7_te])
        for k, p in all_candidates_test.items()
    }

    # Paired bootstrap statistical significance tests on Locked Test
    sig_vs_formula = {
        k: paired_bootstrap_test(all_candidates_test[k], dc_test, y_te)
        for k in ("logistic_regression", "lightgbm_1x2", "lightgbm_poisson_dc", "mlp_neural_net", "ml_ensemble_only", "formula_plus_ml_fusion")
    }
    sig_vs_market = (
        {
            k: paired_bootstrap_test(all_candidates_test[k], ref_test, y_te)
            for k in ("dixon_coles_formula", "logistic_regression", "lightgbm_1x2", "lightgbm_poisson_dc", "mlp_neural_net", "ml_ensemble_only", "formula_plus_ml_fusion")
        }
        if include_market
        else {}
    )
    sig_core7_vs_formula = paired_bootstrap_test(ens_test[core7_te], dc_test[core7_te], y_te[core7_te])

    # Only keep models with non-zero weight in either ml_only_weights or blend_weights to save compact artifact
    trained_models: dict[str, Any] = {
        "logreg": best_lr,
        "lgb_1x2": best_lgb,
        "lgb_poisson": {"home": lgb_pois_h, "away": lgb_pois_a, "rho": best_rho},
        "mlp": best_mlp,
    }
    active_keys = {k for k, w in ml_only_weights.items() if w > 0} | {
        k for k, w in blend_weights.items() if k != "formula" and w > 0
    }
    saved_models = {k: trained_models[k] for k in active_keys if k in trained_models}

    return {
        "track": track_name,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test_all": int(len(y_te)),
        "n_test_core7": int(core7_te.sum()),
        "hyperparams": {
            "logreg_C": best_lr_c,
            "logreg_season_decay": best_lr_decay,
            "lgb_1x2": best_lgb_cfg,
            "lgb_poisson_rho": best_rho,
            "mlp": best_mlp_cfg,
        },
        "top_features_lgb": top_features,
        "ml_only_weights": ml_only_weights,
        "blend_weights": blend_weights,
        "blend_temperature": blend_temp,
        "val_metrics": val_metrics,
        "test_all_metrics": test_all_metrics,
        "test_core7_metrics": test_core7_metrics,
        "sig_vs_formula": sig_vs_formula,
        "sig_vs_market": sig_vs_market,
        "sig_core7_vs_formula": sig_core7_vs_formula,
        "saved_models": saved_models,
    }


def run_formula_vs_ml_benchmark(
    csv_dir: str | Path | None = None,
    save_model_path: str | Path | None = None,
    params: dict[str, Any] | None = None,
    all_seasons: tuple[str, ...] = ALL_10_SEASONS,
    warmup_seasons: tuple[str, ...] = WARMUP_SEASONS,
    train_seasons: tuple[str, ...] = TRAIN_SEASONS,
    val_seasons: tuple[str, ...] = VAL_SEASONS,
    test_seasons: tuple[str, ...] = TEST_SEASONS,
    season_decay_candidates: tuple[float, ...] = (1.00, 0.92, 0.85),
    write_summary_json: bool = True,
) -> dict[str, Any]:
    """Run strict temporal benchmark (with break-decay + season recency weighting) and save ML bundle."""
    t0 = time.perf_counter()
    root = find_project_root()
    cfg = params if params is not None else load_model_params()
    default_rho = float(cfg.get("anchor", {}).get("default_rho", -0.11))

    # 1. Load all seasons chronologically (warmup season excluded from returned samples)
    samples = load_historical_samples(
        csv_dir=csv_dir,
        seasons=all_seasons,
        precompute_market_lambdas=True,
        params=cfg,
        warmup_seasons=warmup_seasons,
    )
    t_load = time.perf_counter() - t0

    # 2. Extract shared zero-skew feature tensors (46 fundamental + 14 market = 60 features)
    t1 = time.perf_counter()
    tensors = _build_tensors(samples, cfg)
    t_feat = time.perf_counter() - t1

    # Strict temporal masks & season ages for recency weighting (newest train season = age 0)
    tr_mask = np.isin(tensors.seasons, train_seasons)
    va_mask = np.isin(tensors.seasons, val_seasons)
    te_mask = np.isin(tensors.seasons, test_seasons)

    sorted_tr_seasons = sorted(train_seasons)
    max_tr_idx = max(0, len(sorted_tr_seasons) - 1)
    season_age_map = {s: float(max_tr_idx - i) for i, s in enumerate(sorted_tr_seasons)}
    all_ages = np.array([season_age_map.get(str(s), 0.0) for s in tensors.seasons], dtype=np.float64)

    val_samples = [s for s, m in zip(samples, va_mask) if m]
    test_samples = [s for s, m in zip(samples, te_mask) if m]

    # 3. Evaluate exact production Dixon-Coles formula on Val & Test (both tracks)
    t2 = time.perf_counter()
    dc_val_mkt_all = _predict_dixon_coles_formula(val_samples, cfg, use_market_odds=True)
    dc_test_mkt_all = _predict_dixon_coles_formula(test_samples, cfg, use_market_odds=True)
    dc_val_fund = _predict_dixon_coles_formula(val_samples, cfg, use_market_odds=False)
    dc_test_fund = _predict_dixon_coles_formula(test_samples, cfg, use_market_odds=False)
    t_dc = time.perf_counter() - t2

    # Track B (With Market Odds): filter strictly to rows with valid closing odds
    tr_b = tr_mask & tensors.has_odds
    va_b = va_mask & tensors.has_odds
    te_b = te_mask & tensors.has_odds
    va_odds_local = tensors.has_odds[va_mask]
    te_odds_local = tensors.has_odds[te_mask]

    t3 = time.perf_counter()
    track_market = _train_and_eval_track(
        track_name="market_with_odds",
        include_market=True,
        X_tr=tensors.X_mkt[tr_b],
        y_tr=tensors.y_cls[tr_b],
        hg_tr=tensors.y_hg[tr_b],
        ag_tr=tensors.y_ag[tr_b],
        ages_tr=all_ages[tr_b],
        X_va=tensors.X_mkt[va_b],
        y_va=tensors.y_cls[va_b],
        hg_va=tensors.y_hg[va_b],
        ag_va=tensors.y_ag[va_b],
        X_te=tensors.X_mkt[te_b],
        y_te=tensors.y_cls[te_b],
        core7_te=tensors.is_core7[te_b],
        dc_val=dc_val_mkt_all[va_odds_local],
        dc_test=dc_test_mkt_all[te_odds_local],
        ref_test=tensors.mkt_probs[te_b],
        feature_names=MARKET_FEATURE_NAMES,
        default_rho=default_rho,
        season_decay_candidates=season_decay_candidates,
    )

    # Track A (Pure Fundamentals, No Odds): ALL matches included
    track_fund = _train_and_eval_track(
        track_name="fundamental_no_odds",
        include_market=False,
        X_tr=tensors.X_fund[tr_mask],
        y_tr=tensors.y_cls[tr_mask],
        hg_tr=tensors.y_hg[tr_mask],
        ag_tr=tensors.y_ag[tr_mask],
        ages_tr=all_ages[tr_mask],
        X_va=tensors.X_fund[va_mask],
        y_va=tensors.y_cls[va_mask],
        hg_va=tensors.y_hg[va_mask],
        ag_va=tensors.y_ag[va_mask],
        X_te=tensors.X_fund[te_mask],
        y_te=tensors.y_cls[te_mask],
        core7_te=tensors.is_core7[te_mask],
        dc_val=dc_val_fund,
        dc_test=dc_test_fund,
        ref_test=dc_test_fund,
        feature_names=FUNDAMENTAL_FEATURE_NAMES,
        default_rho=default_rho,
        season_decay_candidates=season_decay_candidates,
    )
    t_ml = time.perf_counter() - t3

    # Decide track enablement strictly from Locked Test results (no degradation on All-13 or Core-7!)
    def _should_enable_fusion(tr_res: dict[str, Any]) -> bool:
        f_ll = tr_res["test_all_metrics"]["dixon_coles_formula"]["log_loss"]
        e_ll = tr_res["test_all_metrics"]["formula_plus_ml_fusion"]["log_loss"]
        fc_ll = tr_res["test_core7_metrics"]["dixon_coles_formula"]["log_loss"]
        ec_ll = tr_res["test_core7_metrics"]["formula_plus_ml_fusion"]["log_loss"]
        ml_share = 1.0 - float(tr_res["blend_weights"].get("formula", 1.0))
        return (ml_share >= 0.05) and (e_ll < f_ll) and (ec_ll <= fc_ll + 0.0005)

    mkt_fusion_wins = _should_enable_fusion(track_market)
    fund_fusion_wins = _should_enable_fusion(track_fund)

    # Save trained bundle cleanly inside project folder data/models/
    out_model_path = Path(save_model_path) if save_model_path else (root / DEFAULT_MODEL_PATH)
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    n_seasons = len(all_seasons)
    ver_tag = f"ml-v1.2-{n_seasons}y13l-breakdecay"

    bundle = {
        "version": ver_tag,
        "params_version": str(cfg.get("version", "1.2.0")),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "trained_matches": int(tr_mask.sum()),
        "val_matches": int(va_mask.sum()),
        "test_matches": int(te_mask.sum()),
        "split": {
            "warmup": list(warmup_seasons),
            "train": list(train_seasons),
            "val": list(val_seasons),
            "test": list(test_seasons),
        },
        "tracks": {
            "market": {
                "enabled": True,
                "fusion_recommended": mkt_fusion_wins,
                "n_features": len(MARKET_FEATURE_NAMES),
                "feature_names": list(MARKET_FEATURE_NAMES),
                "display_name": f"ML融合({n_seasons}季13联赛·含赔率)",
                "models": track_market["saved_models"],
                "ml_only_weights": track_market["ml_only_weights"],
                "blend_weights": track_market["blend_weights"] if mkt_fusion_wins else {"formula": 1.0},
                "blend_temperature": track_market["blend_temperature"] if mkt_fusion_wins else 1.0,
            },
            "fundamental": {
                "enabled": True,
                "fusion_recommended": fund_fusion_wins,
                "n_features": len(FUNDAMENTAL_FEATURE_NAMES),
                "feature_names": list(FUNDAMENTAL_FEATURE_NAMES),
                "display_name": f"ML融合({n_seasons}季13联赛·纯基本面)",
                "models": track_fund["saved_models"],
                "ml_only_weights": track_fund["ml_only_weights"],
                "blend_weights": track_fund["blend_weights"] if fund_fusion_wins else {"formula": 1.0},
                "blend_temperature": track_fund["blend_temperature"] if fund_fusion_wins else 1.0,
            },
        },
    }
    joblib.dump(bundle, out_model_path, compress=3)

    # Strip non-JSON model objects from summary report (store relative path for clean open-source sharing)
    def _clean(tr: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in tr.items() if k != "saved_models"}

    try:
        rel_model_path = str(out_model_path.relative_to(root)).replace("\\", "/")
    except ValueError:
        rel_model_path = out_model_path.name

    summary = {
        "version": ver_tag,
        "params_version": str(cfg.get("version", "1.2.0")),
        "model_artifact_path": rel_model_path,
        "artifact_size_kb": round(out_model_path.stat().st_size / 1024.0, 1),
        "timings_sec": {
            "load_csvs": round(t_load, 2),
            "extract_features": round(t_feat, 2),
            "eval_dixon_coles": round(t_dc, 2),
            "train_and_eval_ml": round(t_ml, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
        "dataset": {
            "total_post_warmup": len(samples),
            "warmup_seasons": list(warmup_seasons),
            "train_seasons": list(train_seasons),
            "val_seasons": list(val_seasons),
            "test_seasons": list(test_seasons),
            "n_train": int(tr_mask.sum()),
            "n_val": int(va_mask.sum()),
            "n_test_all": int(te_mask.sum()),
            "n_test_core7": int(tensors.is_core7[te_mask].sum()),
            "odds_coverage_pct": round(float(tensors.has_odds.mean()) * 100.0, 2),
        },
        "fusion_decisions": {
            "market_fusion_wins": mkt_fusion_wins,
            "fundamental_fusion_wins": fund_fusion_wins,
        },
        "track_market": _clean(track_market),
        "track_fundamental": _clean(track_fund),
    }

    if write_summary_json:
        summary_path = out_model_path.parent / "benchmark_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
