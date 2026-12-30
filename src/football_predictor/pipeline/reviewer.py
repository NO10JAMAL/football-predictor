"""Post-match review (Brier Score, Log-Loss, BSS, Leave-One-Factor-Out ablation) and no-lookahead offline tuning."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import minimize

from football_predictor.domain.config_loader import load_model_params
from football_predictor.domain.schemas import (
    NewsEventExtractionOutput,
    OutcomeProbabilities,
    PostMatchReviewRecord,
    PredictionReport,
)
from football_predictor.engine.pipeline import PredictionEngine
from football_predictor.storage.sqlite_repo import SQLiteRepository

DIMENSION_CODES = [
    "D1_OPPONENT_WEIGHTED_FORM",
    "D2_KEY_PLAYERS",
    "D3_FITNESS_CONGESTION",
    "D4_H2H_AND_DERBY",
    "D5_NEWS_AND_CATALYST",
]


def outcome_from_score(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "H"
    if home_goals == away_goals:
        return "D"
    return "A"


def _one_hot(outcome: str) -> tuple[float, float, float]:
    if outcome == "H":
        return (1.0, 0.0, 0.0)
    if outcome == "D":
        return (0.0, 1.0, 0.0)
    return (0.0, 0.0, 1.0)


def compute_brier_score(probs: OutcomeProbabilities, outcome: str) -> float:
    yh, yd, ya = _one_hot(outcome)
    return float((probs.home - yh) ** 2 + (probs.draw - yd) ** 2 + (probs.away - ya) ** 2)


def compute_log_loss(probs: OutcomeProbabilities, outcome: str) -> float:
    eps = 1e-6
    if outcome == "H":
        return float(-math.log(max(probs.home, eps)))
    if outcome == "D":
        return float(-math.log(max(probs.draw, eps)))
    return float(-math.log(max(probs.away, eps)))


def _reconstruct_d5_output(report: PredictionReport) -> NewsEventExtractionOutput:
    for dim in report.five_dimension_breakdown:
        if dim.dimension == "D5_NEWS_AND_CATALYST":
            return NewsEventExtractionOutput(events=list(dim.cited_events))
    return NewsEventExtractionOutput()


def review_match(
    repo: SQLiteRepository,
    match_uid: str,
    home_goals_90m: int,
    away_goals_90m: int,
    snapshot_id: str | None = None,
    params: dict[str, Any] | None = None,
    notes: str = "",
) -> PostMatchReviewRecord:
    """Record 90-min result, compute Brier/Log-Loss/BSS, and run Leave-One-Factor-Out factor attribution."""
    pair = repo.get_snapshot_by_id(snapshot_id) if snapshot_id else repo.get_latest_snapshot(match_uid)
    if pair is None:
        raise ValueError(f"未找到比赛 {match_uid} 对应的预测快照，无法复盘。")

    ctx, report = pair
    outcome = outcome_from_score(home_goals_90m, away_goals_90m)
    final_probs = report.probabilities_90m.final_model

    bs_full = compute_brier_score(final_probs, outcome)
    ll_full = compute_log_loss(final_probs, outcome)

    mkt_probs = report.probabilities_90m.market_prior
    bs_mkt: float | None = None
    bss: float | None = None
    if mkt_probs is not None:
        bs_mkt = compute_brier_score(mkt_probs, outcome)
        if bs_mkt > 1e-9:
            bss = 1.0 - (bs_full / bs_mkt)

    # Leave-One-Factor-Out ablation: positive contribution = disabling factor worsened Brier Score
    engine = PredictionEngine(params=params if params is not None else load_model_params())
    saved_d5 = _reconstruct_d5_output(report)
    ablation: dict[str, float] = {}
    for dim_code in DIMENSION_CODES:
        ablated_report = engine.predict_sync(
            ctx,
            pre_extracted_news=saved_d5,
            disabled_dimension=dim_code,
        )
        bs_without = compute_brier_score(ablated_report.probabilities_90m.final_model, outcome)
        ablation[dim_code] = round(bs_without - bs_full, 5)

    record = PostMatchReviewRecord(
        snapshot_id=report.snapshot_id,
        match_uid=report.match_uid,
        home_goals_90m=home_goals_90m,
        away_goals_90m=away_goals_90m,
        outcome_90m=outcome,
        brier_score=round(bs_full, 5),
        log_loss=round(ll_full, 5),
        market_brier_score=round(bs_mkt, 5) if bs_mkt is not None else None,
        brier_skill_score=round(bss, 5) if bss is not None else None,
        factor_ablation=ablation,
        notes=notes,
    )
    repo.save_review(record)
    return record


def get_calibration_summary(repo: SQLiteRepository, last_n: int = 100) -> dict[str, Any]:
    """Aggregate historical calibration metrics and per-dimension Leave-One-Factor-Out scoreboard."""
    records = repo.list_reviewed_records(limit=last_n)
    n = len(records)
    if n == 0:
        return {
            "sample_count": 0,
            "avg_brier_score": None,
            "avg_log_loss": None,
            "avg_market_brier_score": None,
            "avg_brier_skill_score": None,
            "top1_accuracy": None,
            "factor_scoreboard": {code: 0.0 for code in DIMENSION_CODES},
            "recent_reviews": [],
        }

    avg_bs = sum(r["brier_score"] for r in records) / n
    avg_ll = sum(r["log_loss"] for r in records) / n

    mkt_bs_vals = [r["market_brier_score"] for r in records if r["market_brier_score"] is not None]
    avg_mkt_bs = (sum(mkt_bs_vals) / len(mkt_bs_vals)) if mkt_bs_vals else None
    overall_bss = (1.0 - avg_bs / avg_mkt_bs) if (avg_mkt_bs and avg_mkt_bs > 1e-9) else None

    hits = 0
    for r in records:
        probs = {"H": r["prob_home"], "D": r["prob_draw"], "A": r["prob_away"]}
        pred_top = max(probs, key=probs.get)
        if pred_top == r["outcome_90m"]:
            hits += 1

    factor_totals = {code: 0.0 for code in DIMENSION_CODES}
    for r in records:
        for code in DIMENSION_CODES:
            factor_totals[code] += float(r["factor_ablation"].get(code, 0.0))
    factor_avg = {code: round(val / n, 5) for code, val in factor_totals.items()}

    return {
        "sample_count": n,
        "avg_brier_score": round(avg_bs, 5),
        "avg_log_loss": round(avg_ll, 5),
        "avg_market_brier_score": round(avg_mkt_bs, 5) if avg_mkt_bs is not None else None,
        "avg_brier_skill_score": round(overall_bss, 5) if overall_bss is not None else None,
        "top1_accuracy": round(hits / n, 4),
        "factor_scoreboard": factor_avg,
        "recent_reviews": records[:20],
    }


def _apply_vector_to_params(base_params: dict[str, Any], vec: np.ndarray) -> dict[str, Any]:
    p = copy.deepcopy(base_params)
    dims = p["dimensions"]
    dims["d1_opponent_weighted_form"]["beta_residual_mode"] = round(float(vec[0]), 5)
    dims["d2_key_players"]["beta_attack_residual"] = round(float(vec[1]), 5)
    dims["d2_key_players"]["beta_defense_residual"] = round(float(vec[2]), 5)
    dims["d3_fitness_congestion"]["beta_attack"] = round(float(vec[3]), 5)
    dims["d3_fitness_congestion"]["beta_defense"] = round(float(vec[4]), 5)
    dims["d4_h2h_and_derby"]["beta_h2h_residual"] = round(float(vec[5]), 5)
    return p


def tune_model_params(
    repo: SQLiteRepository,
    base_params: dict[str, Any] | None = None,
    min_samples: int | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """No-lookahead Expanding-Window TimeSeriesSplit + L2-regularized offline beta calibration."""
    params = copy.deepcopy(base_params if base_params is not None else load_model_params())
    cal_cfg = params.get("calibration", {})
    req_min = int(min_samples if min_samples is not None else cal_cfg.get("min_samples_for_tuning", 100))
    l2_reg = float(cal_cfg.get("l2_prior_regularization", 0.05))
    n_splits = int(cal_cfg.get("time_series_splits", 5))

    samples = repo.load_chronological_training_samples()
    if len(samples) < req_min:
        raise ValueError(f"已复盘样本数仅 {len(samples)} 场，未达到最低调参门槛 {req_min} 场。")

    # Pre-extract deterministic saved D5 events so tuning never hits external LLM
    prepared = [(ctx, _reconstruct_d5_output(rep), outcome) for ctx, rep, outcome in samples]

    dims = params["dimensions"]
    prior_vec = np.array(
        [
            float(dims["d1_opponent_weighted_form"]["beta_residual_mode"]),
            float(dims["d2_key_players"]["beta_attack_residual"]),
            float(dims["d2_key_players"]["beta_defense_residual"]),
            float(dims["d3_fitness_congestion"]["beta_attack"]),
            float(dims["d3_fitness_congestion"]["beta_defense"]),
            float(dims["d4_h2h_and_derby"]["beta_h2h_residual"]),
        ],
        dtype=np.float64,
    )
    bounds = [
        (0.0, 0.35),   # d1 beta
        (0.0, 0.20),   # d2 att
        (0.0, 0.20),   # d2 def
        (0.0, 0.04),   # d3 att
        (0.0, 0.05),   # d3 def
        (0.0, 0.12),   # d4 h2h
    ]

    # Chronological Expanding Window split: first 80% for training/CV, final 20% strict holdout
    split_idx = max(10, int(len(prepared) * 0.80))
    train_set = prepared[:split_idx]
    holdout_set = prepared[split_idx:]

    def eval_mean_log_loss(vec: np.ndarray, subset: list[Any]) -> float:
        cand = _apply_vector_to_params(params, vec)
        engine = PredictionEngine(params=cand)
        losses = []
        for ctx, saved_d5, outcome in subset:
            rep = engine.predict_sync(ctx, pre_extracted_news=saved_d5)
            losses.append(compute_log_loss(rep.probabilities_90m.final_model, outcome))
        return float(sum(losses) / len(losses))

    def objective(vec: np.ndarray) -> float:
        # Expanding window fold average across train_set (no lookahead!)
        fold_size = max(1, len(train_set) // (n_splits + 1))
        val_losses = []
        for k in range(1, n_splits + 1):
            val_start = k * fold_size
            val_end = min(len(train_set), (k + 1) * fold_size)
            if val_start >= val_end:
                break
            val_losses.append(eval_mean_log_loss(vec, train_set[val_start:val_end]))
        mean_val_ll = float(sum(val_losses) / max(1, len(val_losses)))
        reg_pen = l2_reg * float(np.sum((vec - prior_vec) ** 2))
        return mean_val_ll + reg_pen

    prior_holdout_ll = eval_mean_log_loss(prior_vec, holdout_set)
    res = minimize(
        objective,
        x0=prior_vec,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 35, "ftol": 1e-4},
    )
    tuned_vec = res.x
    tuned_holdout_ll = eval_mean_log_loss(tuned_vec, holdout_set)

    candidate_params = _apply_vector_to_params(params, tuned_vec)
    old_ver = str(params.get("version", "1.0.0"))
    candidate_params["version"] = f"{old_ver}-tuned"

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(candidate_params, f, allow_unicode=True, sort_keys=False)

    return {
        "total_samples": len(prepared),
        "train_samples": len(train_set),
        "holdout_samples": len(holdout_set),
        "prior_holdout_log_loss": round(prior_holdout_ll, 5),
        "tuned_holdout_log_loss": round(tuned_holdout_ll, 5),
        "improved": tuned_holdout_ll < prior_holdout_ll,
        "prior_betas": [round(float(x), 5) for x in prior_vec],
        "tuned_betas": [round(float(x), 5) for x in tuned_vec],
        "output_path": str(output_path) if output_path else None,
        "candidate_params": candidate_params,
    }
