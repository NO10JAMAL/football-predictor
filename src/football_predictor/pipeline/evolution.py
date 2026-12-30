"""Periodic post-break / half-season gated rolling evolution engine (`football evolve`).

Workflow:
  1. Optionally fetch the latest completed European fixtures into project `data/historical_csv/`.
  2. Dynamically partition all available seasons into Warm-up / Time-Decayed Train / Val / Locked Gate Test.
  3. Train candidate time-decayed ML + break-decay bundle into a staging artifact without touching live production.
  4. Compare Candidate vs Incumbent on the Locked Gate Test across BOTH tracks (All-13 & Core-7 leagues).
  5. Promote Candidate to `data/models/ml_bundle.joblib` ONLY if it passes the anti-regression promotion gate,
     and append an audit record to `data/models/evolution_history.json`.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from football_predictor.domain.config_loader import find_project_root, load_model_params
from football_predictor.engine.ml_predictor import DEFAULT_MODEL_PATH, get_default_ml_predictor
from football_predictor.pipeline.backtester import ALL_10_SEASONS, download_historical_csvs
from football_predictor.pipeline.ml_benchmark import (
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
    WARMUP_SEASONS,
    run_formula_vs_ml_benchmark,
)


def detect_rolling_season_split(csv_dir: Path) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Auto-discover available 4-digit seasons and compute strict chronological rolling split."""
    found: set[str] = set()
    if csv_dir.exists():
        for p in csv_dir.glob("*.csv"):
            parts = p.stem.split("_")
            if len(parts) == 2 and len(parts[0]) == 4 and parts[0].isdigit():
                found.add(parts[0])
    seasons = tuple(sorted(found))
    if len(seasons) < 5:
        return ALL_10_SEASONS, WARMUP_SEASONS, TRAIN_SEASONS, VAL_SEASONS, TEST_SEASONS

    warmup = (seasons[0],)
    test = tuple(seasons[-2:])        # Latest 1.5~2 seasons as strict locked gate holdout
    val = (seasons[-3],)              # Preceding complete season for tuning / decay / blend selection
    train = tuple(seasons[1:-3])      # All earlier full seasons with gentle recency time-decay
    return seasons, warmup, train, val, test


def _compute_active_track_ll(summary: dict[str, Any], track_key: str, subset_key: str = "test_all_metrics") -> float:
    """Return the active production Log-Loss of a track according to its fusion decision."""
    tr = summary.get(track_key, {})
    metrics = tr.get(subset_key, {})
    is_mkt = track_key == "track_market"
    use_fusion = bool(
        summary.get("fusion_decisions", {}).get("market_fusion_wins" if is_mkt else "fundamental_fusion_wins", False)
    )
    chosen = "formula_plus_ml_fusion" if use_fusion else "dixon_coles_formula"
    return float(metrics.get(chosen, {}).get("log_loss", 99.0))


def evaluate_promotion_gate(
    candidate_summary: dict[str, Any],
    incumbent_summary: dict[str, Any] | None,
    force_promote: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Decide whether candidate passes strict anti-regression gate on Locked Holdout Test."""
    cand_mkt_all = _compute_active_track_ll(candidate_summary, "track_market", "test_all_metrics")
    cand_mkt_c7 = _compute_active_track_ll(candidate_summary, "track_market", "test_core7_metrics")
    cand_fund_all = _compute_active_track_ll(candidate_summary, "track_fundamental", "test_all_metrics")
    cand_fund_c7 = _compute_active_track_ll(candidate_summary, "track_fundamental", "test_core7_metrics")

    comparison: dict[str, Any] = {
        "candidate": {
            "market_all_ll": cand_mkt_all,
            "market_core7_ll": cand_mkt_c7,
            "fund_all_ll": cand_fund_all,
            "fund_core7_ll": cand_fund_c7,
        },
        "incumbent": None,
    }

    if force_promote:
        return True, "用户指定强制升级 (--force)，已直接晋级新版模型。", comparison
    if incumbent_summary is None:
        return True, "首次建立演化基线，无旧版本对比，直接晋级生效。", comparison

    inc_mkt_all = _compute_active_track_ll(incumbent_summary, "track_market", "test_all_metrics")
    inc_mkt_c7 = _compute_active_track_ll(incumbent_summary, "track_market", "test_core7_metrics")
    inc_fund_all = _compute_active_track_ll(incumbent_summary, "track_fundamental", "test_all_metrics")
    inc_fund_c7 = _compute_active_track_ll(incumbent_summary, "track_fundamental", "test_core7_metrics")

    comparison["incumbent"] = {
        "market_all_ll": inc_mkt_all,
        "market_core7_ll": inc_mkt_c7,
        "fund_all_ll": inc_fund_all,
        "fund_core7_ll": inc_fund_c7,
    }

    d_mkt_all = cand_mkt_all - inc_mkt_all
    d_mkt_c7 = cand_mkt_c7 - inc_mkt_c7
    d_fund_all = cand_fund_all - inc_fund_all
    d_fund_c7 = cand_fund_c7 - inc_fund_c7
    comparison["deltas"] = {
        "market_all_ll": round(d_mkt_all, 5),
        "market_core7_ll": round(d_mkt_c7, 5),
        "fund_all_ll": round(d_fund_all, 5),
        "fund_core7_ll": round(d_fund_c7, 5),
    }

    # Gate criteria: no meaningful regression on either track/Core-7 AND net improvement across active tracks
    no_regression = (d_mkt_all <= 0.0003) and (d_mkt_c7 <= 0.0004) and (d_fund_all <= 0.0003) and (d_fund_c7 <= 0.0004)
    net_improved = (d_mkt_all + d_fund_all) < 0.0 or (d_mkt_all <= 0.0 and d_fund_all <= 0.0)
    # Also allow promotion when test set grew (new completed matches arrived!) and no regression
    new_data_arrived = int(candidate_summary["dataset"]["n_test_all"]) > int(
        incumbent_summary.get("dataset", {}).get("n_test_all", 0)
    )

    if no_regression and (net_improved or new_data_arrived):
        reason = (
            f"通过防退化门禁：含赔率 ΔLL={d_mkt_all:+.5f}（核心7联赛 {d_mkt_c7:+.5f}），"
            f"无赔率 ΔLL={d_fund_all:+.5f}（核心7联赛 {d_fund_c7:+.5f}），已晋级生效。"
        )
        return True, reason, comparison

    reason = (
        f"未通过门禁，保留原冠军模型：候选版 含赔率 ΔLL={d_mkt_all:+.5f}（核心7 {d_mkt_c7:+.5f}），"
        f"无赔率 ΔLL={d_fund_all:+.5f}（核心7 {d_fund_c7:+.5f}）。"
    )
    return False, reason, comparison


def run_rolling_evolution(
    csv_dir: str | Path | None = None,
    model_path: str | Path | None = None,
    download_latest: bool = True,
    force_promote: bool = False,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full gated rolling evolution (fetch latest -> time-decayed retrain -> holdout gate -> audit)."""
    root = find_project_root()
    data_dir = Path(csv_dir) if csv_dir else (root / "data" / "historical_csv")
    prod_model = Path(model_path) if model_path else (root / DEFAULT_MODEL_PATH)
    prod_model.parent.mkdir(parents=True, exist_ok=True)
    summary_path = prod_model.parent / "benchmark_summary.json"
    history_path = prod_model.parent / "evolution_history.json"
    staging_model = prod_model.parent / "ml_bundle.candidate.joblib"

    # 1. Refresh latest season matches into project data/historical_csv/
    download_info: dict[str, Any] | None = None
    if download_latest:
        # Also include next season automatically if calendar has entered August of a new season
        today = date.today()
        seasons_to_sync = list(ALL_10_SEASONS)
        cur_start_yy = today.year % 100 if today.month >= 8 else (today.year - 1) % 100
        cur_code = f"{cur_start_yy:02d}{(cur_start_yy + 1) % 100:02d}"
        if cur_code not in seasons_to_sync:
            seasons_to_sync.append(cur_code)
        download_info = asyncio.run(
            download_historical_csvs(csv_dir=data_dir, seasons=tuple(seasons_to_sync), refresh_current=True)
        )

    # 2. Load incumbent benchmark summary for fair gate comparison
    incumbent_summary: dict[str, Any] | None = None
    if prod_model.exists() and summary_path.exists():
        try:
            incumbent_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            incumbent_summary = None

    # 3. Dynamically detect rolling split & train candidate into staging file
    all_s, warmup_s, train_s, val_s, test_s = detect_rolling_season_split(data_dir)
    cfg = params if params is not None else load_model_params()

    candidate_summary = run_formula_vs_ml_benchmark(
        csv_dir=data_dir,
        save_model_path=staging_model,
        params=cfg,
        all_seasons=all_s,
        warmup_seasons=warmup_s,
        train_seasons=train_s,
        val_seasons=val_s,
        test_seasons=test_s,
        season_decay_candidates=(1.00, 0.92, 0.85),
        write_summary_json=False,
    )

    # 4. Run anti-regression promotion gate
    promoted, gate_reason, gate_comparison = evaluate_promotion_gate(
        candidate_summary, incumbent_summary, force_promote=force_promote
    )

    if promoted:
        shutil.move(str(staging_model), str(prod_model))
        try:
            candidate_summary["model_artifact_path"] = str(prod_model.relative_to(root)).replace("\\", "/")
        except ValueError:
            candidate_summary["model_artifact_path"] = prod_model.name
        summary_path.write_text(json.dumps(candidate_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        get_default_ml_predictor().reload()
    else:
        if staging_model.exists():
            staging_model.unlink()

    # 5. Append concise audit log entry (keeps last 20 evolution runs)
    history: list[dict[str, Any]] = []
    if history_path.exists():
        try:
            parsed = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(parsed, list):
                history = parsed
        except Exception:
            history = []

    record = {
        "evolved_at_utc": datetime.now(timezone.utc).isoformat(),
        "promoted": promoted,
        "gate_reason": gate_reason,
        "version": candidate_summary.get("version"),
        "params_version": candidate_summary.get("params_version"),
        "split": {
            "warmup": list(warmup_s),
            "train": list(train_s),
            "val": list(val_s),
            "test": list(test_s),
        },
        "n_train": candidate_summary["dataset"]["n_train"],
        "n_val": candidate_summary["dataset"]["n_val"],
        "n_test_all": candidate_summary["dataset"]["n_test_all"],
        "selected_decays": {
            "market_logreg": candidate_summary["track_market"]["hyperparams"].get("logreg_season_decay"),
            "market_lgb": candidate_summary["track_market"]["hyperparams"].get("lgb_1x2", {}).get("season_decay"),
            "fund_logreg": candidate_summary["track_fundamental"]["hyperparams"].get("logreg_season_decay"),
            "fund_lgb": candidate_summary["track_fundamental"]["hyperparams"].get("lgb_1x2", {}).get("season_decay"),
        },
        "gate_comparison": gate_comparison,
    }
    history.insert(0, record)
    history_path.write_text(json.dumps(history[:20], ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "promoted": promoted,
        "gate_reason": gate_reason,
        "gate_comparison": gate_comparison,
        "download_info": download_info,
        "candidate_summary": candidate_summary,
        "history_path": str(history_path),
    }
