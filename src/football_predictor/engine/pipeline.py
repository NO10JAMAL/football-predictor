"""Master hybrid prediction pipeline combining Anchor + D1..D5 + Derby Compression + Dixon-Coles + UVI."""

from __future__ import annotations

import asyncio
import math
import uuid
from datetime import datetime, timezone
from typing import Any

from football_predictor.domain.config_loader import AppSettings, load_model_params
from football_predictor.domain.degradation import evaluate_completeness
from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    DimensionBreakdown,
    GoalsAndScorelines,
    ModelComparisonInfo,
    NewsEventExtractionOutput,
    PredictionReport,
    ProbabilitySummary,
    SecondaryEvidenceDirection,
    TargetSide,
)
from football_predictor.engine.anchor import compute_anchor, solve_implied_lambdas
from football_predictor.engine.dixon_coles import apply_temperature_scaling, compute_dixon_coles
from football_predictor.engine.fitness_factor import compute_fitness_factor
from football_predictor.engine.form_factor import compute_form_factor
from football_predictor.engine.h2h_derby_factor import compute_h2h_derby_factor
from football_predictor.engine.ml_predictor import get_default_ml_predictor
from football_predictor.engine.player_factor import compute_player_factor
from football_predictor.engine.sentiment_agent import (
    apply_sentiment_guardrails,
    compute_sentiment_factor,
    rule_based_extract_events,
)
from football_predictor.engine.volatility import compute_volatility_alert


class PredictionEngine:
    """Stateless, reproducible hybrid prediction core.

    Supports `disabled_dimension` for Leave-One-Factor-Out post-match ablation audits.
    """

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        settings: AppSettings | None = None,
        enable_ml_fusion: bool = True,
    ) -> None:
        self.params = params if params is not None else load_model_params()
        self.settings = settings
        self.enable_ml_fusion = enable_ml_fusion

    async def predict_async(
        self,
        ctx: CanonicalMatchContext,
        pre_extracted_news: NewsEventExtractionOutput | None = None,
        disabled_dimension: str | None = None,
    ) -> PredictionReport:
        anchor = compute_anchor(ctx, self.params)
        if disabled_dimension == "D5_NEWS_AND_CATALYST":
            d5_res = apply_sentiment_guardrails(
                NewsEventExtractionOutput(),
                allowed_articles=[],
                params=self.params,
                anchor_source=anchor.source,
            )
        else:
            d5_res = await compute_sentiment_factor(
                ctx=ctx,
                params=self.params,
                anchor_source=anchor.source,
                settings=self.settings,
                pre_extracted=pre_extracted_news,
            )
        return self._synthesize_sync(ctx, anchor, d5_res, disabled_dimension=disabled_dimension)

    def predict_sync(
        self,
        ctx: CanonicalMatchContext,
        pre_extracted_news: NewsEventExtractionOutput | None = None,
        disabled_dimension: str | None = None,
    ) -> PredictionReport:
        """Pure synchronous entry point safe inside both CLI and running async event loops (FastAPI/pytest)."""
        anchor = compute_anchor(ctx, self.params)
        if disabled_dimension == "D5_NEWS_AND_CATALYST":
            d5_res = apply_sentiment_guardrails(
                NewsEventExtractionOutput(),
                allowed_articles=[],
                params=self.params,
                anchor_source=anchor.source,
            )
        else:
            extracted = pre_extracted_news if pre_extracted_news is not None else rule_based_extract_events(ctx)
            d5_res = apply_sentiment_guardrails(
                raw_output=extracted,
                allowed_articles=ctx.raw_news_articles,
                params=self.params,
                anchor_source=anchor.source,
                home_confirmed_lineup=ctx.home.confirmed_lineup_available,
                away_confirmed_lineup=ctx.away.confirmed_lineup_available,
            )
        return self._synthesize_sync(ctx, anchor, d5_res, disabled_dimension=disabled_dimension)

    def _synthesize_sync(
        self,
        ctx: CanonicalMatchContext,
        anchor: Any,
        d5_res: Any,
        disabled_dimension: str | None = None,
    ) -> PredictionReport:
        completeness = evaluate_completeness(ctx)

        # Recompute anchor if fallback derby changed HFA in ClubElo fallback mode
        effective_derby_tier = max(ctx.h2h_and_rivalry.derby_tier, d5_res.rivalry_fallback_tier)
        if effective_derby_tier != ctx.h2h_and_rivalry.derby_tier:
            anchor = compute_anchor(ctx, self.params, effective_derby_tier=effective_derby_tier)

        # Extract explicit D5 dressing-room morale hints to synergize with D1 post-thrashing shock
        home_morale: str | None = None
        away_morale: str | None = None
        for ev in d5_res.breakdown.cited_events:
            if ev.secondary_evidence_direction == SecondaryEvidenceDirection.SLIGHT_POSITIVE_RALLY:
                if ev.target_team == TargetSide.HOME:
                    home_morale = "RALLY"
                elif ev.target_team == TargetSide.AWAY:
                    away_morale = "RALLY"
            elif ev.secondary_evidence_direction == SecondaryEvidenceDirection.SLIGHT_NEGATIVE_COLLAPSE:
                if ev.target_team == TargetSide.HOME:
                    home_morale = "COLLAPSE"
                elif ev.target_team == TargetSide.AWAY:
                    away_morale = "COLLAPSE"

        anchor_gap = math.log(max(anchor.lambda_home, 1e-4) / max(anchor.lambda_away, 1e-4))
        d1 = compute_form_factor(
            ctx,
            self.params,
            anchor.source,
            home_news_morale=home_morale,
            away_news_morale=away_morale,
        )
        d2 = compute_player_factor(ctx, self.params, anchor.source)
        d3 = compute_fitness_factor(ctx, self.params, anchor.source)
        d4, kappa, eta_derby, delta_rho = compute_h2h_derby_factor(
            ctx,
            self.params,
            fallback_derby_tier=d5_res.rivalry_fallback_tier,
            anchor_source=anchor.source,
            anchor_log_lambda_gap=anchor_gap,
        )
        d5 = d5_res.breakdown

        # Optional ablation zero-out for post-match factor attribution
        if disabled_dimension == "D1_OPPONENT_WEIGHTED_FORM":
            d1 = d1.model_copy(update={"delta_log_lambda_home": 0.0, "delta_log_lambda_away": 0.0, "volatility_boost": 0.0})
        elif disabled_dimension == "D2_KEY_PLAYERS":
            d2 = d2.model_copy(update={"delta_log_lambda_home": 0.0, "delta_log_lambda_away": 0.0})
        elif disabled_dimension == "D3_FITNESS_CONGESTION":
            d3 = d3.model_copy(update={"delta_log_lambda_home": 0.0, "delta_log_lambda_away": 0.0, "volatility_boost": 0.0})
        elif disabled_dimension == "D4_H2H_AND_DERBY":
            d4 = d4.model_copy(
                update={
                    "delta_log_lambda_home": 0.0,
                    "delta_log_lambda_away": 0.0,
                    "delta_rho": 0.0,
                    "derby_compression_kappa": 1.0,
                    "volatility_boost": 0.0,
                }
            )
            kappa, eta_derby, delta_rho = 1.0, 1.0, 0.0

        dimensions: list[DimensionBreakdown] = [d1, d2, d3, d4, d5]

        # 1. Bounded sum of log-lambda residuals
        guard_cfg = self.params.get("global_guardrails", {})
        r_max = float(guard_cfg.get("max_total_log_lambda_residual", 0.35))
        max_goals = int(guard_cfg.get("max_goals_matrix", 8))

        raw_r_h = sum(d.delta_log_lambda_home for d in dimensions)
        raw_r_a = sum(d.delta_log_lambda_away for d in dimensions)
        r_h = max(-r_max, min(r_max, raw_r_h))
        r_a = max(-r_max, min(r_max, raw_r_a))

        lam_h_tilde = anchor.lambda_home * math.exp(r_h)
        lam_a_tilde = anchor.lambda_away * math.exp(r_a)

        # 2. Derby/Rivalry gap compression operator
        total_tilde = lam_h_tilde + lam_a_tilde
        log_ratio = math.log(max(lam_h_tilde, 1e-4) / max(lam_a_tilde, 1e-4))
        d_star = kappa * log_ratio
        t_star = eta_derby * total_tilde

        exp_d = math.exp(max(-10.0, min(10.0, d_star)))
        lam_h_star = t_star * exp_d / (1.0 + exp_d)
        lam_a_star = t_star / (1.0 + exp_d)

        # 3. Dixon-Coles matrix with rho feasibility clamping
        rho_bounds_raw = self.params.get("anchor", {}).get("rho_bounds", [-0.25, 0.05])
        rho_bounds = (float(rho_bounds_raw[0]), float(rho_bounds_raw[1]))
        rho_target = anchor.rho_base + delta_rho

        dc_res = compute_dixon_coles(
            lambda_home=lam_h_star,
            lambda_away=lam_a_star,
            rho=rho_target,
            max_goals=max_goals,
            rho_bounds=rho_bounds,
        )

        # 4. High-pressure catalyst entropy temperature scaling (pure formula outcome)
        tau = 1.0 if disabled_dimension == "D5_NEWS_AND_CATALYST" else d5_res.temperature_tau
        formula_final_probs = apply_temperature_scaling(dc_res.probs, tau)
        final_probs = formula_final_probs

        # 4b. Dual-mode Formula vs ML comparison & selective auto-fusion
        #   - Track B (MARKET_ODDS): Formula won 6,711-match blind test -> Formula stays primary, ML shown side-by-side.
        #   - Track A (CLUBELO_FALLBACK / no odds): ML beat Formula at p=0.004 -> ML upgrades base 1X2, then live
        #     online-only D2 (injuries/confirmed XI) + D5 (real-time news) + temperature tau are overlaid cleanly.
        model_comparison: ModelComparisonInfo | None = None
        if self.enable_ml_fusion and disabled_dimension is None:
            has_mkt = anchor.source == AnchorSource.MARKET_ODDS
            ml_out = get_default_ml_predictor().predict(
                ctx=ctx,
                params=self.params,
                formula_base_probs=dc_res.probs,
                has_market_odds=has_mkt,
                precomputed_market_probs=anchor.market_probs if has_mkt else None,
                precomputed_market_lambdas=(anchor.lambda_home, anchor.lambda_away) if has_mkt else None,
            )
            if ml_out is not None:
                if ml_out.ml_weight > 0.0:
                    # Invert ML-upgraded base 1X2 into Dixon-Coles lambdas anchored to t_star, then overlay live D2 + D5
                    ml_lh_base, ml_la_base = solve_implied_lambdas(
                        p_mkt=ml_out.blended_base_probs,
                        over_2_5_prob=None,
                        avg_goals=max(1.2, min(4.8, t_star)),
                        rho0=rho_target,
                        max_goals=max_goals,
                        rho_bounds=rho_bounds,
                    )
                    live_r_h = max(-r_max, min(r_max, d2.delta_log_lambda_home + d5.delta_log_lambda_home))
                    live_r_a = max(-r_max, min(r_max, d2.delta_log_lambda_away + d5.delta_log_lambda_away))
                    lam_h_star = max(0.15, min(5.0, ml_lh_base * math.exp(live_r_h)))
                    lam_a_star = max(0.15, min(5.0, ml_la_base * math.exp(live_r_a)))
                    dc_res = compute_dixon_coles(
                        lambda_home=lam_h_star,
                        lambda_away=lam_a_star,
                        rho=rho_target,
                        max_goals=max_goals,
                        rho_bounds=rho_bounds,
                    )
                    final_probs = apply_temperature_scaling(dc_res.probs, tau)
                    active_mode = "ML_FUSION_PRIMARY"
                else:
                    active_mode = "FORMULA_PRIMARY"

                # Compare top picks & probability spread between Formula and standalone ML
                f_top = max(("主胜", formula_final_probs.home), ("平局", formula_final_probs.draw), ("客胜", formula_final_probs.away), key=lambda x: x[1])[0]
                m_top = max(("主胜", ml_out.ml_probs.home), ("平局", ml_out.ml_probs.draw), ("客胜", ml_out.ml_probs.away), key=lambda x: x[1])[0]
                max_gap = max(
                    abs(formula_final_probs.home - ml_out.ml_probs.home),
                    abs(formula_final_probs.draw - ml_out.ml_probs.draw),
                    abs(formula_final_probs.away - ml_out.ml_probs.away),
                )
                if f_top == m_top and max_gap < 0.05:
                    agree_txt = f"公式与 ML 观点一致（均看{f_top}，最大分歧仅 {max_gap*100:.1f}%）"
                elif f_top == m_top:
                    agree_txt = f"公式与 ML 方向一致（均看{f_top}），但胜率把握度相差 {max_gap*100:.1f}%"
                else:
                    agree_txt = f"注意分歧：公式偏{f_top}、ML偏{m_top}（最大分歧 {max_gap*100:.1f}%）"

                if active_mode == "ML_FUSION_PRIMARY":
                    mode_txt = "无赔率场景已自动启用 ML 融合引擎（6,711 场盲测显著跑赢纯公式 p=0.004）并叠加实时 D2 伤停与 D5 舆情。"
                else:
                    mode_txt = "含赔率场景以盲测冠军 Dixon-Coles 混合公式为主概率，ML 模型作同屏交叉验证参考。"

                model_comparison = ModelComparisonInfo(
                    formula_probs=formula_final_probs,
                    ml_probs=ml_out.ml_probs,
                    ml_model_name=ml_out.ml_model_name,
                    active_mode=active_mode,
                    formula_weight=ml_out.formula_weight,
                    ml_weight=ml_out.ml_weight,
                    trained_matches=ml_out.trained_matches,
                    consensus_note=f"{agree_txt}。{mode_txt}",
                )

        # 5. Volatility & Upset Alert (UVI)
        shock_regimes = [
            str((d1.detail_metrics.get("home_shock") or {}).get("regime", "NONE")),
            str((d1.detail_metrics.get("away_shock") or {}).get("regime", "NONE")),
        ]
        break_uvi = float(d1.detail_metrics.get("break_uvi_boost", 0.0) or 0.0) if disabled_dimension != "D1_OPPONENT_WEIGHTED_FORM" else 0.0
        break_regimes = list(d1.detail_metrics.get("break_regimes") or []) if disabled_dimension != "D1_OPPONENT_WEIGHTED_FORM" else []
        uvi = compute_volatility_alert(
            derby_tier=effective_derby_tier if disabled_dimension != "D4_H2H_AND_DERBY" else 0,
            derby_name=ctx.h2h_and_rivalry.derby_name,
            derby_uvi_boost=d4.volatility_boost,
            catalyst_uvi_boost=d5.volatility_boost,
            fatigue_cliff_points=d3.volatility_boost,
            final_probs=final_probs,
            market_probs=anchor.market_probs,
            completeness=completeness,
            params=self.params,
            post_thrashing_boost=d1.volatility_boost,
            post_thrashing_regimes=[r for r in shock_regimes if r not in ("NONE", "BREAK_CLEARED")],
            break_uvi_boost=break_uvi,
            break_regimes=break_regimes,
        )

        delta_vs_anchor = {
            "home": round(final_probs.home - anchor.anchor_probs.home, 5),
            "draw": round(final_probs.draw - anchor.anchor_probs.draw, 5),
            "away": round(final_probs.away - anchor.anchor_probs.away, 5),
        }

        now_utc = datetime.now(timezone.utc)
        snap_id = f"snap_{now_utc.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        narrative = self._compose_narrative(
            ctx,
            anchor.source.value,
            final_probs,
            uvi.headline,
            d5_res.narrative_note,
            ml_fusion_active=(model_comparison is not None and model_comparison.active_mode == "ML_FUSION_PRIMARY"),
        )

        return PredictionReport(
            snapshot_id=snap_id,
            match_uid=ctx.match_uid,
            home_team=ctx.home.display_name,
            away_team=ctx.away.display_name,
            home_team_id=ctx.home.team_id,
            away_team_id=ctx.away.team_id,
            kickoff_date=ctx.kickoff_date,
            competition_name=ctx.competition.name,
            stage=ctx.stage,
            anchor_source=anchor.source,
            created_at_utc=now_utc,
            params_version=str(self.params.get("version", "1.0.0")),
            data_completeness=completeness,
            probabilities_90m=ProbabilitySummary(
                market_prior=anchor.market_probs,
                anchor_prior=anchor.anchor_probs,
                final_model=final_probs,
                delta_vs_anchor=delta_vs_anchor,
            ),
            goals_and_scorelines=GoalsAndScorelines(
                lambda_home_prior=round(anchor.lambda_home, 3),
                lambda_away_prior=round(anchor.lambda_away, 3),
                lambda_home=round(lam_h_star, 3),
                lambda_away=round(lam_a_star, 3),
                rho=round(dc_res.rho_effective, 4),
                temperature_tau=tau,
                over_2_5_prob=round(dc_res.over_2_5_prob, 5),
                btts_prob=round(dc_res.btts_prob, 5),
                top_scorelines=dc_res.top_scorelines,
                matrix_0_to_5=dc_res.matrix_0_to_5,
            ),
            volatility_alert=uvi,
            five_dimension_breakdown=dimensions,
            model_comparison=model_comparison,
            narrative_summary=narrative,
        )

    @staticmethod
    def _compose_narrative(
        ctx: CanonicalMatchContext,
        anchor_source: str,
        final_probs: Any,
        uvi_headline: str,
        news_note: str,
        ml_fusion_active: bool = False,
    ) -> str:
        if anchor_source == "MARKET_ODDS":
            anchor_cn = "去水市场赔率先验"
        elif ml_fusion_active:
            anchor_cn = "10 赛季机器学习融合基线（无赔率自动升级）"
        else:
            anchor_cn = "ClubElo 跨级别纯基本面基线"
        parts = [
            f"本场 {ctx.home.display_name} vs {ctx.away.display_name}（{ctx.competition.name}，90分钟常规赛果）"
            f"以{anchor_cn}为锚点，综合五大维度残差后给出胜/平/负概率 "
            f"{final_probs.home*100:.1f}% / {final_probs.draw*100:.1f}% / {final_probs.away*100:.1f}%。",
            f"波动预警：{uvi_headline}。",
        ]
        if news_note:
            parts.append(news_note)
        return " ".join(parts)
