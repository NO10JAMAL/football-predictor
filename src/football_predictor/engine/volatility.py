"""Upset & Volatility Index (UVI, 0-100) computation and risk-tag classification."""

from __future__ import annotations

from typing import Any

from football_predictor.domain.schemas import (
    CompletenessReport,
    OutcomeProbabilities,
    VolatilityAlert,
    VolatilityLevel,
)


def compute_volatility_alert(
    derby_tier: int,
    derby_name: str | None,
    derby_uvi_boost: float,
    catalyst_uvi_boost: float,
    fatigue_cliff_points: float,
    final_probs: OutcomeProbabilities,
    market_probs: OutcomeProbabilities | None,
    completeness: CompletenessReport,
    params: dict[str, Any],
    post_thrashing_boost: float = 0.0,
    post_thrashing_regimes: list[str] | None = None,
    break_uvi_boost: float = 0.0,
    break_regimes: list[str] | None = None,
) -> VolatilityAlert:
    """Synthesize the 0-100 Upset & Volatility Index from risk sources including thrashing & break regimes."""
    uvi_cfg = params.get("volatility_alert_uvi", {})
    max_div = float(uvi_cfg.get("max_market_divergence_points", 20.0))
    div_mult = float(uvi_cfg.get("market_divergence_multiplier", 150.0))
    max_unc = float(uvi_cfg.get("max_uncertainty_points", 15.0))
    thresholds = uvi_cfg.get("thresholds", {})

    v_derby = float(derby_uvi_boost)
    v_catalyst = min(25.0, float(catalyst_uvi_boost) + min(14.0, float(post_thrashing_boost)))
    v_fatigue = min(float(uvi_cfg.get("max_fatigue_cliff_points", 18.0)), float(fatigue_cliff_points))
    v_break = min(10.0, max(0.0, float(break_uvi_boost)))

    if market_probs is not None:
        max_abs_diff = max(
            abs(final_probs.home - market_probs.home),
            abs(final_probs.draw - market_probs.draw),
            abs(final_probs.away - market_probs.away),
        )
        v_diverge = min(max_div, max_abs_diff * div_mult)
    else:
        v_diverge = 0.0

    v_uncert = min(max_unc, float(completeness.uncertainty_penalty))

    raw_score = v_derby + v_catalyst + v_fatigue + v_diverge + v_uncert + v_break
    score = int(round(max(0.0, min(100.0, raw_score))))

    low_hi = int(thresholds.get("LOW", [0, 25])[1])
    med_hi = int(thresholds.get("MEDIUM", [26, 50])[1])
    high_hi = int(thresholds.get("HIGH", [51, 75])[1])

    if score <= low_hi:
        level = VolatilityLevel.LOW
    elif score <= med_hi:
        level = VolatilityLevel.MEDIUM
    elif score <= high_hi:
        level = VolatilityLevel.HIGH
    else:
        level = VolatilityLevel.EXTREME

    risk_tags: list[str] = []
    reasons: list[str] = []
    if derby_tier >= 3:
        risk_tags.append("TIER3_DERBY_COMPRESSION")
        reasons.append(f"Tier 3 血仇德比（{derby_name or '死敌对阵'}）强弱差距压缩")
    elif derby_tier == 2:
        risk_tags.append("TIER2_DERBY_INTENSITY")
        reasons.append(f"Tier 2 强宿敌德比（{derby_name or '德比战'}）高烈度对抗")

    if float(catalyst_uvi_boost) >= 12.0:
        risk_tags.append("PRESSURE_CATALYST_REBOUND_RISK")
        reasons.append("赛前高压舆情催化剂（谨防逆境反弹或心态失衡）")

    regimes = set(post_thrashing_regimes or [])
    if "BOUNCE_BACK_RALLY" in regimes:
        risk_tags.append("POST_THRASHING_BOUNCE_RISK")
        reasons.append("上场惨败后触发知耻后勇反弹信号（易现高波动分胜负）")
    if "SLUMP_COLLAPSE" in regimes:
        risk_tags.append("POST_THRASHING_COLLAPSE_RISK")
        reasons.append("连败叠加惨败触发士气崩盘风险")
    if "MIXED_SHOCK" in regimes:
        risk_tags.append("POST_THRASHING_VOLATILITY")
        reasons.append("上场惨败带来次战心理不确定性")

    b_regs = set(break_regimes or [])
    if "SUMMER_BREAK" in b_regs:
        risk_tags.append("POST_SUMMER_BREAK_RUST")
        reasons.append("跨休赛期新赛季初段（旧状态已大幅衰减，磨合不确定性偏高）")
    elif "WINTER_BREAK" in b_regs:
        risk_tags.append("POST_WINTER_BREAK_RETURN")
        reasons.append("冬歇期/长间歇复赛（已自动折减冬歇前旧状态权重）")
    elif "INTL_BREAK" in b_regs and v_break > 0:
        risk_tags.append("POST_INTL_BREAK")
        reasons.append("国际比赛日间歇期归来（旧状态权重温和衰减）")

    if v_fatigue >= 8.0:
        risk_tags.append("FATIGUE_CLIFF_ASYMMETRY")
        reasons.append("显著赛程体能差（密集赛程侧下半场崩盘风险）")

    if v_diverge >= 10.0:
        risk_tags.append("MODEL_MARKET_DIVERGENCE")
        reasons.append("模型概率显著偏离市场共识（存在潜在冷门/定价偏差）")

    if v_uncert >= 8.0:
        risk_tags.append("LINEUP_OR_DATA_UNCERTAINTY")
        reasons.append("首发尚未官宣或部分核心状态待定")

    level_label = {
        VolatilityLevel.LOW: "低波动 / 格局清晰",
        VolatilityLevel.MEDIUM: "中波动 / 关注边际变量",
        VolatilityLevel.HIGH: "高波动 / 冷门预警",
        VolatilityLevel.EXTREME: "极高熵 / 剧本高危局",
    }[level]

    headline = f"{level_label}：" + (" + ".join(reasons) if reasons else "基本面与市场整体一致，无异常催化因子")

    return VolatilityAlert(
        uvi_score=score,
        level=level,
        headline=headline,
        risk_tags=risk_tags,
        components={
            "derby": round(v_derby, 2),
            "catalyst": round(v_catalyst, 2),
            "fatigue_cliff": round(v_fatigue, 2),
            "break_rust": round(v_break, 2),
            "market_divergence": round(v_diverge, 2),
            "uncertainty": round(v_uncert, 2),
        },
    )
