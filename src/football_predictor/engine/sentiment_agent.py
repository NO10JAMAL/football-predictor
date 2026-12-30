"""D5: Real-Time News & Non-Linear Event Catalyst Engine with 5 Code-Level Anti-Hallucination Guardrails.

Supports:
  1. Optional OpenAI-compatible LLM extraction (DeepSeek / Gemini / Qwen / OpenAI / Ollama).
  2. Deterministic zero-key rule-based fallback extractor when LLM_API_KEY is not configured.
  3. Five unbypassable Python guardrails protecting against fabricated URLs, rumors, and linear overreaction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from football_predictor.domain.config_loader import AppSettings
from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    DimensionBreakdown,
    EventCategory,
    EvidenceSource,
    ExtractedEvent,
    NewsEventExtractionOutput,
    RawNewsArticle,
    RivalryFallbackDetection,
    SecondaryEvidenceDirection,
    SourceTier,
    TargetSide,
)

TIER_RANK = {SourceTier.A: 3, SourceTier.B: 2, SourceTier.C: 1}


@dataclass(frozen=True)
class SentimentResult:
    breakdown: DimensionBreakdown
    catalyst_volatility_boost: float
    temperature_tau: float
    rivalry_fallback_tier: int
    narrative_note: str
    dropped_hallucinated_events: int


SYSTEM_PROMPT = """你是一名严谨的足球赛前情报结构化分析师。你只能基于用户提供的真实新闻摘要列表提取事件，严禁凭记忆补充任何外部事实或编造 URL。

核心规则：
1. 必须将事件严格归类为以下四种 `event_category` 之一：
   - HARD_NEGATIVE: 确定性硬减益（训练突发主力伤病、停赛、欠薪罢训、将帅公开决裂）。仅可依据 Tier A/B 信源。
   - HARD_POSITIVE: 确定性硬增益（核心火线复出、新帅上任前1-2场蜜月、保级/争冠明确生死战意）。
   - PRESSURE_CATALYST: 高压催化剂（球迷围堵大巴、赛前抗议、连败下课危机、媒体口诛笔伐）。
     【重要】高压事件绝不能直接当作普通坏消息大扣分！若仅见外界压力且更衣室态度不明，设 secondary_evidence_direction="AMBIGUOUS" 且 recommended_delta_log_lambda=0.0，重点给予高 volatility_boost(15~25)；仅当原文明确显示更衣室团结表态背水一战时设 "SLIGHT_POSITIVE_RALLY" (0.02~0.06)，或明确显示内讧甩锅时设 "SLIGHT_NEGATIVE_COLLAPSE" (-0.06~-0.02)。
   - ROTATION_SIGNAL: 主帅赛前明示杯赛留力/大轮换。
2. 每条事件必须引用输入新闻中的真实 `url`（完全原样复制，严禁编造或修改），同一件事多个媒体报道必须合并为同一个 `event_key`。
3. 严格输出 JSON，不要输出 Markdown 代码块以外的多余说明，Schema 如下：
{
  "events": [
    {
      "event_key": "short_snake_case_key",
      "target_team": "HOME" | "AWAY" | "BOTH",
      "event_category": "HARD_NEGATIVE" | "HARD_POSITIVE" | "PRESSURE_CATALYST" | "ROTATION_SIGNAL",
      "summary": "简明中文摘要",
      "secondary_evidence_direction": "SLIGHT_POSITIVE_RALLY" | "SLIGHT_NEGATIVE_COLLAPSE" | "AMBIGUOUS",
      "recommended_delta_log_lambda": 0.0,
      "volatility_boost": 0.0,
      "confidence": 0.8,
      "already_priced_in_market": false,
      "sources": [
        {
          "source_name": "媒体名",
          "source_tier": "A" | "B" | "C",
          "url": "必须与输入完全一致的URL",
          "quote": "支撑该判断的原文短句"
        }
      ]
    }
  ],
  "rivalry_fallback_detected": {
    "is_derby": false,
    "suggested_tier": 0,
    "reason": null
  },
  "overall_narrative_note": "一句话总结赛前舆情态势"
}
"""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


def rule_based_extract_events(ctx: CanonicalMatchContext) -> NewsEventExtractionOutput:
    """Zero-key deterministic rule-based extractor used when LLM_API_KEY is absent or LLM call fails."""
    home_tokens = {ctx.home.display_name.lower(), ctx.home.team_id.replace("_", " ").lower()}
    away_tokens = {ctx.away.display_name.lower(), ctx.away.team_id.replace("_", " ").lower()}

    pressure_kw = (
        "protest",
        "block",
        "bus",
        "sack",
        "under fire",
        "pressure",
        "fury",
        "backlash",
        "围堵",
        "大巴",
        "抗议",
        "下课",
        "口诛笔伐",
    )
    rally_kw = ("united", "fight back", "rally", "backing", "together", "背水一战", "团结", "力挺", "血性")
    collapse_kw = ("rift", "bust-up", "revolt", "refuse to play", "内讧", "决裂", "甩锅", "罢训")
    hard_neg_kw = ("ruled out", "injured", "injury blow", "suspended", "torn", "hamstring", "伤缺", "停赛", "重伤", "缺阵")
    hard_pos_kw = ("returns", "fit again", "back in training", "new manager", "appointed", "复出", "新帅", "换帅", "首秀")
    rotation_kw = ("rotate", "rotation", "rest key", "play youngsters", "轮换", "留力", "替补出战")
    derby_kw = ("derby", "rivalry", "bitter rivals", "德比", "死敌")

    events: list[ExtractedEvent] = []
    seen_keys: set[str] = set()
    derby_detected = False

    for idx, art in enumerate(ctx.raw_news_articles):
        text = f"{art.title} {art.snippet}".lower()

        if any(k in text for k in derby_kw):
            derby_detected = True

        # Infer target side
        if art.target_hint in (TargetSide.HOME, TargetSide.AWAY):
            target = art.target_hint
        else:
            in_home = any(t and t in text for t in home_tokens)
            in_away = any(t and t in text for t in away_tokens)
            if in_home and not in_away:
                target = TargetSide.HOME
            elif in_away and not in_home:
                target = TargetSide.AWAY
            else:
                target = TargetSide.HOME if idx % 2 == 0 else TargetSide.AWAY

        src = EvidenceSource(
            source_name=art.source_name,
            source_tier=art.source_tier,
            url=art.url,
            published_at_utc=art.published_at_utc,
            quote=(art.snippet or art.title)[:180],
        )

        # Priority 1: Pressure catalyst (anti-linear!)
        if any(k in text for k in pressure_kw):
            if any(k in text for k in rally_kw):
                sec_dir = SecondaryEvidenceDirection.SLIGHT_POSITIVE_RALLY
                rec_delta = 0.03
            elif any(k in text for k in collapse_kw):
                sec_dir = SecondaryEvidenceDirection.SLIGHT_NEGATIVE_COLLAPSE
                rec_delta = -0.04
            else:
                sec_dir = SecondaryEvidenceDirection.AMBIGUOUS
                rec_delta = 0.0
            key = f"{target.value.lower()}_pressure_catalyst"
            if key not in seen_keys:
                seen_keys.add(key)
                events.append(
                    ExtractedEvent(
                        event_key=key,
                        target_team=target,
                        event_category=EventCategory.PRESSURE_CATALYST,
                        summary=f"赛前高压舆情催化：{art.title[:70]}",
                        secondary_evidence_direction=sec_dir,
                        recommended_delta_log_lambda=rec_delta,
                        volatility_boost=20.0,
                        confidence=0.80,
                        sources=[src],
                    )
                )
            continue

        # Priority 2: Rotation signal
        if any(k in text for k in rotation_kw):
            key = f"{target.value.lower()}_rotation_signal"
            if key not in seen_keys:
                seen_keys.add(key)
                events.append(
                    ExtractedEvent(
                        event_key=key,
                        target_team=target,
                        event_category=EventCategory.ROTATION_SIGNAL,
                        summary=f"赛前轮换留力信号：{art.title[:70]}",
                        recommended_delta_log_lambda=-0.05,
                        volatility_boost=8.0,
                        confidence=0.72,
                        sources=[src],
                    )
                )
            continue

        # Priority 3: Hard positive
        if any(k in text for k in hard_pos_kw):
            key = f"{target.value.lower()}_hard_positive"
            if key not in seen_keys:
                seen_keys.add(key)
                events.append(
                    ExtractedEvent(
                        event_key=key,
                        target_team=target,
                        event_category=EventCategory.HARD_POSITIVE,
                        summary=f"利好消息（复出/换帅）：{art.title[:70]}",
                        recommended_delta_log_lambda=0.04,
                        volatility_boost=5.0,
                        confidence=0.75,
                        sources=[src],
                    )
                )
            continue

        # Priority 4: Hard negative
        if any(k in text for k in hard_neg_kw):
            key = f"{target.value.lower()}_hard_negative"
            if key not in seen_keys:
                seen_keys.add(key)
                events.append(
                    ExtractedEvent(
                        event_key=key,
                        target_team=target,
                        event_category=EventCategory.HARD_NEGATIVE,
                        summary=f"赛前伤停/减员快讯：{art.title[:70]}",
                        recommended_delta_log_lambda=-0.05,
                        volatility_boost=8.0,
                        confidence=0.75,
                        sources=[src],
                    )
                )

    note = (
        "规则引擎已基于实时新闻完成结构化事件抽取（未配置 LLM API Key，配置后可升级深度语义解读）。"
        if ctx.raw_news_articles
        else "本次未获取到有效赛前新闻摘要，舆情维度保持中性。"
    )
    return NewsEventExtractionOutput(
        events=events,
        rivalry_fallback_detected=RivalryFallbackDetection(
            is_derby=derby_detected,
            suggested_tier=1 if derby_detected else 0,
            reason="新闻标题/摘要中检测到德比或宿敌关键词" if derby_detected else None,
        ),
        overall_narrative_note=note,
    )


async def call_llm_extractor(
    ctx: CanonicalMatchContext,
    settings: AppSettings,
    max_articles: int = 15,
) -> NewsEventExtractionOutput | None:
    """Call OpenAI-compatible LLM API to extract structured news events. Returns None on failure."""
    if not settings.has_llm_key or not ctx.raw_news_articles:
        return None

    try:
        from openai import AsyncOpenAI
    except ImportError:
        return None

    articles = ctx.raw_news_articles[:max_articles]
    payload = {
        "home_team": ctx.home.display_name,
        "away_team": ctx.away.display_name,
        "competition": ctx.competition.name,
        "kickoff_date": str(ctx.kickoff_date),
        "articles": [
            {
                "title": a.title,
                "source_name": a.source_name,
                "source_tier": a.source_tier.value,
                "url": a.url,
                "published_at_utc": a.published_at_utc.isoformat(),
                "snippet": a.snippet[:400],
            }
            for a in articles
        ],
    }

    client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=25.0,
    )
    try:
        resp = await client.chat.completions.create(
            model=settings.llm_model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        content = resp.choices[0].message.content or ""
        parsed = _extract_json_object(content)
        return NewsEventExtractionOutput.model_validate(parsed)
    except Exception:
        return None


def apply_sentiment_guardrails(
    raw_output: NewsEventExtractionOutput,
    allowed_articles: list[RawNewsArticle],
    params: dict[str, Any],
    anchor_source: AnchorSource,
    home_confirmed_lineup: bool = False,
    away_confirmed_lineup: bool = False,
) -> SentimentResult:
    """Enforce the 5 immutable Python anti-hallucination & anti-overreaction guardrails."""
    cfg = params.get("dimensions", {}).get("d5_news_catalyst", {})
    cred_map: dict[str, float] = cfg.get("source_credibility", {"A": 1.0, "B": 0.7, "C": 0.25})
    cat_caps: dict[str, list[float]] = cfg.get(
        "category_delta_caps",
        {
            "HARD_NEGATIVE": [-0.09, 0.0],
            "HARD_POSITIVE": [0.0, 0.08],
            "PRESSURE_CATALYST": [-0.06, 0.06],
            "ROTATION_SIGNAL": [-0.10, 0.0],
        },
    )
    max_total = float(cfg.get("max_abs_total_residual", 0.15))
    temp_cfg = cfg.get("catalyst_entropy_temperature", {})

    # Whitelist URLs -> authoritative source_tier from our own ingestion pipeline (never trust LLM upgrading tier!)
    article_by_url: dict[str, RawNewsArticle] = {a.url.strip(): a for a in allowed_articles if a.url.strip()}

    deduped: dict[str, tuple[ExtractedEvent, SourceTier]] = {}
    dropped_count = 0

    for ev in raw_output.events:
        # Guardrail 1: URL whitelist verification (kills fabricated URLs immediately)
        verified_sources: list[EvidenceSource] = []
        best_tier = SourceTier.C
        for s in ev.sources:
            clean_url = s.url.strip()
            if clean_url in article_by_url:
                real_art = article_by_url[clean_url]
                verified_src = EvidenceSource(
                    source_name=real_art.source_name,
                    source_tier=real_art.source_tier,
                    url=real_art.url,
                    published_at_utc=real_art.published_at_utc,
                    quote=s.quote or real_art.snippet[:160],
                )
                verified_sources.append(verified_src)
                if TIER_RANK[real_art.source_tier] > TIER_RANK[best_tier]:
                    best_tier = real_art.source_tier

        if not verified_sources:
            dropped_count += 1
            continue

        sanitized = ev.model_copy(update={"sources": verified_sources})

        # Guardrail 2: Deduplicate by event_key (keep highest source tier / confidence)
        key = sanitized.event_key.strip().lower()
        if key in deduped:
            prev_ev, prev_tier = deduped[key]
            if (TIER_RANK[best_tier], sanitized.confidence) > (TIER_RANK[prev_tier], prev_ev.confidence):
                deduped[key] = (sanitized, best_tier)
        else:
            deduped[key] = (sanitized, best_tier)

    delta_h = 0.0
    delta_a = 0.0
    total_vol_boost = 0.0
    catalyst_vol_boost = 0.0
    accepted_events: list[ExtractedEvent] = []

    for sanitized, best_tier in deduped.values():
        cred = float(cred_map.get(best_tier.value, 0.25))
        raw_delta = float(sanitized.recommended_delta_log_lambda)
        vol = float(sanitized.volatility_boost)

        # Guardrail 3: Tier C only sources cannot move directional probability
        if best_tier == SourceTier.C:
            raw_delta = 0.0
            vol = min(vol, 5.0)

        # Guardrail 4: Non-linear PRESSURE_CATALYST constraint
        if sanitized.event_category == EventCategory.PRESSURE_CATALYST:
            if sanitized.secondary_evidence_direction == SecondaryEvidenceDirection.AMBIGUOUS:
                raw_delta = 0.0
            elif sanitized.secondary_evidence_direction == SecondaryEvidenceDirection.SLIGHT_POSITIVE_RALLY:
                raw_delta = max(0.0, min(0.06, raw_delta if raw_delta > 0 else 0.03))
            elif sanitized.secondary_evidence_direction == SecondaryEvidenceDirection.SLIGHT_NEGATIVE_COLLAPSE:
                raw_delta = min(0.0, max(-0.06, raw_delta if raw_delta < 0 else -0.04))

        # Category-level hard bounds
        lo, hi = cat_caps.get(sanitized.event_category.value, [-0.08, 0.08])
        clamped_delta = max(float(lo), min(float(hi), raw_delta))

        # Prevent double counting rotation once confirmed starting XI is already captured in D2
        if sanitized.event_category == EventCategory.ROTATION_SIGNAL:
            if sanitized.target_team == TargetSide.HOME and home_confirmed_lineup:
                clamped_delta = 0.0
            elif sanitized.target_team == TargetSide.AWAY and away_confirmed_lineup:
                clamped_delta = 0.0

        # Market already-priced-in discount
        if anchor_source == AnchorSource.MARKET_ODDS and sanitized.already_priced_in_market:
            clamped_delta *= 0.30

        eff_delta = clamped_delta * sanitized.confidence * cred
        eff_vol = vol * (0.5 + 0.5 * sanitized.confidence)

        if sanitized.target_team == TargetSide.HOME:
            delta_h += eff_delta
        elif sanitized.target_team == TargetSide.AWAY:
            delta_a += eff_delta

        total_vol_boost += eff_vol
        if sanitized.event_category == EventCategory.PRESSURE_CATALYST:
            catalyst_vol_boost += eff_vol

        accepted_events.append(
            sanitized.model_copy(
                update={
                    "recommended_delta_log_lambda": round(eff_delta, 5),
                    "volatility_boost": round(eff_vol, 2),
                }
            )
        )

    # Guardrail 5: Hard per-team residual cap [-0.15, +0.15]
    delta_h = max(-max_total, min(max_total, delta_h))
    delta_a = max(-max_total, min(max_total, delta_a))
    catalyst_vol_boost = min(25.0, catalyst_vol_boost)
    total_vol_boost = min(25.0, total_vol_boost)

    # Entropy temperature scaling under strong high-pressure catalyst
    mod_thresh = float(temp_cfg.get("moderate_boost_threshold", 15.0))
    high_thresh = float(temp_cfg.get("high_boost_threshold", 22.0))
    if catalyst_vol_boost >= high_thresh:
        tau = float(temp_cfg.get("tau_high", 1.15))
    elif catalyst_vol_boost >= mod_thresh:
        tau = float(temp_cfg.get("tau_moderate", 1.08))
    else:
        tau = 1.0

    rivalry_tier = (
        int(raw_output.rivalry_fallback_detected.suggested_tier)
        if raw_output.rivalry_fallback_detected.is_derby
        else 0
    )

    h_disp = round(max(2.0, min(9.5, 6.0 + delta_h * 22.0)), 1)
    a_disp = round(max(2.0, min(9.5, 6.0 + delta_a * 22.0)), 1)

    if accepted_events:
        cats = ", ".join(sorted({e.event_category.value for e in accepted_events}))
        explanation = (
            f"已扫描 {len(allowed_articles)} 条实时新闻，核验通过 {len(accepted_events)} 条有效事件（类别：{cats}；"
            f"已拦截无效/编造来源 {dropped_count} 条），波动率增幅 +{total_vol_boost:.1f}"
            + (f"，触发高压催化剂熵拉平 τ={tau:.2f}。" if tau > 1.0 else "。")
        )
    elif allowed_articles:
        explanation = (
            f"已扫描 {len(allowed_articles)} 条赛前真实新闻，未触发极端伤停/轮换或高压催化事件（已拦截无效来源 {dropped_count} 条），舆情态势平稳。"
        )
    else:
        explanation = (
            f"未触发有效赛前事件修正（已拦截无效来源 {dropped_count} 条），舆情维度保持中性。"
            if dropped_count > 0
            else "暂未检索到近 7 天相关赛前新闻，D5 维度保持中性。"
        )

    breakdown = DimensionBreakdown(
        dimension="D5_NEWS_AND_CATALYST",
        label="实时舆情与事件催化",
        home_display_score=h_disp,
        away_display_score=a_disp,
        delta_log_lambda_home=round(delta_h, 5),
        delta_log_lambda_away=round(delta_a, 5),
        volatility_boost=round(total_vol_boost, 2),
        explanation=explanation,
        detail_metrics={
            "articles_scanned_count": len(allowed_articles),
            "scanned_articles": [
                {
                    "title": a.title[:100],
                    "source_name": a.source_name,
                    "source_tier": a.source_tier.value,
                    "url": a.url,
                }
                for a in allowed_articles[:6]
            ],
            "accepted_events_count": len(accepted_events),
            "dropped_hallucinated_events": dropped_count,
            "catalyst_volatility_boost": round(catalyst_vol_boost, 2),
            "temperature_tau": tau,
        },
        cited_events=accepted_events,
    )
    return SentimentResult(
        breakdown=breakdown,
        catalyst_volatility_boost=round(catalyst_vol_boost, 2),
        temperature_tau=tau,
        rivalry_fallback_tier=rivalry_tier,
        narrative_note=raw_output.overall_narrative_note,
        dropped_hallucinated_events=dropped_count,
    )


async def compute_sentiment_factor(
    ctx: CanonicalMatchContext,
    params: dict[str, Any],
    anchor_source: AnchorSource,
    settings: AppSettings | None = None,
    pre_extracted: NewsEventExtractionOutput | None = None,
) -> SentimentResult:
    """Run D5 sentiment extraction (pre-extracted / LLM / zero-key rule fallback) + 5 hard guardrails."""
    cfg = params.get("dimensions", {}).get("d5_news_catalyst", {})
    max_articles = int(cfg.get("max_articles_to_llm", 15))

    if pre_extracted is not None:
        raw_out = pre_extracted
    else:
        llm_out = await call_llm_extractor(ctx, settings, max_articles=max_articles) if settings else None
        raw_out = llm_out if llm_out is not None else rule_based_extract_events(ctx)

    return apply_sentiment_guardrails(
        raw_output=raw_out,
        allowed_articles=ctx.raw_news_articles,
        params=params,
        anchor_source=anchor_source,
        home_confirmed_lineup=ctx.home.confirmed_lineup_available,
        away_confirmed_lineup=ctx.away.confirmed_lineup_available,
    )
