"""Dual-stage snapshot comparison engine (e.g., EARLY_PRE_MATCH vs LINEUP_CONFIRMED)."""

from __future__ import annotations

from football_predictor.domain.schemas import (
    CanonicalMatchContext,
    ChangeDriver,
    PlayerAvailability,
    PredictionReport,
    SnapshotDiffReport,
    SnapshotRef,
)


def compute_snapshot_diff(
    prev_ctx: CanonicalMatchContext,
    prev_report: PredictionReport,
    curr_ctx: CanonicalMatchContext,
    curr_report: PredictionReport,
) -> SnapshotDiffReport:
    """Compare two consecutive snapshots of the same match and attribute probability shifts."""
    p0 = prev_report.probabilities_90m.final_model
    p1 = curr_report.probabilities_90m.final_model

    prob_shift = {
        "home": round(p1.home - p0.home, 5),
        "draw": round(p1.draw - p0.draw, 5),
        "away": round(p1.away - p0.away, 5),
    }
    uvi_shift = curr_report.volatility_alert.uvi_score - prev_report.volatility_alert.uvi_score

    drivers: list[ChangeDriver] = []

    # 1. Market odds movement
    o0 = prev_ctx.market_odds
    o1 = curr_ctx.market_odds
    if o0.available and o1.available and o0.home_win and o1.home_win and o0.away_win and o1.away_win:
        rel_h = abs(o1.home_win - o0.home_win) / max(o0.home_win, 1.0)
        rel_a = abs(o1.away_win - o0.away_win) / max(o0.away_win, 1.0)
        if max(rel_h, rel_a) >= 0.03:
            drivers.append(
                ChangeDriver(
                    dimension="MARKET_ODDS",
                    summary=(
                        f"临场欧赔发生变动：主胜 {o0.home_win:.2f}→{o1.home_win:.2f}，"
                        f"客胜 {o0.away_win:.2f}→{o1.away_win:.2f}。"
                    ),
                    magnitude=round(max(rel_h, rel_a), 4),
                )
            )

    avail_cn = {
        PlayerAvailability.CONFIRMED_XI: "官宣首发",
        PlayerAvailability.PROBABLE: "预计首发",
        PlayerAvailability.DOUBTFUL: "出战成疑",
        PlayerAvailability.OUT: "伤停缺阵",
        PlayerAvailability.BENCHED: "替补轮休",
    }

    # 2. Key player lineup / availability changes (captures cup rotation & late injury)
    player_changes: list[str] = []
    for side_label, prev_team, curr_team in (
        (curr_ctx.home.display_name, prev_ctx.home, curr_ctx.home),
        (curr_ctx.away.display_name, prev_ctx.away, curr_ctx.away),
    ):
        prev_map = {p.player_name: p.availability for p in prev_team.key_players}
        for p in curr_team.key_players:
            old_avail = prev_map.get(p.player_name)
            if old_avail is not None and old_avail != p.availability:
                old_lbl = avail_cn.get(old_avail, "赛前状态")
                if p.availability in (PlayerAvailability.BENCHED, PlayerAvailability.OUT):
                    tag = "突发替补轮休" if p.availability == PlayerAvailability.BENCHED else "确认伤缺"
                    player_changes.append(f"{side_label}核心 {p.player_name} 从{old_lbl}变为{tag}")
                elif old_avail in (PlayerAvailability.DOUBTFUL, PlayerAvailability.OUT):
                    player_changes.append(f"{side_label}核心 {p.player_name} 确认进入首发/复出")

    prev_dims = {d.dimension: d for d in prev_report.five_dimension_breakdown}
    curr_dims = {d.dimension: d for d in curr_report.five_dimension_breakdown}

    for dim_code, curr_d in curr_dims.items():
        prev_d = prev_dims.get(dim_code)
        if not prev_d:
            continue
        diff_h = curr_d.delta_log_lambda_home - prev_d.delta_log_lambda_home
        diff_a = curr_d.delta_log_lambda_away - prev_d.delta_log_lambda_away
        mag = max(abs(diff_h), abs(diff_a))

        if dim_code == "D2_KEY_PLAYERS" and (player_changes or mag >= 0.01):
            detail = "；".join(player_changes[:4]) if player_changes else "核心球员出勤与首发名单更新"
            drivers.append(
                ChangeDriver(
                    dimension="D2_KEY_PLAYERS",
                    summary=f"阵容与伤停出现变动：{detail}。",
                    magnitude=round(max(mag, 0.05 if player_changes else 0.0), 4),
                )
            )
        elif dim_code == "D5_NEWS_AND_CATALYST":
            prev_keys = {e.event_key for e in prev_d.cited_events}
            new_events = [e for e in curr_d.cited_events if e.event_key not in prev_keys]
            if new_events or mag >= 0.01 or abs(curr_d.volatility_boost - prev_d.volatility_boost) >= 5:
                ev_txt = "；".join(e.summary for e in new_events[:2]) if new_events else "赛前新闻与更衣室动态更新"
                drivers.append(
                    ChangeDriver(
                        dimension="D5_NEWS_AND_CATALYST",
                        summary=f"赛前热点动态更新：{ev_txt}。",
                        magnitude=round(max(mag, abs(curr_d.volatility_boost - prev_d.volatility_boost) / 100.0), 4),
                    )
                )
        elif mag >= 0.01:
            drivers.append(
                ChangeDriver(
                    dimension=dim_code,
                    summary=f"{curr_d.label}评估较早盘出现明显变化。",
                    magnitude=round(mag, 4),
                )
            )

    if not drivers:
        drivers.append(
            ChangeDriver(
                dimension="NO_MATERIAL_CHANGE",
                summary="与上次查看相比，球队首发、伤停与赔率基本没有明显变化，胜率判断保持稳定。",
                magnitude=0.0,
            )
        )

    drivers.sort(key=lambda d: d.magnitude, reverse=True)

    return SnapshotDiffReport(
        match_uid=curr_report.match_uid,
        from_snapshot=SnapshotRef(
            snapshot_id=prev_report.snapshot_id,
            stage=prev_report.stage,
            at_utc=prev_report.created_at_utc,
        ),
        to_snapshot=SnapshotRef(
            snapshot_id=curr_report.snapshot_id,
            stage=curr_report.stage,
            at_utc=curr_report.created_at_utc,
        ),
        probability_shift=prob_shift,
        uvi_shift=uvi_shift,
        top_change_drivers=drivers[:6],
    )
