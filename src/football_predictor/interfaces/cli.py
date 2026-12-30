"""Local CLI entry point built with Typer + Rich (`football predict|demo|review|stats|tune|web`)."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from football_predictor.domain.config_loader import get_settings, load_model_params
from football_predictor.domain.schemas import (
    ManualOddsOverride,
    MatchQueryRequest,
    PredictionReport,
    PredictionStage,
    SnapshotDiffReport,
)
from football_predictor.interfaces.web.app import create_app
from football_predictor.pipeline.backtester import compute_metrics, load_historical_samples
from football_predictor.pipeline.demo_presets import (
    build_manutd_bus_protest_context,
    build_schalke_vs_dortmund_context,
)
from football_predictor.pipeline.orchestrator import MatchPredictionOrchestrator
from football_predictor.pipeline.reviewer import get_calibration_summary, review_match, tune_model_params
from football_predictor.storage.sqlite_repo import SQLiteRepository

app = typer.Typer(help="足球赛事预测系统 — 纯本机多维研判 CLI")
console = Console()


def _parse_csv_floats(raw: str | None, expected: int, label: str) -> list[float] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != expected:
        raise typer.BadParameter(f"{label} 需要 {expected} 个逗号分隔的数值，收到：{raw}")
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise typer.BadParameter(f"{label} 包含无效数字：{raw}") from exc
    if any(v <= 1.01 for v in vals):
        raise typer.BadParameter(f"{label} 赔率必须大于 1.01")
    return vals


def _render_report(report: PredictionReport, diff: SnapshotDiffReport | None = None) -> None:
    fm = report.probabilities_90m.final_model
    mkt = report.probabilities_90m.market_prior
    gs = report.goals_and_scorelines
    uvi = report.volatility_alert
    comp = report.data_completeness

    header = (
        f"[bold cyan]{report.home_team} vs {report.away_team}[/bold cyan]  "
        f"({report.competition_name} · {report.kickoff_date})\n"
        f"快照: {report.snapshot_id} | 阶段: {report.stage.value} | "
        f"锚点: {report.anchor_source.value} | 完备度: {comp.grade.value}({comp.score}分)\n"
        f"[bold yellow]UVI 波动预警: {uvi.uvi_score}/100 ({uvi.level.value})[/bold yellow] — {uvi.headline}"
    )
    console.print(Panel(header, title="90分钟预测诊断报告", border_style="cyan"))

    if diff:
        ps = diff.probability_shift
        lines = [
            f"阶段变更: {diff.from_snapshot.stage.value} → {diff.to_snapshot.stage.value}",
            f"概率变动: 主胜 {ps['home']*100:+.1f}% | 平局 {ps['draw']*100:+.1f}% | 客胜 {ps['away']*100:+.1f}% | UVI {diff.uvi_shift:+d}",
        ]
        for drv in diff.top_change_drivers:
            lines.append(f"• [{drv.dimension}] {drv.summary}")
        console.print(Panel("\n".join(lines), title="前后快照对比 (SnapshotDiff)", border_style="blue"))

    prob_tbl = Table(title="胜平负概率与预期进球", show_header=True)
    prob_tbl.add_column("项目")
    prob_tbl.add_column(f"{report.home_team} 胜", justify="right")
    prob_tbl.add_column("90分钟平局", justify="right")
    prob_tbl.add_column(f"{report.away_team} 胜", justify="right")
    if mkt:
        prob_tbl.add_row("去水市场先验", f"{mkt.home*100:.1f}%", f"{mkt.draw*100:.1f}%", f"{mkt.away*100:.1f}%")
    if report.model_comparison:
        mc = report.model_comparison
        prob_tbl.add_row(
            "Dixon-Coles 公式",
            f"{mc.formula_probs.home*100:.1f}%",
            f"{mc.formula_probs.draw*100:.1f}%",
            f"{mc.formula_probs.away*100:.1f}%",
        )
        prob_tbl.add_row(
            f"{mc.ml_model_name}",
            f"{mc.ml_probs.home*100:.1f}%",
            f"{mc.ml_probs.draw*100:.1f}%",
            f"{mc.ml_probs.away*100:.1f}%",
        )
    prob_tbl.add_row(
        "[bold]模型最终概率[/bold]",
        f"[bold cyan]{fm.home*100:.1f}%[/bold cyan]",
        f"[bold]{fm.draw*100:.1f}%[/bold]",
        f"[bold magenta]{fm.away*100:.1f}%[/bold magenta]",
    )
    console.print(prob_tbl)
    if report.model_comparison:
        console.print(f"[dim]公式 vs ML：{report.model_comparison.consensus_note}[/dim]")

    top_scores = ", ".join(f"{s.score} ({s.prob*100:.1f}%)" for s in gs.top_scorelines)
    console.print(
        f"期望进球: λ主={gs.lambda_home} (先验 {gs.lambda_home_prior}), λ客={gs.lambda_away} (先验 {gs.lambda_away_prior}), "
        f"ρ={gs.rho}, τ={gs.temperature_tau} | 大2.5: {gs.over_2_5_prob*100:.1f}% | BTTS: {gs.btts_prob*100:.1f}%"
    )
    console.print(f"Top 5 比分: [bold]{top_scores}[/bold]")

    dim_tbl = Table(title="五大维度残差归因", show_header=True)
    dim_tbl.add_column("维度", style="bold")
    dim_tbl.add_column("评分(主/客)", justify="center")
    dim_tbl.add_column("残差 Δlnλ(主/客)", justify="right")
    dim_tbl.add_column("波动+", justify="right")
    dim_tbl.add_column("研判说明")
    for d in report.five_dimension_breakdown:
        dim_tbl.add_row(
            d.label,
            f"{d.home_display_score:.1f} / {d.away_display_score:.1f}",
            f"{d.delta_log_lambda_home:+.3f} / {d.delta_log_lambda_away:+.3f}",
            f"+{d.volatility_boost:.1f}" if d.volatility_boost > 0 else "-",
            d.explanation,
        )
    console.print(dim_tbl)

    if comp.warnings:
        console.print("[yellow]数据完备度提示:[/yellow]")
        for w in comp.warnings:
            console.print(f"  - {w}")
    console.print(f"[dim]match_uid: {report.match_uid}[/dim]\n")


@app.command()
def predict(
    home_team: str = typer.Argument(..., help="主队名称（支持中文/英文/简称）"),
    away_team: str = typer.Argument(..., help="客队名称（支持中文/英文/简称）"),
    match_date: str | None = typer.Option(None, "--date", help="比赛日期 YYYY-MM-DD（默认今天）"),
    comp: str | None = typer.Option(None, "--comp", help="赛事名称，如 英超 / 德国杯 / 欧冠"),
    odds: str | None = typer.Option(None, "--odds", help="可选手工 1X2 赔率，格式 主,平,客 如 1.85,3.70,4.10"),
    ou: str | None = typer.Option(None, "--ou", help="可选大小球 2.5 赔率，格式 大,小 如 1.72,2.15"),
    neutral: bool = typer.Option(False, "--neutral", help="是否中立场"),
    refresh: bool = typer.Option(False, "--refresh", help="强制绕过缓存刷新临场数据"),
) -> None:
    """按需预测单场比赛（自动对比同场历史快照）。"""
    kd = date.fromisoformat(match_date) if match_date else date.today()
    odds_vals = _parse_csv_floats(odds, 3, "--odds")
    ou_vals = _parse_csv_floats(ou, 2, "--ou")
    manual = (
        ManualOddsOverride(
            home_win=odds_vals[0],
            draw=odds_vals[1],
            away_win=odds_vals[2],
            over_2_5=ou_vals[0] if ou_vals else None,
            under_2_5=ou_vals[1] if ou_vals else None,
        )
        if odds_vals
        else None
    )

    req = MatchQueryRequest(
        home_team=home_team,
        away_team=away_team,
        kickoff_date=kd,
        competition_hint=comp,
        neutral_venue=neutral,
        force_refresh=refresh,
        manual_odds_override=manual,
    )
    async def _run() -> tuple[PredictionReport, SnapshotDiffReport | None]:
        orch = MatchPredictionOrchestrator()
        try:
            rep, df, _ = await orch.predict_match(req)
            return rep, df
        finally:
            await orch.aclose()

    report, diff = asyncio.run(_run())
    _render_report(report, diff)


@app.command()
def demo() -> None:
    """离线运行内置标杆演示（沙尔克 vs 多特双阶段对比 + 曼联围堵大巴高压催化剂）。"""
    orch = MatchPredictionOrchestrator()

    console.rule("[bold green]标杆场景 1A：沙尔克04 vs 多特蒙德（早盘初评 · Tier 3 鲁尔德比）[/bold green]")
    r1, d1, _ = asyncio.run(
        orch.predict_from_context(build_schalke_vs_dortmund_context(PredictionStage.EARLY_PRE_MATCH), persist=True)
    )
    _render_report(r1, d1)

    console.rule("[bold green]标杆场景 1B：沙尔克04 vs 多特蒙德（赛前1h官宣首发轮休 · 自动 Diff）[/bold green]")
    r2, d2, _ = asyncio.run(
        orch.predict_from_context(build_schalke_vs_dortmund_context(PredictionStage.LINEUP_CONFIRMED), persist=True)
    )
    _render_report(r2, d2)

    console.rule("[bold green]标杆场景 2：曼联 vs 切尔西（连败+球迷围堵大巴 · 非线性高压催化剂）[/bold green]")
    r3, d3, _ = asyncio.run(orch.predict_from_context(build_manutd_bus_protest_context(), persist=True))
    _render_report(r3, d3)


@app.command()
def review(
    match_uid: str = typer.Option(..., "--match-uid", help="比赛唯一标识 match_uid"),
    score: str = typer.Option(..., "--score", help="90分钟常规比分，格式 主-客 如 0-0"),
    notes: str = typer.Option("", "--notes", help="可选复盘备注"),
) -> None:
    """录入 90 分钟最终比分并执行 Brier/Log-Loss/BSS 与五维留一法复盘归因。"""
    parts = score.split("-")
    if len(parts) != 2:
        raise typer.BadParameter("比分格式必须为 主-客，如 0-0 或 2-1")
    hg, ag = int(parts[0].strip()), int(parts[1].strip())

    settings = get_settings()
    repo = SQLiteRepository(settings.resolve_db_path())
    rec = review_match(repo, match_uid=match_uid, home_goals_90m=hg, away_goals_90m=ag, notes=notes)

    tbl = Table(title=f"赛后复盘归因 ({match_uid} · 90m {hg}-{ag})", show_header=True)
    tbl.add_column("指标 / 因子")
    tbl.add_column("数值", justify="right")
    tbl.add_row("Brier Score (越低越好)", f"{rec.brier_score:.4f}")
    tbl.add_row("Log-Loss (越低越好)", f"{rec.log_loss:.4f}")
    if rec.market_brier_score is not None:
        tbl.add_row("市场基准 Brier Score", f"{rec.market_brier_score:.4f}")
    if rec.brier_skill_score is not None:
        tbl.add_row("相对市场 BSS (>0 跑赢)", f"{rec.brier_skill_score*100:+.2f}%")
    for k, v in rec.factor_ablation.items():
        tag = "记功" if v > 0 else ("记过" if v < 0 else "中性")
        tbl.add_row(f"留一法贡献 · {k}", f"{v:+.5f} ({tag})")
    console.print(tbl)


@app.command(name="sync-results")
def sync_results() -> None:
    """自动联网拉取本地已预测且已踢完比赛的 90 分钟最终比分，入库并完成复盘。"""
    async def _run() -> dict:
        orch = MatchPredictionOrchestrator()
        try:
            return await orch.sync_finished_matches()
        finally:
            await orch.aclose()

    res = asyncio.run(_run())
    console.print(f"[cyan]共检查 {res['checked']} 场待完赛记录，自动同步并入库复盘 {res['synced']} 场。[/cyan]")
    for m in res["synced_matches"]:
        bss_str = f"{m['brier_skill_score']*100:+.2f}%" if m["brier_skill_score"] is not None else "-"
        console.print(
            f"  • {m['kickoff_date']} {m['home_team']} vs {m['away_team']} -> [bold green]{m['score']}[/bold green] "
            f"(Brier {m['brier_score']:.4f} / BSS {bss_str})"
        )


@app.command()
def stats(
    last: int = typer.Option(100, "--last", help="统计最近 N 场已复盘比赛"),
) -> None:
    """查看累计校准误差与五维因子功过排行。"""
    settings = get_settings()
    repo = SQLiteRepository(settings.resolve_db_path())
    summary = get_calibration_summary(repo, last_n=last)
    if summary["sample_count"] == 0:
        console.print("[yellow]暂无已复盘记录。请先运行 `football demo` 或 `football predict` 后使用 `football review` 录入比分。[/yellow]")
        return

    tbl = Table(title=f"历史校准统计（最近 {summary['sample_count']} 场）", show_header=True)
    tbl.add_column("指标")
    tbl.add_column("值", justify="right")
    tbl.add_row("平均 Brier Score", f"{summary['avg_brier_score']:.5f}")
    tbl.add_row("平均 Log-Loss", f"{summary['avg_log_loss']:.5f}")
    if summary["avg_brier_skill_score"] is not None:
        tbl.add_row("总体相对市场 BSS", f"{summary['avg_brier_skill_score']*100:+.2f}%")
    tbl.add_row("首选赛果命中率", f"{summary['top1_accuracy']*100:.1f}%")
    for k, v in summary["factor_scoreboard"].items():
        tbl.add_row(f"平均贡献 · {k}", f"{v:+.5f}")
    console.print(tbl)


@app.command()
def tune(
    min_samples: int = typer.Option(100, "--min-samples", help="最低复盘样本门槛"),
    output: str = typer.Option("config/model_params_candidate.yaml", "--output", help="候选参数导出路径"),
) -> None:
    """运行防未来泄漏时间序列切分 + L2 正则化离线权重校准。"""
    settings = get_settings()
    repo = SQLiteRepository(settings.resolve_db_path())
    res = tune_model_params(repo, base_params=load_model_params(), min_samples=min_samples, output_path=Path(output))
    console.print(
        Panel(
            f"样本数: {res['total_samples']} (训练 {res['train_samples']} / 留出验证 {res['holdout_samples']})\n"
            f"先验留出 Log-Loss: {res['prior_holdout_log_loss']:.5f}\n"
            f"调优留出 Log-Loss: {res['tuned_holdout_log_loss']:.5f} (是否提升: {res['improved']})\n"
            f"候选配置文件已导出至: {res['output_path']}",
            title="离线权重校准完成",
            border_style="green",
        )
    )


@app.command()
def backtest(
    season: str = typer.Option("2627", "--season", help="评估赛季（如 2627 或 2526）"),
    csv_dir: str = typer.Option("data/historical_csv", "--csv-dir", help="football-data.co.uk 历史 CSV 目录"),
) -> None:
    """基于本地历史 CSV 对当前 model_params.yaml 执行严格防穿越回测验证。"""
    from football_predictor.domain.schemas import MarketOdds
    from football_predictor.engine.pipeline import PredictionEngine

    params = load_model_params()
    samples = load_historical_samples(csv_dir=csv_dir, precompute_market_lambdas=False, params=params)
    target = [s for s in samples if s.season == season and s.market_probs is not None]
    if not target:
        console.print(f"[red]未在 {csv_dir} 找到赛季 {season} 的有效历史比赛样本。[/red]")
        raise typer.Exit(code=1)

    engine = PredictionEngine(params=params)
    mkt_probs, mod_mkt_probs, mod_elo_probs, outs = [], [], [], []
    for s in target:
        outs.append(s.outcome)
        mkt_probs.append((s.market_probs.home, s.market_probs.draw, s.market_probs.away))
        rep_m = engine.predict_sync(s.ctx)
        fm = rep_m.probabilities_90m.final_model
        mod_mkt_probs.append((fm.home, fm.draw, fm.away))
        ctx_no_odds = s.ctx.model_copy(update={"market_odds": MarketOdds(available=False)})
        rep_e = engine.predict_sync(ctx_no_odds)
        fe = rep_e.probabilities_90m.final_model
        mod_elo_probs.append((fe.home, fe.draw, fe.away))

    mm = compute_metrics(mkt_probs, outs)
    m_mkt = compute_metrics(mod_mkt_probs, outs)
    m_elo = compute_metrics(mod_elo_probs, outs)
    bss = (1.0 - m_mkt["brier"] / mm["brier"]) * 100

    tbl = Table(title=f"生产引擎历史回测验证 (赛季 {season} · {len(target)} 场 · 参数 v{params.get('version')})", show_header=True)
    tbl.add_column("模式")
    tbl.add_column("Brier Score", justify="right")
    tbl.add_column("Log-Loss", justify="right")
    tbl.add_column("首选命中率", justify="right")
    tbl.add_column("ECE 校准误差", justify="right")
    tbl.add_row("原始市场去水基准", f"{mm['brier']:.5f}", f"{mm['log_loss']:.5f}", f"{mm['accuracy']*100:.2f}%", f"{mm['ece']*100:.2f}%")
    tbl.add_row(f"本模型 (赔率先验, BSS {bss:+.3f}%)", f"{m_mkt['brier']:.5f}", f"{m_mkt['log_loss']:.5f}", f"{m_mkt['accuracy']*100:.2f}%", f"{m_mkt['ece']*100:.2f}%")
    tbl.add_row("本模型 (纯基本面无赔率降级)", f"{m_elo['brier']:.5f}", f"{m_elo['log_loss']:.5f}", f"{m_elo['accuracy']*100:.2f}%", f"{m_elo['ece']*100:.2f}%")
    console.print(tbl)


@app.command(name="download-data")
def download_data(
    csv_dir: str = typer.Option("data/historical_csv", "--csv-dir", help="本地保存历史 CSV 目录（默认项目 data/historical_csv）"),
) -> None:
    """下载 10 个赛季 × 13 个欧洲联赛免费历史赛程与收盘赔率至项目本地目录。"""
    from football_predictor.pipeline.backtester import download_historical_csvs

    res = asyncio.run(download_historical_csvs(csv_dir=csv_dir))
    console.print(
        Panel(
            f"保存目录: {res['dir']}\n"
            f"新下载: {res['downloaded']} 份 | 已存在跳过: {res['skipped']} 份 | 失败: {len(res['failed'])} 份\n"
            f"本地累计 CSV: {res['total_csv']} 份",
            title="10 赛季历史数据下载完成",
            border_style="green",
        )
    )


@app.command(name="train-ml")
def train_ml(
    csv_dir: str = typer.Option("data/historical_csv", "--csv-dir", help="历史 CSV 目录"),
    output: str = typer.Option("data/models/ml_bundle.joblib", "--output", help="训练产物落盘路径"),
) -> None:
    """执行 10 赛季 × 13 联赛严格时间切分训练与公式 vs ML 盲测对比，并保存模型包。"""
    from football_predictor.engine.ml_predictor import get_default_ml_predictor
    from football_predictor.pipeline.ml_benchmark import run_formula_vs_ml_benchmark

    console.print("[cyan]正在运行严格时间切分训练（Train 18/19-23/24 / Val 24/25 / Test 25/26+26/27）...[/cyan]")
    res = run_formula_vs_ml_benchmark(csv_dir=csv_dir, save_model_path=output)
    get_default_ml_predictor().reload()

    ds = res["dataset"]
    tm = res["track_market"]["test_all_metrics"]
    tf = res["track_fundamental"]["test_all_metrics"]
    tbl = Table(title=f"公式 vs ML 锁死盲测成绩 ({ds['n_test_all']} 场 · 核心7联赛 {ds['n_test_core7']} 场)", show_header=True)
    tbl.add_column("赛道 / 模型")
    tbl.add_column("Log-Loss ↓", justify="right")
    tbl.add_column("Brier ↓", justify="right")
    tbl.add_column("命中率 ↑", justify="right")
    tbl.add_row("[含赔率] 去水市场基准", f"{tm['market_prior']['log_loss']:.5f}", f"{tm['market_prior']['brier']:.5f}", f"{tm['market_prior']['acc']*100:.2f}%")
    tbl.add_row("[含赔率] Dixon-Coles 公式", f"{tm['dixon_coles_formula']['log_loss']:.5f}", f"{tm['dixon_coles_formula']['brier']:.5f}", f"{tm['dixon_coles_formula']['acc']*100:.2f}%")
    tbl.add_row("[含赔率] ML 融合", f"{tm['formula_plus_ml_fusion']['log_loss']:.5f}", f"{tm['formula_plus_ml_fusion']['brier']:.5f}", f"{tm['formula_plus_ml_fusion']['acc']*100:.2f}%")
    tbl.add_row("[无赔率] Dixon-Coles 公式", f"{tf['dixon_coles_formula']['log_loss']:.5f}", f"{tf['dixon_coles_formula']['brier']:.5f}", f"{tf['dixon_coles_formula']['acc']*100:.2f}%")
    tbl.add_row("[无赔率] ML 融合升级", f"{tf['formula_plus_ml_fusion']['log_loss']:.5f}", f"{tf['formula_plus_ml_fusion']['brier']:.5f}", f"{tf['formula_plus_ml_fusion']['acc']*100:.2f}%")
    console.print(tbl)
    console.print(f"[green]模型包已保存至 {res['model_artifact_path']} ({res['artifact_size_kb']} KB)，总耗时 {res['timings_sec']['total']}s[/green]")


@app.command()
def evolve(
    csv_dir: str = typer.Option("data/historical_csv", "--csv-dir", help="本地历史 CSV 目录"),
    skip_download: bool = typer.Option(False, "--skip-download", help="跳过联网更新最新赛程，直接用本地数据滚动重训"),
    force: bool = typer.Option(False, "--force", help="跳过门禁限制，强制晋级候选模型"),
) -> None:
    """冬歇期/半赛季滚动进化：拉取最新完赛数据 → 时间衰减加权训练 → 盲测防退化门禁验收后安全升级。"""
    from football_predictor.pipeline.evolution import run_rolling_evolution

    console.print("[cyan]正在执行冬歇期/半赛季滚动进化（时间衰减加权训练 + 锁死盲测门禁）...[/cyan]")
    res = run_rolling_evolution(
        csv_dir=csv_dir,
        download_latest=not skip_download,
        force_promote=force,
    )
    cmp = res["gate_comparison"]
    cand = cmp["candidate"]
    inc = cmp.get("incumbent")

    tbl = Table(title="滚动进化防退化门禁验收（新旧版本盲测 Log-Loss 对比，越低越好）", show_header=True)
    tbl.add_column("评估维度")
    tbl.add_column("旧冠军版", justify="right")
    tbl.add_column("新候选版", justify="right")
    tbl.add_column("变化 ΔLL", justify="right")
    for label, key in (
        ("含赔率 · 全13联赛", "market_all_ll"),
        ("含赔率 · 核心7联赛", "market_core7_ll"),
        ("无赔率 · 全13联赛", "fund_all_ll"),
        ("无赔率 · 核心7联赛", "fund_core7_ll"),
    ):
        old_v = f"{inc[key]:.5f}" if inc else "-"
        new_v = f"{cand[key]:.5f}"
        dlt = f"{(cand[key] - inc[key]):+.5f}" if inc else "基线"
        tbl.add_row(label, old_v, new_v, dlt)
    console.print(tbl)

    style = "green" if res["promoted"] else "yellow"
    status_txt = "已晋级生效 ✓" if res["promoted"] else "已拦截并保留原冠军版"
    console.print(Panel(f"{status_txt}\n{res['gate_reason']}\n演化审计日志: {res['history_path']}", title="滚动进化结论", border_style=style))


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", "--host", help="绑定主机地址（默认仅本机访问）"),
    port: int = typer.Option(8000, "--port", help="监听端口"),
) -> None:
    """启动纯本机 FastAPI 可视化预测看板（零服务器成本）。"""
    console.print(f"[bold green]本机看板已启动：[/bold green]http://{host}:{port}")
    uvicorn.run(create_app(), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
