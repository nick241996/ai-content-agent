"""
CLI entry point.

Phase 1 commands:
  research   — poll every enabled source, dedup by natural key, persist to SQLite,
               print a ranked summary.

Later phases will add:
  ideate, plan, report, run-daily, log-post, benchmark, mine
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from agent.airtable_client import (
    AirtableConfigError,
    AirtableNotFound,
    get_airtable_row,
    list_approved_rows,
    push_ideas_to_airtable,
)
from agent.community import mine_community_ideas
from agent.config import get_settings
from agent.db import count_trends, get_conn, recent_trends, upsert_trends
from agent.ideation import generate_ideas
from agent.planner import plan_week
from agent.psychographics import check_niche_drift, classify_post_audience
from agent.report import write_daily_report
from agent.scoring import score_trends
from agent.sources import all_sources
from agent.tracker import log_post as tracker_log_post

app = typer.Typer(
    add_completion=False,
    help="Autonomous content-intelligence agent for an AI-focused Instagram page.",
)
console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silence noisy libraries on non-verbose runs.
    if not verbose:
        for lib in ("httpx", "httpcore", "urllib3", "prawcore"):
            logging.getLogger(lib).setLevel(logging.WARNING)


@app.callback()
def _root(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    _setup_logging(verbose)


@app.command()
def research(
    show: int = typer.Option(
        15, "--show", "-n", help="How many top signals to print."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Fetch + print, but do NOT persist to SQLite."
    ),
) -> None:
    """
    Poll every enabled trend source, persist new signals, and print the top N
    by velocity. Missing credentials skip an adapter — one dead source never
    kills the run.
    """
    try:
        settings = get_settings()
    except (RuntimeError, FileNotFoundError) as e:
        console.print(f"[bold red]config error:[/bold red] {e}")
        raise typer.Exit(1)

    sources = all_sources(settings)
    all_signals = []
    per_source: dict[str, int] = {}

    for src in sources:
        signals = src.safe_fetch()
        per_source[src.name] = len(signals)
        all_signals.extend(signals)

    if not any(per_source.values()):
        console.print(
            "[yellow]No signals fetched. Check .env credentials + "
            "your internet connection.[/yellow]"
        )
        _print_source_status(sources, per_source)
        raise typer.Exit(1)

    # Persist (idempotent — natural_key dedup)
    inserted = ignored = 0
    if not dry_run:
        with get_conn(settings.db_path) as conn:
            inserted, ignored = upsert_trends(conn, all_signals)
            total_in_db = count_trends(conn)
    else:
        total_in_db = None

    _print_source_status(sources, per_source)
    console.print()
    if not dry_run:
        console.print(
            f"[green]persisted:[/green] +{inserted} new  "
            f"({ignored} already seen)  |  total in DB: {total_in_db}"
        )
    else:
        console.print("[dim](dry run — nothing written)[/dim]")

    _print_top_signals(all_signals, limit=show)


@app.command()
def score(
    hours: int = typer.Option(24, "--hours", "-h", help="Lookback window in hours."),
    show: int = typer.Option(10, "--show", "-n", help="Rows to display."),
) -> None:
    """Score recent trends via LLM cascade and print a ranked table + cost summary."""
    settings = get_settings()
    script_start = datetime.now(timezone.utc).isoformat()

    results = score_trends(settings, since_hours=hours)

    if not results:
        console.print("[yellow]No scored trends produced.[/yellow]")
    else:
        table = Table(
            show_header=True,
            header_style="bold cyan",
            title=f"top {min(show, len(results))} scored trends",
        )
        table.add_column("#", width=3, justify="right")
        table.add_column("src", width=10)
        table.add_column("score", justify="right", width=6)
        table.add_column("top sub-scores", width=32)
        table.add_column("title", overflow="fold")
        table.add_column("rationale", overflow="fold")

        for rank, st in enumerate(results[:show], start=1):
            top3 = sorted(st.sub_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
            top3_str = "  ".join(f"{k[:4]}={v:.2f}" for k, v in top3)
            rationale = (st.rationale or "").strip()
            if len(rationale) > 120:
                rationale = rationale[:117] + "..."
            table.add_row(
                str(rank),
                st.signal.source,
                f"{st.reel_score:.3f}",
                top3_str,
                st.signal.title,
                rationale,
            )
        console.print(table)

    # Cost summary — llm_calls made during this run.
    with get_conn(settings.db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(input_tokens), 0) AS tin,
                   COALESCE(SUM(output_tokens), 0) AS tout,
                   COALESCE(SUM(est_cost_usd), 0.0) AS cost
            FROM llm_calls
            WHERE called_at >= ?
            """,
            (script_start,),
        ).fetchone()

    console.print()
    console.print(
        f"[bold]LLM usage this run:[/bold] {row['n']} calls  |  "
        f"tokens in={row['tin']:,}  out={row['tout']:,}  |  "
        f"est cost = [green]${row['cost']:.4f}[/green]"
    )


@app.command()
def ideate(
    top_n_trends: int = typer.Option(5, "--trends", "-t"),
    target_ideas: int = typer.Option(6, "--ideas", "-i"),
    output_json: Path | None = typer.Option(
        None, "--json", "-o", help="Write ideas as JSON to this path."
    ),
) -> None:
    """Generate Reel ideas from the top scored trends."""
    settings = get_settings()
    script_start = datetime.now(timezone.utc).isoformat()

    ideas = generate_ideas(
        settings, top_n_trends=top_n_trends, target_ideas=target_ideas
    )

    if not ideas:
        console.print("[yellow]No ideas generated.[/yellow]")
    else:
        table = Table(
            show_header=True,
            header_style="bold cyan",
            title=f"{len(ideas)} Reel ideas",
        )
        table.add_column("#", width=3, justify="right")
        table.add_column("format", width=16)
        table.add_column("score", justify="right", width=6)
        table.add_column("safety", width=18)
        table.add_column("winning hook", overflow="fold")
        table.add_column("caption L1", overflow="fold")

        for rank, idea in enumerate(ideas, start=1):
            winner_label = (idea.predicted_winner or "").strip()[:1].upper()
            winner_hook = next(
                (h.text for h in idea.hook_variants if h.label == winner_label),
                idea.hook_variants[0].text if idea.hook_variants else "",
            )
            winner_hook_short = (winner_hook or "")[:100]
            caption_first = (idea.caption or "").splitlines()[0][:100] if idea.caption else ""
            safety = idea.brand_safety or ""
            safety_short = safety[:18]
            table.add_row(
                str(rank),
                idea.format,
                f"{idea.reel_score:.3f}",
                safety_short,
                winner_hook_short,
                caption_first,
            )
        console.print(table)

        # A/B/C hook variants breakdown
        console.print()
        console.print("[bold cyan]Hook variants per idea:[/bold cyan]")
        for rank, idea in enumerate(ideas, start=1):
            console.print(
                f"\n[bold]#{rank}[/bold] [dim]({idea.format}, score {idea.reel_score:.3f})[/dim] "
                f"[italic]{idea.trend_source[:120]}[/italic]"
            )
            for hv in idea.hook_variants:
                marker = "[green]*[/green]" if (idea.predicted_winner or "").strip().startswith(hv.label) else " "
                console.print(f"  {marker} [bold]{hv.label}[/bold]: {hv.text}")
            console.print(f"    [dim]winner:[/dim] {idea.predicted_winner}")
            console.print(f"    [dim]safety:[/dim] {idea.brand_safety}")

    # JSON output
    json_written = False
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as f:
            json.dump(
                [idea.model_dump() for idea in ideas], f, indent=2, ensure_ascii=False
            )
        json_written = True
        console.print(f"\n[green]wrote:[/green] {output_json} ({len(ideas)} ideas)")

    # LLM cost summary — same pattern as `score`.
    with get_conn(settings.db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(input_tokens), 0) AS tin,
                   COALESCE(SUM(output_tokens), 0) AS tout,
                   COALESCE(SUM(est_cost_usd), 0.0) AS cost
            FROM llm_calls
            WHERE called_at >= ?
            """,
            (script_start,),
        ).fetchone()

    console.print()
    console.print(
        f"[bold]LLM usage this run:[/bold] {row['n']} calls  |  "
        f"tokens in={row['tin']:,}  out={row['tout']:,}  |  "
        f"est cost = [green]${row['cost']:.4f}[/green]"
    )
    if json_written:
        console.print(f"[dim]json output: {output_json}[/dim]")


@app.command("db-stats")
def db_stats() -> None:
    """Print SQLite counts + the most-recent capture per source."""
    settings = get_settings()
    with get_conn(settings.db_path) as conn:
        total = count_trends(conn)
        rows = conn.execute(
            """
            SELECT source, COUNT(*) AS n, MAX(captured_at) AS most_recent
            FROM trends GROUP BY source ORDER BY n DESC
            """
        ).fetchall()

    console.print(f"[bold]total trends captured:[/bold] {total}")
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("source")
    table.add_column("captured", justify="right")
    table.add_column("most recent")
    for r in rows:
        table.add_row(r["source"], str(r["n"]), r["most_recent"] or "-")
    console.print(table)


@app.command("recent")
def recent(
    hours: int = typer.Option(24, "--hours", "-h"),
    limit: int = typer.Option(20, "--limit", "-n"),
) -> None:
    """Show trends captured in the last N hours."""
    settings = get_settings()
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    with get_conn(settings.db_path) as conn:
        rows = recent_trends(conn, since_iso=since, limit=limit)

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("source", width=12)
    table.add_column("vel", justify="right", width=6)
    table.add_column("age", justify="right", width=5)
    table.add_column("title", overflow="fold")
    for r in rows:
        table.add_row(
            r["source"],
            f"{r['velocity']:.1f}",
            f"{r['age_hours']:.0f}h",
            r["title"],
        )
    console.print(table)


def _print_source_status(sources, per_source: dict[str, int]) -> None:
    """One-line status per adapter — helps diagnose 'no signals' fast."""
    table = Table(show_header=True, header_style="bold cyan", title="source status")
    table.add_column("source")
    table.add_column("configured")
    table.add_column("signals", justify="right")
    for src in sources:
        table.add_row(
            src.name,
            "[green]yes[/green]" if src.available() else "[red]no[/red]",
            str(per_source.get(src.name, 0)),
        )
    console.print(table)


def _print_top_signals(signals, limit: int) -> None:
    signals = sorted(signals, key=lambda s: s.velocity, reverse=True)[:limit]
    if not signals:
        return
    table = Table(
        show_header=True,
        header_style="bold cyan",
        title=f"top {len(signals)} signals by velocity",
    )
    table.add_column("src", width=10)
    table.add_column("vel", justify="right", width=6)
    table.add_column("score", justify="right", width=6)
    table.add_column("age", justify="right", width=5)
    table.add_column("title", overflow="fold")
    for s in signals:
        table.add_row(
            s.source,
            f"{s.velocity:.1f}",
            f"{s.raw_score:.0f}",
            f"{s.age_hours:.0f}h",
            s.title,
        )
    console.print(table)


@app.command("run-daily")
def run_daily(
    hours: int = typer.Option(24, "--hours", "-h"),
    top_n_trends: int = typer.Option(5, "--trends", "-t"),
    target_ideas: int = typer.Option(6, "--ideas", "-i"),
    skip_airtable: bool = typer.Option(False, "--skip-airtable"),
) -> None:
    """End-to-end daily pipeline: research -> score -> ideate -> report -> airtable."""
    settings = get_settings()
    run_started_at = datetime.now(timezone.utc)
    script_start_iso = run_started_at.isoformat()

    # 1. Research
    sources = all_sources(settings)
    all_signals = []
    sources_hit = 0
    for src in sources:
        signals = src.safe_fetch()
        if signals:
            sources_hit += 1
        all_signals.extend(signals)
    inserted = 0
    if all_signals:
        with get_conn(settings.db_path) as conn:
            inserted, _ignored = upsert_trends(conn, all_signals)
    console.print(
        f"research: {inserted} new signals from {sources_hit} sources"
    )

    # 2. Score
    scored = score_trends(settings, since_hours=hours)
    console.print(f"scoring: {len(scored)} trends scored")

    # 3. Ideate
    ideas = generate_ideas(
        settings, top_n_trends=top_n_trends, target_ideas=target_ideas
    )
    pass_ideas = [
        i for i in ideas if (i.brand_safety or "").strip().lower().startswith("pass")
    ]
    flagged_ideas = [i for i in ideas if i not in pass_ideas]
    console.print(
        f"ideation: {len(ideas)} ideas ({len(pass_ideas)} pass, {len(flagged_ideas)} flagged)"
    )

    # 4. Report
    report_path = write_daily_report(
        settings, scored=scored, ideas=ideas, run_started_at=run_started_at
    )
    console.print(f"report: {report_path}")

    # 5. Airtable
    if not skip_airtable:
        today_iso = run_started_at.strftime("%Y-%m-%d")
        at_result = push_ideas_to_airtable(settings, pass_ideas, date_iso=today_iso)
        console.print(
            f"airtable: enabled={at_result.enabled} attempted={at_result.attempted} "
            f"succeeded={at_result.succeeded} failed={at_result.failed}"
        )
    else:
        console.print("airtable: skipped")

    # 6. Cost summary
    with get_conn(settings.db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(input_tokens), 0) AS tin,
                   COALESCE(SUM(output_tokens), 0) AS tout,
                   COALESCE(SUM(est_cost_usd), 0.0) AS cost
            FROM llm_calls
            WHERE called_at >= ?
            """,
            (script_start_iso,),
        ).fetchone()
    console.print(
        f"cost: {row['n']} llm calls | tokens in={row['tin']:,} out={row['tout']:,} "
        f"| est=${row['cost']:.4f}"
    )


@app.command("benchmark")
def benchmark(
    refresh: bool = typer.Option(False, "--refresh", help="Force cache bypass"),
) -> None:
    """Phase 5 sanity check: run the four new sources and show what they return."""
    settings = get_settings()
    script_start = datetime.now(timezone.utc).isoformat()

    from agent.sources.algorithm_pulse import AlgorithmPulseSource
    from agent.sources.audio_trends import AudioTrendsSource
    from agent.sources.competitors import CompetitorSource

    sources = [
        AlgorithmPulseSource(settings),
        CompetitorSource(settings),
        AudioTrendsSource(settings),
    ]

    # 1. Availability table
    avail = Table(show_header=True, header_style="bold cyan", title="phase-5 sources")
    avail.add_column("source")
    avail.add_column("available")
    for s in sources:
        avail.add_row(
            s.name,
            "[green]yes[/green]" if s.available() else "[red]no[/red]",
        )
    console.print(avail)

    # 2. Optional cache bust
    if refresh:
        for name in ("algorithm_pulse.json", "competitors.json", "saturation.json"):
            p = settings.data_dir / "cache" / name
            if p.exists():
                try:
                    p.unlink()
                    console.print(f"[dim]removed cache: {p}[/dim]")
                except OSError as e:
                    console.print(f"[yellow]could not remove {p}: {e}[/yellow]")

    # 3. Fetch and upsert
    summary_rows: list[tuple[str, int, str]] = []
    all_signals = []
    for src in sources:
        signals = src.safe_fetch()
        all_signals.extend(signals)
        mode = "n/a"
        if signals:
            meta0 = signals[0].meta or {}
            if src.name == "algorithm_pulse":
                mode = "RSS+LLM"
            elif src.name == "competitors":
                mode = "Apify" if meta0.get("origin") != "manual" else "manual"
                if settings.apify_token and meta0.get("origin") != "manual":
                    mode = "Apify"
            elif src.name == "audio_trends":
                mode = meta0.get("lane", "manual")
        else:
            if src.name == "competitors":
                mode = "Apify" if settings.apify_token else "manual"
            elif src.name == "audio_trends":
                mode = "manual"
            elif src.name == "algorithm_pulse":
                mode = "RSS+LLM"
        summary_rows.append((src.name, len(signals), mode))

    if all_signals:
        with get_conn(settings.db_path) as conn:
            inserted, ignored = upsert_trends(conn, all_signals)
        console.print(
            f"[green]persisted:[/green] +{inserted} new  ({ignored} already seen)"
        )
    else:
        console.print("[yellow]no signals fetched[/yellow]")

    # 4. Summary table
    tbl = Table(show_header=True, header_style="bold cyan", title="fetch summary")
    tbl.add_column("source")
    tbl.add_column("signals", justify="right")
    tbl.add_column("mode")
    for name, n, mode in summary_rows:
        tbl.add_row(name, str(n), mode)
    console.print(tbl)

    # 5. LLM cost summary
    with get_conn(settings.db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(input_tokens), 0) AS tin,
                   COALESCE(SUM(output_tokens), 0) AS tout,
                   COALESCE(SUM(est_cost_usd), 0.0) AS cost
            FROM llm_calls
            WHERE called_at >= ?
            """,
            (script_start,),
        ).fetchone()
    console.print(
        f"[bold]LLM usage this run:[/bold] {row['n']} calls  |  "
        f"tokens in={row['tin']:,}  out={row['tout']:,}  |  "
        f"est cost = [green]${row['cost']:.4f}[/green]"
    )


@app.command("log-post")
def log_post_cmd(
    title: str = typer.Option(..., "--title"),
    caption: str = typer.Option("", "--caption"),
    hashtags: str = typer.Option("", "--hashtags", help="space-separated"),
    format: str = typer.Option("", "--format"),
    ig_url: str = typer.Option("", "--url"),
    views: int | None = typer.Option(None, "--views"),
    likes: int | None = typer.Option(None, "--likes"),
    comments: int | None = typer.Option(None, "--comments"),
    saves: int | None = typer.Option(None, "--saves"),
    shares: int | None = typer.Option(None, "--shares"),
    comments_text: str = typer.Option(
        "", "--comments-text", help="Raw dump of top comments; triggers audience classification."
    ),
) -> None:
    """Log a shipped post to the posts table + semantic memory."""
    settings = get_settings()
    tags = [t for t in hashtags.split() if t.strip()] if hashtags else None
    row_id = tracker_log_post(
        settings,
        title=title,
        caption=caption,
        hashtags=tags,
        format=format or None,
        ig_url=ig_url or None,
        views=views,
        likes=likes,
        comments=comments,
        saves=saves,
        shares=shares,
    )
    console.print(f"logged as post id {row_id}")

    if comments_text and comments_text.strip():
        result = classify_post_audience(
            settings, post_id=row_id, comments_text=comments_text
        )
        console.print()
        console.print("[bold cyan]Audience classification:[/bold cyan]")
        console.print(f"  sentiment: [bold]{result.sentiment}[/bold]")
        console.print(f"  drift_score: {result.drift_score:.3f}")
        vd = result.viewer_distribution
        vd_str = "  ".join(f"{k}={vd.get(k, 0.0):.0f}%" for k in ("tech-savvy", "beginner", "skeptic", "buyer"))
        console.print(f"  viewer_distribution: {vd_str}")
        if result.alert:
            console.print(f"  [yellow]alert:[/yellow] {result.alert}")


@app.command("plan")
def plan_cmd(
    days: int = typer.Option(7, "--days", "-d"),
    output_json: Path | None = typer.Option(None, "--json", "-o"),
) -> None:
    """Build the rolling 7-day content calendar and print it as a table."""
    settings = get_settings()
    script_start = datetime.now(timezone.utc).isoformat()

    slots = plan_week(settings)

    if not slots:
        console.print("[yellow]No planned slots produced (no scored trends / ideas yet?).[/yellow]")
    else:
        table = Table(
            show_header=True,
            header_style="bold cyan",
            title=f"{len(slots)} planned slots",
        )
        table.add_column("date", width=10)
        table.add_column("slot", justify="right", width=4)
        table.add_column("kind", width=10)
        table.add_column("format", width=16)
        table.add_column("score", justify="right", width=6)
        table.add_column("winning hook", overflow="fold")

        for s in slots:
            idea = s.idea
            winner_label = (idea.predicted_winner or "").strip()[:1].upper()
            winner_hook = next(
                (h.text for h in idea.hook_variants if h.label == winner_label),
                idea.hook_variants[0].text if idea.hook_variants else "",
            )
            table.add_row(
                s.date,
                str(s.slot_index),
                s.kind,
                idea.format,
                f"{idea.reel_score:.3f}",
                (winner_hook or "")[:80],
            )
        console.print(table)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as f:
            json.dump([s.model_dump() for s in slots], f, indent=2, ensure_ascii=False, default=str)
        console.print(f"[green]wrote:[/green] {output_json}")

    with get_conn(settings.db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(input_tokens), 0) AS tin,
                   COALESCE(SUM(output_tokens), 0) AS tout,
                   COALESCE(SUM(est_cost_usd), 0.0) AS cost
            FROM llm_calls WHERE called_at >= ?
            """,
            (script_start,),
        ).fetchone()
    console.print()
    console.print(
        f"[bold]LLM usage this run:[/bold] {row['n']} calls  |  "
        f"tokens in={row['tin']:,}  out={row['tout']:,}  |  "
        f"est cost = [green]${row['cost']:.4f}[/green]"
    )


@app.command("mine")
def mine_cmd(
    target_ideas: int = typer.Option(5, "--ideas", "-i"),
) -> None:
    """Mine community_input.md for audience-driven Reel ideas."""
    settings = get_settings()
    script_start = datetime.now(timezone.utc).isoformat()

    input_path = Path(settings.data_dir) / "community_input.md"
    has_content = False
    if input_path.exists():
        try:
            text = input_path.read_text(encoding="utf-8")
            # Check for at least one non-placeholder bullet
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith(("-", "*")):
                    bullet = stripped.lstrip("-* ").strip()
                    if bullet and not (bullet.startswith("[") and bullet.endswith("]")):
                        has_content = True
                        break
        except OSError:
            pass

    if not has_content:
        console.print(
            f"[yellow]Paste this week's top comments/DMs/themes into "
            f"{input_path} and re-run.[/yellow]"
        )
        return

    ideas = mine_community_ideas(settings, target_ideas=target_ideas)

    if not ideas:
        console.print("[yellow]No community ideas produced.[/yellow]")
    else:
        table = Table(
            show_header=True,
            header_style="bold cyan",
            title=f"{len(ideas)} community-mined ideas",
        )
        table.add_column("#", width=3, justify="right")
        table.add_column("format", width=16)
        table.add_column("score", justify="right", width=6)
        table.add_column("safety", width=12)
        table.add_column("winning hook", overflow="fold")
        table.add_column("answers", overflow="fold")

        for rank, idea in enumerate(ideas, start=1):
            winner_label = (idea.predicted_winner or "").strip()[:1].upper()
            winner_hook = next(
                (h.text for h in idea.hook_variants if h.label == winner_label),
                idea.hook_variants[0].text if idea.hook_variants else "",
            )
            table.add_row(
                str(rank),
                idea.format,
                f"{idea.reel_score:.3f}",
                (idea.brand_safety or "")[:12],
                (winner_hook or "")[:80],
                (idea.trend_source or "")[:80],
            )
        console.print(table)

    with get_conn(settings.db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(input_tokens), 0) AS tin,
                   COALESCE(SUM(output_tokens), 0) AS tout,
                   COALESCE(SUM(est_cost_usd), 0.0) AS cost
            FROM llm_calls WHERE called_at >= ?
            """,
            (script_start,),
        ).fetchone()
    console.print()
    console.print(
        f"[bold]LLM usage this run:[/bold] {row['n']} calls  |  "
        f"tokens in={row['tin']:,}  out={row['tout']:,}  |  "
        f"est cost = [green]${row['cost']:.4f}[/green]"
    )


@app.command("drift")
def drift_cmd() -> None:
    """Report on audience-goal drift across the last 10 classified posts."""
    settings = get_settings()

    # Check whether we have any classifications yet.
    with get_conn(settings.db_path) as conn:
        try:
            n_class = conn.execute(
                "SELECT COUNT(*) AS n FROM audience_classifications"
            ).fetchone()["n"]
        except Exception:
            n_class = 0

    if n_class == 0:
        console.print(
            "[yellow]No audience data yet — log posts with comments "
            "(--comments-text) first.[/yellow]"
        )
        return

    report = check_niche_drift(settings, window_posts=10)
    color = {"aligned": "green", "drifting": "yellow", "drifted": "red"}.get(report.trend, "white")
    console.print(
        f"[bold]niche drift:[/bold] [{color}]{report.trend}[/{color}]  "
        f"(avg drift {report.recent_drift_avg:.3f} over {n_class} post(s))"
    )
    if report.alerts:
        console.print("[bold]alerts:[/bold]")
        for a in report.alerts:
            console.print(f"  - {a}")
    else:
        console.print("[dim]no alerts.[/dim]")


@app.command("generate-reel")
def generate_reel(
    row: str = typer.Option(..., "--row", "-r", help="Airtable record id (rec...)"),
    total_sec: float = typer.Option(28.0, "--total", "-t"),
    out_dir: Path = typer.Option(None, "--out"),
    force: bool = typer.Option(
        False, "--force",
        help="Skip the confirmation prompt even if Status != Approved.",
    ),
    post: bool = typer.Option(
        False, "--post",
        help="After render, upload to storage + auto-post to Instagram. "
             "Requires STORAGE_* and IG_* creds in .env.",
    ),
) -> None:
    """Phase A+B: read an Approved Airtable row, split into scenes, TTS voiceover,
    fetch visuals, build captions, render MP4, and flip Airtable status.

    The heavy lifting lives in agent.video.pipeline.run_reel_pipeline — this
    command mirrors those stages so it can print the per-stage rich tables the
    user is used to, and both entry points share the same shape.
    """
    from agent.video.scene_split import split_into_scenes, SceneError
    from agent.video.tts import generate_voiceovers, TTSError
    from agent.video.visuals import fetch_visuals
    from agent.video.captions import build_captions, CaptionError
    from agent.video.render import render_reel, RenderError, select_bgm_track
    from agent.video.publish import publish_reel
    from agent.video.pipeline import _FFMPEG_FALLBACK

    settings = get_settings()
    script_start = datetime.now(timezone.utc).isoformat()

    try:
        at_row = get_airtable_row(settings, row)
    except AirtableConfigError as e:
        console.print(f"[bold red]config error:[/bold red] {e}")
        raise typer.Exit(1)
    except AirtableNotFound as e:
        console.print(f"[bold red]not found:[/bold red] {e}")
        raise typer.Exit(1)

    console.print(f"[bold cyan]Row:[/bold cyan] {at_row.record_id}")
    console.print(f"  Name:   {at_row.name}")
    console.print(f"  Status: {at_row.status}")
    console.print(f"  Format: {at_row.format}")
    console.print(f"  Hook:   {(at_row.winning_hook or '')[:100]}")

    status_lower = (at_row.status or "").strip().lower()
    if status_lower not in ("approved", "ready to review") and not force:
        if not typer.confirm(
            f"Row status is '{at_row.status}', not Approved - continue anyway?",
            default=False,
        ):
            console.print("[yellow]aborted[/yellow]")
            raise typer.Exit(1)

    if out_dir is None:
        out_dir = settings.project_root / "output" / at_row.record_id
    out_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[dim]out_dir:[/dim] {out_dir}")

    try:
        scenes = split_into_scenes(
            settings,
            winning_hook=at_row.winning_hook,
            caption=at_row.caption,
            format=at_row.format,
            total_target_sec=total_sec,
        )
    except SceneError as e:
        console.print(f"[bold red]scene split failed:[/bold red] {e}")
        raise typer.Exit(1)

    table = Table(
        show_header=True, header_style="bold cyan",
        title=f"{len(scenes)} scenes",
    )
    table.add_column("#", width=3, justify="right")
    table.add_column("dur", width=6, justify="right")
    table.add_column("narration", overflow="fold")
    table.add_column("visual_query", overflow="fold")
    table.add_column("on_screen_text", overflow="fold")
    for s in scenes:
        table.add_row(
            str(s.scene),
            f"{s.duration_sec:.1f}s",
            (s.narration or "")[:60],
            (s.visual_query or "")[:40],
            (s.on_screen_text or "")[:30],
        )
    console.print(table)

    try:
        clips = generate_voiceovers(scenes, out_dir)
    except TTSError as e:
        console.print(f"[bold red]TTS failed:[/bold red] {e}")
        raise typer.Exit(1)

    total_audio = sum(c.duration_sec for c in clips)
    console.print(
        f"\n[green]voiced:[/green] {len(clips)} mp3(s), "
        f"total audio {total_audio:.2f}s"
    )

    # ---- Phase B: visuals ----
    voice_durations = [c.duration_sec for c in clips]
    visuals = fetch_visuals(settings, scenes, at_row.record_id, voice_durations)

    vtable = Table(
        show_header=True, header_style="bold cyan",
        title=f"{len(visuals)} visual asset(s)",
    )
    vtable.add_column("scene", width=5, justify="right")
    vtable.add_column("kind", width=18)
    vtable.add_column("path", overflow="fold")
    for v in visuals:
        vtable.add_row(str(v.scene), v.kind, str(v.path))
    console.print(vtable)

    # ---- Phase B: ffmpeg resolution ----
    ffmpeg_path = shutil.which("ffmpeg") or _FFMPEG_FALLBACK
    console.print(f"[dim]ffmpeg:[/dim] {ffmpeg_path}")

    # ---- Phase B: captions ----
    try:
        ass_path = build_captions(clips, out_dir / "captions.ass", ffmpeg_path)
    except CaptionError as e:
        console.print(f"[bold red]caption build failed:[/bold red] {e}")
        raise typer.Exit(1)
    console.print(f"[green]captions:[/green] {ass_path}")

    # ---- BGM selection (music_mode=auto only) ----
    bgm_path = None
    if (settings.video.music_mode or "").strip().lower() == "auto":
        bgm_path = select_bgm_track(settings)
        if bgm_path is None:
            console.print(
                "[yellow]music_mode=auto but data/bgm/ is empty — "
                "rendering without BGM[/yellow]"
            )
        else:
            console.print(f"[dim]bgm:[/dim] {bgm_path}")

    # ---- Phase B: render ----
    mp4_path = out_dir / f"{at_row.record_id}.mp4"
    try:
        mp4_path = render_reel(
            scenes=scenes,
            voice_clips=clips,
            visuals=visuals,
            ass_captions=ass_path,
            output_path=mp4_path,
            ffmpeg_path=ffmpeg_path,
            resolution=settings.video.resolution,
            fps=settings.video.fps,
            bgm_path=bgm_path,
        )
    except RenderError as e:
        console.print(f"[bold red]render failed:[/bold red] {e}")
        raise typer.Exit(1)

    size_mb = mp4_path.stat().st_size / (1024 * 1024)
    console.print(f"[green]rendered:[/green] {mp4_path}  ({size_mb:.2f} MB)")

    # ---- Phase B: publish ----
    result = publish_reel(
        settings,
        record_id=at_row.record_id,
        mp4_path=mp4_path,
        music_mode=settings.video.music_mode,
        post_to_ig=post,
    )
    console.print(f"[bold cyan]publish:[/bold cyan] {result}")

    with get_conn(settings.db_path) as conn:
        cost_row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(input_tokens), 0) AS tin,
                   COALESCE(SUM(output_tokens), 0) AS tout,
                   COALESCE(SUM(est_cost_usd), 0.0) AS cost
            FROM llm_calls WHERE called_at >= ?
            """,
            (script_start,),
        ).fetchone()
    console.print(
        f"[bold]LLM usage this run:[/bold] {cost_row['n']} calls  |  "
        f"tokens in={cost_row['tin']:,}  out={cost_row['tout']:,}  |  "
        f"est cost = [green]${cost_row['cost']:.4f}[/green]"
    )


@app.command("render-approved")
def render_approved(
    max_rows: int = typer.Option(
        10, "--max", help="Cap on how many Approved rows to process."
    ),
    total_sec: float = typer.Option(28.0, "--total"),
    post: bool = typer.Option(
        False, "--post",
        help="After render, upload to storage + auto-post to Instagram. "
             "Requires STORAGE_* and IG_* creds in .env.",
    ),
) -> None:
    """Batch-render every Airtable row currently in Status=Approved.

    Uses agent.video.pipeline.run_reel_pipeline per row; a failure on one row
    never aborts the batch.
    """
    from agent.video.pipeline import run_reel_pipeline

    try:
        settings = get_settings()
    except (RuntimeError, FileNotFoundError) as e:
        console.print(f"[bold red]config error:[/bold red] {e}")
        raise typer.Exit(1)

    script_start = datetime.now(timezone.utc).isoformat()

    try:
        rows = list_approved_rows(settings)
    except AirtableConfigError as e:
        console.print(f"[bold red]config error:[/bold red] {e}")
        raise typer.Exit(1)

    if not rows:
        console.print(
            "[yellow]No rows with Status=Approved in Airtable. "
            "Approve some rows first.[/yellow]"
        )
        raise typer.Exit(0)

    rows = rows[:max_rows]
    console.print(
        f"[bold cyan]render-approved:[/bold cyan] processing {len(rows)} row(s) "
        f"(cap={max_rows}, total_sec={total_sec})"
    )

    results = []
    for i, row in enumerate(rows, start=1):
        console.print(
            f"\n[bold]--- {i}/{len(rows)} ---[/bold] {row.record_id}  "
            f"[dim]{row.name}[/dim]"
        )
        result = run_reel_pipeline(
            settings, record_id=row.record_id, total_sec=total_sec,
            post_to_ig=post,
        )
        results.append(result)
        if result.ok:
            console.print(
                f"  [green]ok[/green] -> {result.mp4_path} "
                f"({result.mp4_size_kb} KB)"
            )
        else:
            console.print(f"  [red]fail[/red]: {result.error}")

    # ---- Summary table ---------------------------------------------------
    table = Table(
        show_header=True, header_style="bold cyan",
        title=f"render-approved: {len(results)} row(s)",
    )
    table.add_column("record_id", width=20)
    table.add_column("name", overflow="fold")
    table.add_column("ok", width=4)
    table.add_column("size_kb", justify="right", width=8)
    table.add_column("error", overflow="fold")

    for r in results:
        table.add_row(
            r.record_id,
            (r.name or "")[:50],
            "[green]yes[/green]" if r.ok else "[red]no[/red]",
            str(r.mp4_size_kb),
            (r.error or "")[:80],
        )
    console.print()
    console.print(table)

    attempted = len(results)
    succeeded = sum(1 for r in results if r.ok)
    failed = attempted - succeeded
    total_mb = sum(r.mp4_size_kb for r in results) / 1024.0

    # LLM cost this run
    with get_conn(settings.db_path) as conn:
        cost_row = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(input_tokens), 0) AS tin,
                   COALESCE(SUM(output_tokens), 0) AS tout,
                   COALESCE(SUM(est_cost_usd), 0.0) AS cost
            FROM llm_calls WHERE called_at >= ?
            """,
            (script_start,),
        ).fetchone()

    console.print()
    console.print(
        f"[bold]totals:[/bold] {attempted} attempted, "
        f"[green]{succeeded} succeeded[/green], "
        f"[red]{failed} failed[/red]  |  "
        f"mp4 total = {total_mb:.2f} MB  |  "
        f"LLM cost = [green]${cost_row['cost']:.4f}[/green] "
        f"({cost_row['n']} calls)"
    )


if __name__ == "__main__":
    try:
        app()
    except KeyboardInterrupt:
        console.print("\n[yellow]interrupted[/yellow]")
        sys.exit(130)
