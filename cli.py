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
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from agent.airtable_client import push_ideas_to_airtable
from agent.config import get_settings
from agent.db import count_trends, get_conn, recent_trends, upsert_trends
from agent.ideation import generate_ideas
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


if __name__ == "__main__":
    try:
        app()
    except KeyboardInterrupt:
        console.print("\n[yellow]interrupted[/yellow]")
        sys.exit(130)
