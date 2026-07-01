"""
Daily Markdown report writer.

Produces a single Markdown brief per day summarizing:
  - LLM cost/usage for the current run
  - Top scored trends
  - Ready-to-shoot ideas (brand-safety pass)
  - Ideas flagged by brand safety (do NOT ship as-is)

Idempotent: overwrites today's file if it already exists so re-running the
daily pipeline never leaves stale drafts around.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .db import get_conn
from .models import ReelIdea, ScoredTrend


def _escape_pipes(text: str) -> str:
    """Escape pipe chars so they don't break Markdown tables."""
    return text.replace("|", "\\|")


def _safe_inline(text: str) -> str:
    """Collapse newlines for values placed inside a single Markdown table cell."""
    return _escape_pipes(text.replace("\n", " ").strip())


def _fence_safe(text: str) -> str:
    """
    Wrap text destined for a fenced code block. If the text itself contains a
    triple backtick, we escape it by inserting a zero-width space so the outer
    fence isn't prematurely closed.
    """
    return text.replace("```", "``​`")


def _fmt_hook_variants(variants: list) -> str:
    lines = []
    for v in variants:
        label = getattr(v, "label", "?")
        text = getattr(v, "text", "")
        lines.append(f"- **{label}:** {text}")
    return "\n".join(lines) if lines else "- _(none)_"


def _winning_hook_text(idea: ReelIdea) -> str:
    """Extract the text of the predicted winner. Falls back to first variant."""
    if not idea.hook_variants:
        return ""
    predicted = (idea.predicted_winner or "").strip()
    # predicted_winner looks like "A — pattern-interrupt lands fastest" — grab the label.
    winner_label = predicted[:1].upper() if predicted else ""
    for v in idea.hook_variants:
        if v.label.upper() == winner_label:
            return v.text
    return idea.hook_variants[0].text


def _cost_summary(settings: Settings, run_started_at: datetime) -> dict:
    """Aggregate llm_calls rows since run_started_at."""
    since_iso = run_started_at.astimezone(timezone.utc).replace(tzinfo=None).isoformat()
    with get_conn(settings.db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*)              AS calls,
                   COALESCE(SUM(input_tokens), 0)  AS tok_in,
                   COALESCE(SUM(output_tokens), 0) AS tok_out,
                   COALESCE(SUM(est_cost_usd), 0)  AS cost
            FROM llm_calls
            WHERE called_at >= ?
            """,
            (since_iso,),
        ).fetchone()
    return {
        "calls": int(row["calls"] or 0),
        "tok_in": int(row["tok_in"] or 0),
        "tok_out": int(row["tok_out"] or 0),
        "cost": float(row["cost"] or 0.0),
    }


def _render_trends_table(scored: list[ScoredTrend]) -> str:
    top = sorted(scored, key=lambda s: s.reel_score, reverse=True)[:10]
    if not top:
        return "_No scored trends this run._\n"

    lines = [
        "| Rank | Score | Source | Title | Why it scored |",
        "|------|-------|--------|-------|---------------|",
    ]
    for i, st in enumerate(top, start=1):
        title = _safe_inline(st.signal.title)
        if st.signal.url:
            title = f"[{title}]({st.signal.url})"
        rationale = _safe_inline(st.rationale or "—")
        lines.append(
            f"| {i} | {st.reel_score:.2f} | {st.signal.source} | {title} | {rationale} |"
        )
    return "\n".join(lines) + "\n"


def _render_pass_idea(idx: int, idea: ReelIdea) -> str:
    trend_line = idea.trend_source
    # If trend_source already contains a URL-like token, leave it alone.

    winning = _winning_hook_text(idea)
    beats = "\n".join(f"{i + 1}. {b}" for i, b in enumerate(idea.script_beats)) or "1. _(none)_"
    overlays = "\n".join(f"- {o}" for o in idea.on_screen_text) or "- _(none)_"
    hashtags = " ".join(f"`{h}`" for h in idea.hashtags) or "_(none)_"

    return (
        f"### {idx}. [{idea.format}] — reel_score {idea.reel_score:.2f}\n\n"
        f"**Trend:** {trend_line}\n\n"
        f"**Winning hook:**\n> {winning}\n\n"
        f"**Hook variants:**\n{_fmt_hook_variants(idea.hook_variants)}\n\n"
        f"**Predicted winner:** {idea.predicted_winner}\n\n"
        f"**Script beats:**\n{beats}\n\n"
        f"**On-screen text:**\n{overlays}\n\n"
        f"**Caption:**\n```\n{_fence_safe(idea.caption)}\n```\n\n"
        f"**Hashtags:** {hashtags}\n\n"
        f"**Audio direction:** {idea.audio_direction}\n\n"
        f"**CTA:** {idea.cta}\n\n"
        f"**Why it performs:** {idea.why_it_performs}\n\n"
        f"---\n"
    )


def _fix_suggestion(flag_reason: str) -> str:
    """Cheap one-line suggestion extracted from the flag reason."""
    reason = flag_reason.strip()
    if reason.lower().startswith("flag:"):
        reason = reason[5:].strip()
    if not reason:
        return "Review the hook and caption for policy-safe rewording before shooting."
    # First sentence-ish chunk.
    for sep in [". ", "; ", " — ", " - "]:
        if sep in reason:
            reason = reason.split(sep, 1)[0]
            break
    return f"Rewrite to address: {reason}."


def _render_flagged_idea(idx: int, idea: ReelIdea) -> str:
    winning = _winning_hook_text(idea)
    return (
        f"### {idx}. [{idea.format}] — reel_score {idea.reel_score:.2f}\n\n"
        f"**Flag reason:** {idea.brand_safety}\n\n"
        f"**Winning hook (for reference):** {winning}\n\n"
        f"**How to fix:** {_fix_suggestion(idea.brand_safety)}\n\n"
        f"---\n"
    )


def write_daily_report(
    settings: Settings,
    *,
    scored: list[ScoredTrend],
    ideas: list[ReelIdea],
    run_started_at: datetime,
) -> Path:
    """Write today's Markdown brief. Overwrites if it already exists."""
    now_utc = datetime.now(timezone.utc)
    date_str = now_utc.strftime("%Y-%m-%d")
    time_str = run_started_at.astimezone(timezone.utc).strftime("%H:%M")

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.reports_dir / f"{date_str}.md"

    cost = _cost_summary(settings, run_started_at)

    pass_ideas: list[ReelIdea] = []
    flagged_ideas: list[ReelIdea] = []
    for idea in ideas:
        flag = (idea.brand_safety or "").strip().lower()
        if flag.startswith("pass"):
            pass_ideas.append(idea)
        elif flag.startswith("flag"):
            flagged_ideas.append(idea)
        else:
            # Unknown label — treat conservatively as flagged.
            flagged_ideas.append(idea)

    parts: list[str] = []
    parts.append(f"# Daily Content Brief — {date_str}\n")
    parts.append(f"*Generated by AI Content Agent · run started {time_str} UTC*\n")

    parts.append("## 📊 Cost & usage\n")
    parts.append(
        f"- LLM calls this run: **{cost['calls']}**\n"
        f"- Tokens: {cost['tok_in']} in / {cost['tok_out']} out "
        f"({cost['tok_in'] + cost['tok_out']} total)\n"
        f"- Estimated cost: **${cost['cost']:.4f}**\n"
    )

    parts.append("## 🔥 Top scored trends (top 10 by reel_score)\n")
    parts.append(_render_trends_table(scored))

    parts.append("## 🎬 Ready-to-shoot ideas (pass compliance)\n")
    if pass_ideas:
        for i, idea in enumerate(pass_ideas, start=1):
            parts.append(_render_pass_idea(i, idea))
    else:
        parts.append(
            "> ⚠️ No ideas passed brand safety this run. "
            "See the flagged section below and rework before shooting.\n"
        )

    if flagged_ideas:
        parts.append("## ⚠️ Ideas flagged by brand safety (do NOT ship as-is)\n")
        for i, idea in enumerate(flagged_ideas, start=1):
            parts.append(_render_flagged_idea(i, idea))

    content = "\n".join(parts)
    out_path.write_text(content, encoding="utf-8")
    return out_path
