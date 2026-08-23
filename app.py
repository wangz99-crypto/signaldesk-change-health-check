from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from health_engine import (
    HEALTH_THRESHOLDS,
    aggregate_period,
    evaluate_change,
    evaluate_health,
    load_events,
)

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "sample-data" / "product_usage_events.csv"

STATUS_LABELS = {
    "healthy": "🟢 Healthy",
    "watch": "🟡 Watch",
    "degradation_warning": "🔴 Degradation Warning",
    "data_caveat": "⚪ Data Caveat",
}

VERDICT_LABELS = {
    "likely_improved": "🟢 Likely Improved",
    "no_material_change": "⚪ No Material Change",
    "mixed_evidence": "🟡 Mixed Evidence",
    "likely_degraded": "🔴 Likely Degraded",
    "inconclusive": "⚪ Inconclusive",
}

METRIC_LABELS = {
    "completion_rate": "Completion",
    "acceptance_rate": "Acceptance",
    "review_rate": "Review rate",
    "avg_minutes_saved": "Minutes saved",
    "user_rating": "User rating",
    "median_confidence": "Model confidence",
}


def fmt_value(metric: str, value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if metric in {"completion_rate", "acceptance_rate", "review_rate"}:
        return f"{value:.1%}"
    if metric in {"user_rating", "avg_minutes_saved"}:
        return f"{value:.2f}"
    return f"{value:.2f}"


def fmt_delta(metric: str, delta: float | None, delta_kind: str) -> str:
    if delta is None or pd.isna(delta):
        return "N/A"
    if delta_kind == "relative":
        return f"{delta:+.1%} vs baseline"
    if metric in {"completion_rate", "acceptance_rate", "review_rate"}:
        return f"{delta * 100:+.1f} pp vs baseline"
    return f"{delta:+.2f} vs baseline"


def severity_icon(severity: str) -> str:
    return {
        "critical": "🔴",
        "watch": "🟡",
        "stable": "🟢",
        "material": "●",
        "directional": "↗",
        "noise": "·",
        "not_comparable": "⚠️",
        "unavailable": "—",
    }.get(severity, "")


def change_evidence_label(signal) -> str:
    if not signal.comparable or signal.severity == "not_comparable":
        return "⚠️ Not comparable"
    if signal.severity == "unavailable":
        return "— Unavailable"
    if signal.severity == "noise" or signal.direction == "flat":
        return "· Within noise band"
    if signal.direction == "improving":
        prefix = "🟢" if signal.severity == "material" else "↗"
        strength = "Material improvement" if signal.severity == "material" else "Directional improvement"
        return f"{prefix} {strength}"
    if signal.direction == "degrading":
        prefix = "🔴" if signal.severity == "material" else "↘"
        strength = "Material deterioration" if signal.severity == "material" else "Directional deterioration"
        return f"{prefix} {strength}"
    return signal.direction.replace("_", " ").title()


def threshold_levels(metric: str, baseline: float) -> tuple[float, float]:
    rule = HEALTH_THRESHOLDS[metric]
    if rule.get("relative"):
        if rule["better"] == "higher":
            return baseline * (1 - rule["watch"]), baseline * (1 - rule["critical"])
        return baseline * (1 + rule["watch"]), baseline * (1 + rule["critical"])
    if rule["better"] == "higher":
        return baseline - rule["watch"], baseline - rule["critical"]
    return baseline + rule["watch"], baseline + rule["critical"]


def daily_metric_series(df: pd.DataFrame, workflow: str, source: str, metric: str) -> pd.DataFrame:
    rows = df[(df["workflow"] == workflow) & (df["source"] == source) & (~df["is_hard_excluded"])].copy()
    records = []
    for date, day in rows.groupby("date"):
        agg = aggregate_period(day)
        records.append({"date": date, "value": agg.get(metric)})
    return pd.DataFrame(records).sort_values("date")


def selected_notes(df: pd.DataFrame, workflow: str, source: str, date: str) -> list[str]:
    ts = pd.Timestamp(date)
    notes = df.loc[
        (df["workflow"] == workflow) & (df["source"] == source) & (df["date"] == ts),
        "notes",
    ].dropna().astype(str)
    return [n for n in notes.tolist() if n]


def render_status(result) -> None:
    label = STATUS_LABELS[result.status]
    if result.status == "degradation_warning":
        st.error(f"### {label}\nMultiple signals indicate the workflow may be degrading.")
    elif result.status == "watch":
        st.warning(f"### {label}\nSome signals moved outside the recent healthy range.")
    elif result.status == "healthy":
        st.success(f"### {label}\nNo material degradation signal was detected against the recent baseline.")
    else:
        st.warning(f"### {label}\nThis observation should not be interpreted as a normal health reading.")


def render_metric_cards(result) -> None:
    if not result.signals:
        return
    ordered = ["completion_rate", "acceptance_rate", "user_rating", "avg_minutes_saved", "review_rate"]
    cols = st.columns(5)
    for col, metric in zip(cols, ordered):
        signal = result.signals[metric]
        with col:
            st.caption(f"{severity_icon(signal.severity)} {METRIC_LABELS[metric]}")
            st.metric(
                label="Current",
                value=fmt_value(metric, signal.current),
                delta=fmt_delta(metric, signal.delta, signal.delta_kind) if signal.comparable else "Not comparable",
                delta_color="inverse" if metric == "review_rate" else "normal",
            )


def render_trend(df: pd.DataFrame, workflow: str, source: str, result) -> None:
    if not result.signals:
        return
    options = ["acceptance_rate", "completion_rate", "user_rating", "avg_minutes_saved", "review_rate"]
    metric = st.selectbox("Trend metric", options, format_func=lambda x: METRIC_LABELS[x])
    series = daily_metric_series(df, workflow, source, metric)
    signal = result.signals[metric]
    if signal.baseline is not None and signal.comparable:
        watch, critical = threshold_levels(metric, signal.baseline)
        series["Watch threshold"] = watch
        series["Critical threshold"] = critical
    # Streamlit treats a datetime index as continuous time and may render hourly
    # tick labels for this tiny daily dataset. Use explicit calendar-date labels so
    # the chart shows only the actual observation dates (e.g., Aug 4, Aug 5).
    series["date_label"] = (
        pd.to_datetime(series["date"])
        .dt.strftime("%b %d")
        .str.replace(" 0", " ", regex=False)
    )
    series = series.rename(columns={"value": METRIC_LABELS[metric]}).drop(columns=["date"])

    # Use an explicit Vega-Lite ordinal x-axis instead of st.line_chart's
    # automatic categorical axis. This keeps the seven daily labels horizontal
    # (Aug 1 ... Aug 7) rather than rotating them vertically.
    date_order = series["date_label"].tolist()
    chart_data = series.melt(
        id_vars=["date_label"],
        var_name="Series",
        value_name="Value",
    ).dropna(subset=["Value"])

    chart_spec = {
        "mark": {"type": "line", "point": True},
        "encoding": {
            "x": {
                "field": "date_label",
                "type": "ordinal",
                "sort": date_order,
                "axis": {
                    "title": None,
                    "labelAngle": 0,
                    "labelOverlap": False,
                    "labelPadding": 8,
                },
            },
            "y": {
                "field": "Value",
                "type": "quantitative",
                "axis": {"title": None},
                "scale": {"zero": False},
            },
            "color": {
                "field": "Series",
                "type": "nominal",
                "legend": {"title": None, "orient": "bottom"},
            },
            "tooltip": [
                {"field": "date_label", "type": "ordinal", "title": "Date"},
                {"field": "Series", "type": "nominal"},
                {"field": "Value", "type": "quantitative", "format": ".3f"},
            ],
        },
    }
    st.vega_lite_chart(chart_data, chart_spec, use_container_width=True)
    st.caption(
        "Threshold lines are prototype heuristics relative to the selected workflow/source baseline, "
        "not company SLAs. Hard-excluded rows are omitted from the trend."
    )


def render_caveats(result) -> None:
    if result.caveats:
        st.markdown("#### Data / interpretation caveats")
        for caveat in result.caveats:
            st.write(f"- {caveat}")


def render_confidence(result) -> None:
    if result.confidence_divergence:
        st.warning(
            "**Confidence–outcome divergence:** model confidence increased while multiple human/operational "
            "outcomes deteriorated. Confidence is diagnostic only and does not improve the health verdict."
        )


def render_change_section(df: pd.DataFrame, workflow: str, source: str, date: str, notes: list[str]) -> None:
    lower_notes = " ".join(notes).lower()
    is_known_change = "new prompt version started" in lower_notes or "review policy changed" in lower_notes
    if not is_known_change:
        return

    st.divider()
    st.subheader("Change verdict")
    st.caption(f"Known change detected on {date}; verdict uses fixed pre/post calendar windows around that date.")
    change = evaluate_change(df, workflow, source, date)
    label = VERDICT_LABELS[change.verdict]

    if change.verdict == "likely_improved":
        st.success(f"### {label}")
    elif change.verdict == "likely_degraded":
        st.error(f"### {label}")
    elif change.verdict == "mixed_evidence":
        st.warning(f"### {label}")
    else:
        st.info(f"### {label}")

    c1, c2 = st.columns(2)
    c1.caption("Pre window")
    c1.write(", ".join(change.pre_dates) or "Insufficient clean data")
    c2.caption("Post window")
    c2.write(", ".join(change.post_dates) or "Insufficient clean data")

    if change.signals:
        rows = []
        for metric, signal in change.signals.items():
            rows.append({
                "Metric": METRIC_LABELS[metric],
                "Before": fmt_value(metric, signal.baseline),
                "After": fmt_value(metric, signal.current),
                "Evidence": change_evidence_label(signal),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    for caveat in change.caveats:
        st.write(f"- ⚠️ {caveat}")

    st.caption(
        "Change verdicts require corroboration across multiple signals. Model confidence is excluded from the verdict."
    )


def next_action(result) -> str:
    if result.status == "data_caveat":
        return "Repair or exclude the flagged observation before using it as a baseline or rollout signal."
    if result.confidence_divergence:
        return "Review a sample of outputs and collect a clean follow-up window; do not treat higher model confidence as evidence of quality."
    if result.status == "degradation_warning":
        return "Investigate the red core signals before broader rollout and verify whether any policy or instrumentation change explains the shift."
    if result.status == "watch":
        return "Keep the workflow under observation for another comparable period and inspect the metric(s) that crossed the warning band."
    return "Continue monitoring against the same comparable baseline; no escalation is indicated by this prototype."


st.set_page_config(page_title="SignalDesk Change Health Check", layout="wide")
st.title("SignalDesk Change Health Check")
st.caption(
    "A lightweight monitor for one question: after an AI workflow change, are human and operational outcomes "
    "actually getting better—or are the metrics noisy, conflicting, or not comparable?"
)

@st.cache_data
def get_data() -> pd.DataFrame:
    return load_events(str(DATA_PATH))


df = get_data()

with st.sidebar:
    st.header("Evaluation target")
    workflows = sorted(df["workflow"].unique().tolist())
    default_workflow = workflows.index("Reply draft") if "Reply draft" in workflows else 0
    workflow = st.selectbox("Workflow", workflows, index=default_workflow)

    sources = sorted(df.loc[df["workflow"] == workflow, "source"].unique().tolist())
    default_source = sources.index("queue") if "queue" in sources else 0
    source = st.selectbox("Source", sources, index=default_source)

    dates = sorted(df.loc[(df["workflow"] == workflow) & (df["source"] == source), "date"].dt.strftime("%Y-%m-%d").unique().tolist())
    date = st.selectbox("Selected date", dates, index=len(dates) - 1)
    st.caption("Baseline: previous 3 clean comparable days")

result = evaluate_health(df, workflow, source, date)
notes = selected_notes(df, workflow, source, date)

render_status(result)
st.caption("Health alerts detect deterioration; they do not by themselves prove that the latest prompt or policy change caused it.")

if result.baseline_dates:
    st.caption(f"Baseline dates: {', '.join(result.baseline_dates)}")
if notes:
    st.caption("Observation note: " + " | ".join(notes))

render_metric_cards(result)
render_confidence(result)

# A hard-excluded observation intentionally has no health signals. Hiding the
# trend section in that state makes it clear that the app is refusing to
# interpret untrustworthy data rather than failing to render a chart.
if result.signals:
    st.subheader("Metric trend & alert thresholds")
    render_trend(df, workflow, source, result)

render_caveats(result)

st.subheader("What to look at next")
st.write(next_action(result))

render_change_section(df, workflow, source, date, notes)

with st.expander("How the checker decides"):
    st.markdown(
        """
- Compare only within the same **workflow + source**.
- Health baseline = previous **3 clean comparable days**.
- Core signals: **Completion, Acceptance, User rating**.
- Supporting signals: **Minutes saved, Review rate**.
- Model confidence is **diagnostic only**.
- A core critical signal, or several corroborating warning signals, can trigger a degradation warning.
- Known duplicate/demo traffic is excluded. A review-policy change makes review rate non-comparable rather than automatically good or bad.
- Change verdicts use fixed calendar windows so an excluded day is not silently replaced with later data from a different regime.
        """
    )
