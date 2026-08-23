import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from health_engine import evaluate_change, evaluate_health, load_events

DATA = os.path.join(ROOT, "sample-data", "product_usage_events.csv")


@pytest.fixture(scope="module")
def events():
    return load_events(DATA)


def test_team_casing_is_normalized(events):
    assert "product" not in set(events["team"])
    assert "Product" in set(events["team"])


def test_aug5_demo_duplicate_is_not_treated_as_real_health(events):
    result = evaluate_health(events, "Lead summary", "email", "2026-08-05")
    assert result.status == "data_caveat"
    assert result.excluded_current is True
    assert any("demo_account_traffic" in c for c in result.caveats)
    assert any("duplicate_export" in c for c in result.caveats)


def test_aug7_reply_queue_triggers_degradation_warning(events):
    result = evaluate_health(events, "Reply draft", "queue", "2026-08-07")
    assert result.status == "degradation_warning"
    assert result.baseline_dates == ["2026-08-04", "2026-08-05", "2026-08-06"]
    assert result.signals["completion_rate"].severity == "critical"
    assert result.signals["acceptance_rate"].severity == "critical"
    assert result.signals["user_rating"].severity == "critical"
    assert result.signals["avg_minutes_saved"].severity == "critical"
    assert result.signals["review_rate"].severity == "not_comparable"
    assert result.confidence_divergence is True


def test_aug7_review_policy_change_does_not_suppress_other_alerts(events):
    result = evaluate_health(events, "Reply draft", "queue", "2026-08-07")
    assert any("review policy changed" in c.lower() for c in result.caveats)
    assert result.status == "degradation_warning"


def test_aug7_policy_change_verdict_is_inconclusive(events):
    result = evaluate_change(events, "Reply draft", "queue", "2026-08-07")
    assert result.verdict == "inconclusive"
    assert any("mid-day" in c.lower() for c in result.caveats)


def test_aug4_lead_manual_is_likely_improved(events):
    result = evaluate_change(events, "Lead summary", "manual", "2026-08-04")
    assert result.verdict == "likely_improved"
    assert result.signals["acceptance_rate"].severity == "material"
    assert result.signals["acceptance_rate"].direction == "improving"


def test_aug4_reply_queue_is_no_material_change(events):
    result = evaluate_change(events, "Reply draft", "queue", "2026-08-04")
    assert result.verdict == "no_material_change"


def test_missing_confidence_does_not_block_health_evaluation(events):
    result = evaluate_health(events, "Feedback clustering", "manual", "2026-08-05")
    assert result.status in {"healthy", "watch", "degradation_warning"}
    assert any("confidence" in c.lower() for c in result.caveats)


def test_rates_stay_bounded(events):
    # Challenge data should never yield impossible pooled rates after cleaning.
    for workflow in events["workflow"].unique():
        for source in events.loc[events["workflow"] == workflow, "source"].unique():
            for date in events.loc[(events["workflow"] == workflow) & (events["source"] == source), "date"].dt.strftime("%Y-%m-%d").unique():
                result = evaluate_health(events, workflow, source, date)
                for metric in ("completion_rate", "acceptance_rate", "review_rate"):
                    if metric not in result.signals:
                        continue
                    value = result.signals[metric].current
                    if value is not None:
                        assert 0 <= value <= 1


def test_partial_rating_missingness_is_exposed_without_imputation(events):
    health = evaluate_health(events, "Reply draft", "manual", "2026-08-04")
    assert any("baseline user rating is incomplete" in c.lower() for c in health.caveats)

    change = evaluate_change(events, "Reply draft", "manual", "2026-08-04")
    assert any("user rating is incomplete" in c.lower() for c in change.caveats)
