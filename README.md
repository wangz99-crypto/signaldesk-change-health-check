# SignalDesk Change Health Check

## Track Chosen
Track A — Fictional Domain Packet

## What I Built
A small Streamlit health checker for one practical question: **after an AI workflow change, are outcomes actually improving, or are we seeing degradation, noise, or non-comparable metrics?**

The app compares only the same workflow + source. It uses recent clean observations for operational health alerts and separate fixed pre/post windows for change verdicts. It surfaces `Healthy`, `Watch`, `Degradation Warning`, or `Data Caveat`, plus `Likely Improved`, `No Material Change`, `Mixed Evidence`, `Likely Degraded`, or `Inconclusive` when a known change is evaluated.

Run it with:
```bash
pip install -r requirements.txt
streamlit run app.py
```
Optional checks: `pytest -q`.

## Who It Is For
A product or data teammate reviewing prompt or review-policy changes before broader rollout.

## Data Or Source Used
The provided fictional `product_usage_events.csv`.

## Assumptions I Made
- Acceptance rate = accepted outputs / completed sessions.
- Review rate = flagged outputs / completed sessions.
- Minutes saved is weighted by completed sessions when aggregating days.
- User rating and model confidence use available daily values because sample counts are not provided.
- Alert thresholds are transparent prototype heuristics, **not company SLAs**.
- Model confidence is diagnostic only, never treated as correctness.

## Data Issues Or Caveats I Noticed
Duplicate/demo traffic, inconsistent team casing, missing rating/confidence values, small samples, and a mid-day review-policy change. I exclude hard caveats and mark affected metrics non-comparable rather than silently imputing them.

## What I Would Do Next With More Time
Use longer history to calibrate thresholds, store explicit prompt/policy version IDs, and add output-level review labels for stronger causal evaluation.
