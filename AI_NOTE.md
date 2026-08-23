# AI Collaboration Note

## Did You Use AI?
Yes.

## How You Used It
I used ChatGPT as a thinking and implementation partner. It helped me challenge the initial problem framing, turn qualitative health rules into deterministic Python functions, draft test cases, and review edge cases in the messy dataset. I iterated on its suggestions rather than accepting a one-shot answer.

## One Prompt, Workflow, Or Moment That Helped
I initially considered ranking workflows or analyzing individual metric reliability. I used AI to pressure-test whether that would help a real product teammate. The useful shift was separating two questions: **“Is the workflow unhealthy now?”** from **“Did this specific change cause improvement or degradation?”** That led to separate Health Alerts and Change Verdicts, so the tool can warn on a bad operational state without overstating causal attribution.

## One Thing You Verified Or Decided Yourself
I verified metric definitions and suspicious rows against the domain packet and raw CSV before using them. I chose not to build a predictive model or composite health score because the dataset is small, aggregated, and contains known confounders. I also kept model confidence out of quality verdicts and added deterministic tests for duplicate/demo exclusions, missing values, policy-change comparability, and the Aug. 7 degradation case.
