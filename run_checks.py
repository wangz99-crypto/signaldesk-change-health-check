from pprint import pprint
from health_engine import evaluate_change, evaluate_health, load_events, summarize_prompt_change

DATA = "sample-data/product_usage_events.csv"
df = load_events(DATA)

print("=== Aug 4 prompt-change verdicts ===")
print(summarize_prompt_change(df).to_string(index=False))

print("\n=== Aug 7 Reply draft / queue health ===")
h = evaluate_health(df, "Reply draft", "queue", "2026-08-07")
print("status:", h.status)
print("baseline:", h.baseline_dates)
print("confidence_divergence:", h.confidence_divergence)
print("caveats:", h.caveats)
for name, signal in h.signals.items():
    print(name, signal.to_dict())

print("\n=== Aug 5 Lead summary / email ===")
h2 = evaluate_health(df, "Lead summary", "email", "2026-08-05")
pprint(h2.to_dict())
