"""
evaluate_routing.py
===================
Measures LLM router accuracy against 14 labelled test queries.
Place in project root. Run: python evaluate_routing.py
Requires: GROQ_API_KEY in .env
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.engine.ocean_engine import call_llm, ROUTER_PROMPT
import pandas as pd

ROUTING_TEST = [
    # SQL_ONLY
    ("What was the surface temperature of Arabian Sea in June 2023?",    "SQL_ONLY"),
    ("Show the salinity trend of Bay of Bengal across all months of 2023","SQL_ONLY"),
    ("What is the highest dissolved oxygen recorded in the Arabian Sea?", "SQL_ONLY"),
    ("What is the average temperature in Bay of Bengal?",                 "SQL_ONLY"),
    # VECTOR_ONLY
    ("What do Indian mackerel eat?",                                      "VECTOR_ONLY"),
    ("Explain the life cycle of tiger prawns",                            "VECTOR_ONLY"),
    ("What is the difference between a thermocline and a halocline?",     "VECTOR_ONLY"),
    ("How does upwelling affect fish aggregation in the Arabian Sea?",    "VECTOR_ONLY"),
    # HYBRID
    ("Is the current salinity in the Arabian Sea suitable for tiger prawns?","HYBRID"),
    ("Where should I fish for yellowfin tuna in June?",                   "HYBRID"),
    ("What are ideal conditions for sardine fishing right now?",           "HYBRID"),
    # PREDICTION
    ("What will the Arabian Sea surface temperature be in August 2026?",  "PREDICTION"),
    ("Predict the Bay of Bengal salinity for December 2026",              "PREDICTION"),
    ("What will the chlorophyll be in August 2026?",                      "PREDICTION"),
]

BASELINES = {
    "always_sql":    "SQL_ONLY",
    "always_vector": "VECTOR_ONLY",
    "always_hybrid": "HYBRID",
}

print("=" * 70)
print("FloatChat — Routing Accuracy Evaluation")
print("=" * 70)

correct_llm = 0
results = []
for q, expected in ROUTING_TEST:
    raw    = call_llm(ROUTER_PROMPT.format(question=q, history="No previous conversation."))
    raw_up = raw.strip().upper()
    predicted = "SQL_ONLY"
    for label in ["PREDICTION", "HYBRID", "VECTOR_ONLY", "SQL_ONLY"]:
        if label in raw_up:
            predicted = label
            break
    ok = predicted == expected
    if ok:
        correct_llm += 1
    results.append({
        "question":  q[:65],
        "expected":  expected,
        "predicted": predicted,
        "correct":   ok,
    })
    print(f"  {'OK  ' if ok else 'FAIL'} expected={expected:<12} got={predicted:<12} | {q[:55]}")

df = pd.DataFrame(results)
llm_acc = correct_llm / len(ROUTING_TEST)

print()
print(f"LLM Router accuracy:    {llm_acc:.1%}  ({correct_llm}/{len(ROUTING_TEST)})")
print()
print("Baseline comparisons:")
for name, always in BASELINES.items():
    bl_correct = sum(1 for _, exp in ROUTING_TEST if exp == always)
    print(f"  {name:<20}: {bl_correct/len(ROUTING_TEST):.1%}  ({bl_correct}/{len(ROUTING_TEST)})")

df.to_csv("routing_eval_results.csv", index=False)
print("\nSaved: routing_eval_results.csv")