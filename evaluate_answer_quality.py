"""
evaluate_answer_quality.py
==========================
End-to-end answer quality evaluation using keyword presence scoring.
Place in project root. Run: python evaluate_answer_quality.py
Requires: FastAPI server running on port 8000 (uvicorn api:app --port 8000)
"""
import requests
import pandas as pd

API = "http://localhost:8000/api"

QUALITY_TESTS = [
    {
        "question":        "What was the surface temperature of the Arabian Sea in June 2023?",
        "category":        "SQL — point query",
        "must_contain":    ["30.4", "°C"],
        "must_not_contain":["unavailable", "I don't know", "BGC"],
    },
    {
        "question":        "What is the average temperature in Bay of Bengal?",
        "category":        "SQL — aggregate query",
        "must_contain":    ["long-term", "29", "°C"],
        "must_not_contain":["current", "latest", "February"],
    },
    {
        "question":        "What is the temperature in the Arabian Sea right now?",
        "category":        "SQL — current conditions",
        "must_contain":    ["Surface", "°C"],
        "must_not_contain":["Bathypelagic is 5"],
    },
    {
        "question":        "What do Indian mackerel eat?",
        "category":        "Vector — biology factual",
        "must_contain":    ["phytoplankton", "zooplankton"],
        "must_not_contain":["database", "SQL", "°C"],
    },
    {
        "question":        "What is the difference between a thermocline and a halocline?",
        "category":        "Vector — concept definition",
        "must_contain":    ["temperature", "salinity", "depth"],
        "must_not_contain":["SQL", "database"],
    },
    {
        "question":        "Is the current salinity in the Arabian Sea suitable for tiger prawns?",
        "category":        "Hybrid — data + biology",
        "must_contain":    ["PSU", "prawn"],
        "must_not_contain":["I don't know"],
    },
    {
        "question":        "What will the Arabian Sea surface temperature be in August 2026?",
        "category":        "Prediction — ML forecast with conformal",
        "must_contain":    ["°C", "2026"],
        "must_not_contain":["no recorded data exists for August 2026"],
    },
    {
        "question":        "What will the chlorophyll be in August 2026?",
        "category":        "Prediction — climatology",
        "must_contain":    ["mg/m", "Arabian"],
        "must_not_contain":["no recorded data", "unavailable"],
    },
    {
        "question":        "What was the Arabian Sea temperature in March 2019?",
        "category":        "Edge — before coverage",
        "must_contain":    ["2020", "January"],
        "must_not_contain":["BGC float data unavailable"],
    },
    {
        "question":        "Show the surface temperature trend of Arabian Sea across all months of 2023",
        "category":        "SQL — trend with chart",
        "must_contain":    ["°C"],
        "must_not_contain":["unavailable"],
    },
]

print("=" * 70)
print("FloatChat — End-to-End Answer Quality Evaluation")
print("=" * 70)

results = []
total_score = 0.0

for test in QUALITY_TESTS:
    try:
        res  = requests.post(
            f"{API}/chat",
            json={"message": test["question"], "history": []},
            timeout=90,
        )
        data = res.json()
        ans  = data.get("answer", "")
        ans_lower = ans.lower()

        hits   = sum(1 for k in test["must_contain"]     if k.lower() in ans_lower)
        misses = sum(1 for k in test["must_not_contain"] if k.lower() in ans_lower)

        precision = hits / len(test["must_contain"]) if test["must_contain"] else 1.0
        penalty   = misses / len(test["must_not_contain"]) if test["must_not_contain"] else 0.0
        score     = max(0.0, min(1.0, precision - penalty * 0.5))
        total_score += score

        has_chart = data.get("chart") is not None
        results.append({
            "category":  test["category"],
            "score":     round(score, 2),
            "hits":      f"{hits}/{len(test['must_contain'])}",
            "misses":    misses,
            "has_chart": has_chart,
        })
        print(f"  Score={score:.2f} chart={'Y' if has_chart else 'N'} | {test['category']}")
        print(f"    A: {ans[:110]}...")

    except Exception as e:
        print(f"  ERROR on '{test['question'][:50]}': {e}")
        results.append({"category": test["category"], "score": 0.0,
                        "hits": "0/0", "misses": 0, "has_chart": False})

df = pd.DataFrame(results)
mean_score = df["score"].mean()

print()
print(f"Mean answer quality score: {mean_score:.2f} / 1.00")
print(f"Questions with chart:      {df['has_chart'].sum()}/{len(df)}")

per_category = df.groupby("category")["score"].mean()
print("\nPer-category breakdown:")
for cat, sc in per_category.items():
    print(f"  {cat:<35} {sc:.2f}")

df.to_csv("answer_quality_results.csv", index=False)
print("\nSaved: answer_quality_results.csv")