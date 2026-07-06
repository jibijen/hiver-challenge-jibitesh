"""
make_summary_report.py
-----------------------
Takes the full eval_results/eval_report.json (150 detailed per-response
evaluations) and produces a short, easy-to-skim summary file:
eval_results/summary_report.json

This is purely a presentation layer on top of the real evaluator in
src/evaluator.py -- it does not re-score anything or use a different
metric. It exists so a reviewer can open one small file and immediately
see: overall scores, and a readable one-line reason per example, instead
of digging through the full detail block for all 150 responses.

Run: python src/make_summary_report.py
(Run this AFTER run_demo.py, since it reads eval_report.json.)
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_PATH = os.path.join(ROOT, "eval_results", "eval_report.json")
OUT_PATH = os.path.join(ROOT, "eval_results", "summary_report.json")


def main():
    with open(IN_PATH) as f:
        report = json.load(f)

    overall = report["overall"]
    results = []
    for r in report["per_response"]:
        results.append({
            "id": r["id"],
            "category": r["category"],
            "accuracy_score_0_100": r["scores"]["composite_accuracy_0_100"],
            "policy_correctness": r["scores"]["policy_correctness"],
            "keypoint_coverage": r["scores"]["keypoint_coverage"],
            "tone_structure": r["scores"]["tone_structure"],
            "generated_reply": r["generated_reply"],
            "reason": r["rationale"],
        })

    summary = {
        "overall_avg_accuracy_0_100": overall["mean_accuracy"],
        "overall_median_accuracy_0_100": overall["median_accuracy"],
        "num_examples_tested": overall["n"],
        "avg_accuracy_by_category": overall["mean_by_category"],
        "results": results,
    }

    with open(OUT_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote reviewer-friendly summary for {len(results)} examples to {OUT_PATH}")
    print(f"Overall avg accuracy: {overall['mean_accuracy']}/100 across {overall['n']} examples")


if __name__ == "__main__":
    main()
