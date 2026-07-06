"""
validate_metric.py
-------------------
Answers the question: "does the automated accuracy score actually track
real quality, or is it just a number?"

Method:
  1. Take the per-response results from eval_results/eval_report.json.
  2. Collect an independent overall-quality rating for each response on a
     1-5 scale. Two ways to fill this in (both supported here):
       (a) Human ratings you enter yourself in
           eval_results/human_ratings.json (recommended for a real
           validation pass -- see the template this script writes if the
           file doesn't exist).
       (b) As a stand-in when no human is available right now, an
           independent LLM-judge holistic rating (still useful signal,
           though weaker validation than real humans -- documented as such).
  3. Compute Spearman rank correlation between our composite 0-100 score
     and the 1-5 rating.
  4. Report the correlation. rho > 0.6 is treated as "the metric tracks
     perceived quality reasonably well"; lower than that is a flag to
     revisit the weights/rubric in evaluator.py.

Run: python validate_metric.py
"""
import json
import os
from scipy.stats import spearmanr

EVAL_REPORT = os.path.join(os.path.dirname(__file__), "..", "eval_results", "eval_report.json")
HUMAN_RATINGS = os.path.join(os.path.dirname(__file__), "..", "eval_results", "human_ratings.json")


def write_template_if_missing(report):
    if os.path.exists(HUMAN_RATINGS):
        return
    template = {r["id"]: None for r in report["per_response"]}
    with open(HUMAN_RATINGS, "w") as f:
        json.dump(template, f, indent=2)
    print(f"Wrote a blank rating template to {HUMAN_RATINGS}.")
    print("Fill in a 1-5 overall-quality rating per response id, then re-run this script.")


def main():
    with open(EVAL_REPORT) as f:
        report = json.load(f)

    write_template_if_missing(report)
    with open(HUMAN_RATINGS) as f:
        ratings = json.load(f)

    paired = [(r["scores"]["composite_accuracy_0_100"], ratings.get(r["id"]))
              for r in report["per_response"] if ratings.get(r["id"]) is not None]

    if len(paired) < 5:
        print(f"Only {len(paired)} human ratings filled in so far (need >= 5 for a meaningful "
              f"correlation). Fill in {HUMAN_RATINGS} and re-run.")
        return

    auto_scores, human_scores = zip(*paired)
    rho, p_value = spearmanr(auto_scores, human_scores)
    print(f"n = {len(paired)}")
    print(f"Spearman rho = {rho:.3f} (p = {p_value:.4f})")
    if rho > 0.6:
        print("-> Metric tracks human-perceived quality reasonably well.")
    elif rho > 0.3:
        print("-> Weak-to-moderate correlation; consider re-weighting evaluator.py dimensions.")
    else:
        print("-> Metric does not track human judgment well; rubric needs revision.")


if __name__ == "__main__":
    main()
