"""
run_demo.py
-----------
One-command end-to-end demo:
  1. (Re)generates the dataset if missing.
  2. Splits the 150 examples into a 120-example RETRIEVAL corpus and a
     30-example HELD-OUT TEST set. The test set is never used for
     retrieval/few-shot examples, so a test email can never "see" itself
     (or a near-duplicate of itself) when generating its reply. This is a
     more rigorous, defensible setup than testing against the same corpus
     used for grounding.
  3. Generates a suggested reply for one example incoming email (demo).
  4. Runs the evaluator over the 30 held-out test examples and writes
     eval_results/eval_report.json + eval_results/summary_report.json.

Run: python run_demo.py
(Set ANTHROPIC_API_KEY env var first to use real Claude generations; otherwise
runs in mock mode automatically.)
"""
import json
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

DATASET_PATH = os.path.join(ROOT, "data", "dataset.json")

if not os.path.exists(DATASET_PATH):
    print("Dataset not found, generating it...")
    subprocess.run([sys.executable, os.path.join(ROOT, "data", "generate_dataset.py")], check=True)

from generator import ReplyGenerator
from evaluator import evaluate_response, aggregate

with open(DATASET_PATH) as f:
    dataset = json.load(f)

# --- Train/test split (fixed seed so it's reproducible) ---
TEST_SIZE = int(os.environ.get("EVAL_TEST_SIZE", "30"))
rng = random.Random(123)
shuffled = dataset[:]
rng.shuffle(shuffled)
test_set = shuffled[:TEST_SIZE]
test_ids = {d["id"] for d in test_set}

print(f"Split: {len(dataset) - len(test_ids)} examples used for retrieval, "
      f"{len(test_ids)} held out as the test set (never used for retrieval).\n")

# Generator's retrieval corpus EXCLUDES the held-out test examples.
gen = ReplyGenerator(dataset_path=DATASET_PATH, exclude_ids=test_ids)

print("=== 1) Generating a suggested reply for a brand-new sample email ===\n")
sample_subject = "Unable to receive password reset email"
sample_email = (
    "Subject: Unable to receive password reset email\n\n"
    "Hello Support,\n\n"
    "I'm trying to log into my account after several months, but I've forgotten my password. "
    "I've requested the password reset email multiple times, but nothing has arrived in my inbox or spam folder. "
    "Could you please help me regain access?\n\n"
    "Thanks,\n"
    "Jordan"
)
result = gen.generate(sample_email, subject=sample_subject, customer_first_name="Jordan")
print(json.dumps(result, indent=2))

print(f"\n=== 2) Running the evaluator over the {len(test_set)} held-out test examples ===\n")

results = []
for ex in test_set:
    gen_result = gen.generate(ex["incoming_email"], subject=ex["subject"], customer_first_name=ex["customer_name"].split()[0])
    eval_result = evaluate_response(gen_result["suggested_reply"], ex)
    eval_result["generated_reply"] = gen_result["suggested_reply"]
    eval_result["engine"] = gen_result["engine"]
    results.append(eval_result)

report = {"per_response": results, "overall": aggregate(results)}
out_path = os.path.join(ROOT, "eval_results", "eval_report.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report["overall"], indent=2))
print(f"\nFull report: {out_path}")

print("\n=== 3) Building reviewer-friendly summary report ===\n")
subprocess.run([sys.executable, os.path.join(ROOT, "src", "make_summary_report.py")], check=True)
