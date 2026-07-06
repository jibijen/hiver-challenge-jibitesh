"""
try_it_live.py
---------------
Interactive, "type an email and get a reply instantly" tester.

This is NOT the batch grading process the recruiters check (that's
run_demo.py -> generator.py + evaluator.py running over all 150 dataset
emails automatically). This is just a fun/manual way to poke at the live
system yourself with your own made-up emails.

Run: python src/try_it_live.py
Type your email text, press Enter twice (blank line) to submit, and it will
print the suggested reply. Type 'quit' to exit.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generator import ReplyGenerator

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset.json")


def read_multiline(prompt):
    print(prompt)
    lines = []
    while True:
        line = input()
        if line.strip().lower() == "quit":
            return None
        if line == "" and lines:
            break
        lines.append(line)
    return "\n".join(lines)


def main():
    print("=" * 60)
    print("Nimbus Cloud - Live Suggested Reply Tester")
    print("=" * 60)
    if os.environ.get("ANTHROPIC_API_KEY"):
        print("Mode: REAL Claude generation (ANTHROPIC_API_KEY detected)\n")
    else:
        print("Mode: MOCK fallback (no ANTHROPIC_API_KEY set — replies will look generic)\n")

    gen = ReplyGenerator(dataset_path=DATASET_PATH)

    while True:
        subject = input("Subject (or 'quit' to exit): ").strip()
        if subject.lower() == "quit":
            break
        body = read_multiline("Email body (blank line to submit, 'quit' to exit):")
        if body is None:
            break
        name = input("Customer first name (optional, press Enter to skip): ").strip() or "there"

        full_email = f"Subject: {subject}\n\n{body}\n\n- {name}"
        result = gen.generate(full_email, subject=subject, customer_first_name=name)

        print("\n--- Suggested Reply ---")
        print(f"(predicted category: {result['predicted_category']}, engine: {result['engine']})\n")
        print(result["suggested_reply"])
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
