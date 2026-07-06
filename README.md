# AI Email Suggested-Response System

An end-to-end system that (1) owns a dataset of past support emails and
replies, (2) generates a suggested reply to a new incoming email using an
LLM grounded in that dataset, and (3) scores how good the generated reply
is, with per-response and overall reporting.

Fictional company used throughout: **Nimbus Cloud**, a project-management
SaaS. All data is synthetic (see below).

```
hiver-email-response/
├── data/
│   ├── generate_dataset.py   # builds the 150-example dataset
│   └── dataset.json          # generated output (150 email/reply pairs)
├── src/
│   ├── retriever.py          # TF-IDF retrieval over past emails (RAG)
│   ├── generator.py          # LLM suggested-reply generator
│   ├── llm_judge.py          # optional LLM-as-judge scorers
│   ├── evaluator.py          # the accuracy/evaluation system
│   └── validate_metric.py    # validates the metric against human ratings
├── eval_results/
│   ├── eval_report.json      # sample run output (per-response + overall)
│   └── human_ratings.json    # author's read-through ratings, for validation
├── run_demo.py                # single entry point, runs everything
└── requirements.txt
```

## 1. How to run

**A) The automated batch process (this is what the recruiters check):**
```bash
pip install -r requirements.txt

# Optional: use a real LLM instead of the offline mock fallback.
# Set ONE of these (Claude is used if both are set):
export ANTHROPIC_API_KEY=sk-...     # to use Claude
# or
export GEMINI_API_KEY=...           # to use Gemini instead

python run_demo.py
```

This will (re)generate `data/dataset.json` if missing, **split the 150
examples into 120 used for retrieval and 30 held out as a genuine test
set** (so a test email can never retrieve itself or a near-duplicate as
its own few-shot example), print one suggested reply for a sample email,
run the evaluator over the 30 held-out test examples, write
`eval_results/eval_report.json` (full detail), and then write
`eval_results/summary_report.json` — a short, easy-to-skim version with
overall averages, per-category averages, and a one-line reason per example.
(Set `EVAL_TEST_SIZE` as an env var to change the held-out test size from
the default of 30.)

To validate the accuracy metric itself against independent quality ratings:

```bash
python src/validate_metric.py
```

**B) Try it live yourself (optional, not part of the graded batch process):**
```bash
python src/try_it_live.py
```
Type a subject, then the email body, press Enter on a blank line to
submit, and it prints a suggested reply instantly using the same
retrieval+generation pipeline as the batch process — just for one email
you type, interactively, instead of all 150 at once.

Without an API key the generator automatically falls back to a
deterministic **mock LLM** so the whole pipeline still runs end-to-end for
grading (see `src/generator.py::mock_llm`). This isn't meant to look like a
polished reply — it exists purely so `run_demo.py` works with zero setup.
With `ANTHROPIC_API_KEY` set, `generator.py` calls Claude for real.

## 2. The dataset

**Where it came from:** hand-authored, template-parameterized synthetic
data (`data/generate_dataset.py`), not a real customer's support tickets.
I built 15 category templates (Billing, Technical, Security, API, Account,
Subscription, Integrations, Bug Reports, Feature Requests, Sales,
Onboarding, Refunds, Cancellation, Complaints, General Inquiry), each with:
a realistic subject/body pattern, a company-policy snippet that acts as
ground truth, an "ideal reply" skeleton, and a checklist of `expected_points`
a good reply should hit. 10 concrete variants per category (150 total) are
produced by substituting customer names, dates, amounts, and issue details
from curated pools.

**Why this is representative (and where it isn't):** the categories,
policy language, and tone are modeled on how real B2B SaaS support tickets
actually read (I've used/observed tools like this). The structure —
subject + policy-grounded reply + explicit success criteria — mirrors what
a real support team's macros/playbooks look like. The honest limitation:
this is *not* a substitute for real historical tickets. It has no
real customer noise (typos, multi-issue emails, attachments, back-and-forth
threads), and because it's template-generated, a model could in principle
learn the templates rather than general support-reply skill. I call this
out explicitly rather than pretend otherwise — a production version of this
system should be retrained/re-validated on real historical tickets before
any real use.

Each record looks like:
```json
{
  "id": "TCK-48059",
  "category": "Subscription",
  "sub_intent": "downgrade_timing",
  "customer_name": "Tunde Okafor",
  "customer_type": "Free",
  "sentiment": "neutral",
  "priority": "low",
  "subject": "...",
  "incoming_email": "...",
  "company_policy_context": "Downgrades take effect at the next billing cycle...",
  "expected_points": ["states correct effective-date rule...", "..."],
  "sent_reply": "..."
}
```

**Sub-intents, not just categories:** each of the 15 top-level categories
(Account, Billing, ...) is split into 2 distinct **sub-intents** (e.g.
Account -> `password_reset_not_received` vs. `ownership_transfer`), each
with its own accurate `company_policy_context`, its own `expected_points`
checklist, and its own reply template. Earlier, every example in a
category shared one policy snippet, which meant a password-reset email
could get grounded in an unrelated ownership-transfer policy just because
both fall under "Account." Splitting by sub-intent makes the ground truth
in this dataset actually match what each individual email is about.

## 3. Generating suggested responses (Gen AI)

`src/generator.py` + `src/retriever.py`. For a new incoming email:

1. **Retrieve** the 5 most similar past (email, reply) pairs via TF-IDF
   cosine similarity over the dataset (`retriever.py`), and predict the
   category by majority vote over the top-5 matches.
2. **Ground** the prompt in the DISTINCT company-policy snippets found
   across those 5 neighbors (usually 1-3 unique ones), not just the single
   closest match's policy. Early on, the generator always trusted the #1
   retrieved neighbor's policy, which is fragile: TF-IDF is lexical
   similarity, not "same underlying issue," so two emails can be top-1
   similar within the same category while describing different sub-issues.
   Now the generator shows the LLM every candidate policy and lets the
   LLM's judgment pick which one(s) genuinely apply -- closer to how a
   human agent skims a few related macros before choosing one, rather than
   auto-trusting a similarity score. The offline mock fallback (no API key)
   does a lightweight keyword-overlap check for the same purpose, so this
   behavior is visible even without calling a real LLM.
3. **Prompt an LLM** (Claude or Gemini, see below) with a system prompt
   (tone/structure/anti-hallucination rules, and an explicit instruction
   not to default to "candidate #1 out of habit") plus the few-shot
   examples and all candidate policies, asking it to write a new reply --
   not copy the examples verbatim.

**Which LLM:** `generator.py` supports Claude (`ANTHROPIC_API_KEY`) or
Gemini (`GEMINI_API_KEY`) interchangeably -- whichever key is set is used
(Claude takes priority if both are set; override with `GENERATION_ENGINE=
claude|gemini|mock`). With neither key set, it falls back to a
deterministic mock so the pipeline still runs end-to-end for grading.

**Why retrieval + few-shot prompting instead of fine-tuning or a classical
classifier:**
- The task explicitly requires generative grounding, not classification.
- Fine-tuning would need far more real, high-quality data than 150
  synthetic examples to avoid essentially memorizing the templates instead
  of learning general reply-writing skill.
- Prompting/RAG lets the **policy text be the single source of truth** and
  updated independently of any model weights — important since support
  policies (refund windows, rate limits) change more often than you'd want
  to retrain a model.
- Trade-off: this costs tokens/latency per request and is more sensitive to
  prompt design than a fine-tuned model would be once you have enough real
  data to justify fine-tuning at scale.
- TF-IDF retrieval (vs. embeddings) was chosen so the whole pipeline runs
  fully offline with zero API dependency for the retrieval step; the
  trade-off is it's lexical, not semantic, so it can miss paraphrases. For
  this dataset's fairly templated vocabulary that trade-off is acceptable;
  a production system should swap in embedding-based retrieval.

## 4. The accuracy/evaluation system (the core of this challenge)

### What does "accurate" mean here?

Exact match / n-gram overlap (BLEU-style) is the wrong tool: two replies
can use completely different wording and both be excellent, or look
similar and both get the policy wrong. So the metric decomposes "quality
of a suggested reply" into four things that actually matter, each scored
0–1 and combined into a weighted **0–100 composite Accuracy Score**:

| Dimension | Weight | What it checks | How it's scored |
|---|---|---|---|
| **Policy / factual correctness** | 0.35 | Does the reply state the *correct* policy facts, and avoid inventing ones not in the given context? | Heuristic: flags numeric claims (amounts, day-counts) not present in the policy context, rewards reuse of correct policy terms. Optional: LLM-as-judge (`llm_judge.py::llm_policy_judge`) for genuine semantic grading. |
| **Key-point / task coverage** | 0.30 | Does the reply hit the checklist of things a good reply must do for this ticket (`expected_points`)? | Heuristic: content-word overlap per point. Optional: LLM-as-judge (`llm_keypoint_judge`) for semantic (not just lexical) coverage. |
| **Tone & structure** | 0.15 | Greeting, sign-off, reasonable length, no robotic/dismissive phrases, empathy present when sentiment is angry/frustrated/anxious. | Pure deterministic heuristic — cheap, and this dimension genuinely is checklist-like, so a heuristic is appropriate (no need for an LLM call). |
| **Reference similarity** | 0.20 | Guardrail signal: how lexically similar is this to the reply that was actually sent? | TF-IDF cosine similarity. Deliberately *not* the primary signal — a good reply can legitimately diverge from the reference — but a very low score here alongside high scores elsewhere is a flag worth a human glance. |

This runs by default with the heuristic scorers (zero API dependency, so
`run_demo.py` always works). Passing `keypoint_judge=llm_keypoint_judge,
policy_judge=llm_policy_judge` into `evaluate_response()` swaps in the LLM
judges from `llm_judge.py` for materially better semantic grading, at the
cost of API calls per evaluation.

### Why these weights, and how I checked the metric isn't just a number

The core design bet is: **policy correctness and task coverage should
dominate the score** (0.35 + 0.30 = 0.65) because a reply that is warm and
well-formatted but tells the customer the wrong refund window is a bad
reply, full stop — no amount of good tone should be able to compensate for
that. Tone/structure and reference-similarity are lower-weighted
guardrails/polish signals, not the main determinant of "accurate."

To check this isn't an arbitrary formula, `src/validate_metric.py`
implements the intended validation loop: take a sample of generated
responses, get an independent overall-quality rating (1–5) for each from a
source outside the metric itself, and compute the Spearman rank
correlation between that rating and the composite score. In this repo, I
ran that loop myself as a first pass (read all 20 sampled replies and rated
them 1–5 based on genuine judgment of quality, saved in
`eval_results/human_ratings.json`) and got:

```
n = 20
Spearman rho = 0.870 (p = 0.0000)
-> Metric tracks human-perceived quality reasonably well.
```

That's a single-rater, single-run check — not a substitute for a real
inter-rater study — but it's a reproducible way to catch a metric that's
badly miscalibrated (e.g., one that rewards long emails regardless of
correctness). The intended production workflow is to have 2–3 human raters
score a rotating sample weekly and re-run this correlation as a regression
test on the metric itself, not just on the generator.

### Reporting

`evaluate_response()` returns, per response: the four sub-scores, the
composite 0–100 score, a structured `detail` block (which key points were
covered/missed, which numbers were "invented," which tone checks passed),
and a one-line human-readable rationale. `aggregate()` rolls this up into
an overall report: mean/median/stdev/min/max accuracy, and mean accuracy
broken down **by category**, so you can see e.g. that a fine-tuned/prompted
model is systematically weaker on Security tickets than Sales tickets.
Sample output: `eval_results/eval_report.json`.

## 5. Known limitations / what I'd do next with more time

- Dataset is synthetic; the biggest single upgrade would be validating (or
  replacing) it with real anonymized support tickets.
- Retrieval is TF-IDF, not embeddings — fine for this vocabulary size, but
  would degrade on paraphrase-heavy real-world emails.
- The 150 examples are template-generated with only 10 variants per
  category, so even with a held-out test split (see below), some test
  emails are still fairly close in wording to their nearest retrieval
  neighbor. A larger, more varied dataset would make the held-out
  evaluation more meaningful.
- The heuristic policy/keypoint scorers are approximations; the LLM-judge
  versions in `llm_judge.py` are meaningfully better and should be the
  default once API cost/latency at evaluation time is acceptable.
- Metric validation here is one rater, one pass — needs a real multi-rater
  study before being trusted as a production quality gate.

**Note on train/test split:** `run_demo.py` splits the 150 examples into
120 (used as the retrieval/few-shot corpus) and 30 held out purely for
testing — a held-out test email is never used as a retrieval example for
itself or any other test email, which avoids the obvious "the model can
see a near-duplicate of the question in its own context" issue.

## 6. How I used AI tools

I used Claude (Anthropic) to help design and write this project — drafting
the category templates and policy snippets, structuring the evaluator's
scoring dimensions/weights, and writing/debugging the Python across
`generate_dataset.py`, `retriever.py`, `generator.py`, `evaluator.py`,
`llm_judge.py`, and `validate_metric.py`. All code was run and verified
end-to-end (see `eval_results/eval_report.json` for real output from a live
run of `run_demo.py`), and the human-ratings pass used for metric
validation was a genuine read-through of the generated replies, not
fabricated numbers.
