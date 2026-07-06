"""
generator.py
------------
Given a new incoming email, produces a suggested reply using an LLM
(Claude, via the Anthropic API), grounded in the dataset through:
  1. Retrieval of the K most similar past (email, reply) pairs via
     retriever.py
  2. ALL of the DISTINCT company-policy snippets attached to those K
     neighbors (not just the single closest one)
  3. A system prompt that instructs the model to pick / synthesize the
     policy that actually matches THIS email's specific issue, and to
     never invent facts outside the provided candidates

WHY PROMPTING + RETRIEVAL, NOT FINE-TUNING:
  - Fine-tuning needs a much larger, higher-quality dataset than 150
    synthetic examples to avoid overfitting to the templates themselves.
  - Retrieval + few-shot prompting lets the *policy text* (source of truth)
    change without retraining anything.
  - Trade-off: prompting is more sensitive to prompt design and costs
    tokens per call.

WHY THE LLM PICKS THE POLICY, NOT THE RETRIEVER (important design change):
Earlier versions of this generator hard-coded `policy_context =
few_shot[0]["company_policy_context"]` -- i.e. whichever past example the
TF-IDF retriever ranked #1 "won," and its policy snippet was force-fed to
the LLM as the only truth. That's fragile: TF-IDF is lexical similarity,
not "same underlying issue." Two emails can both be top-1 similar within
the same broad category (e.g. "Account") while actually describing
different sub-problems (a password-reset delivery issue vs. an ownership
transfer) -- so the #1 neighbor's policy can simply be the wrong policy for
the new email.

The fix: retrieve K neighbors, collect the DISTINCT policy snippets among
them (usually 1-3 unique ones even across K=5 examples), and show the LLM
all of them side by side, explicitly asking it to judge which one (if any)
actually matches the customer's specific issue -- the same way a human
support agent skims 2-3 related macros before picking the one that fits.
The LLM is only ever allowed to state facts drawn from these candidates
(never invent new ones), but the SELECTION among them is delegated to the
LLM's judgment rather than pre-decided by similarity score alone. This is
still fully grounded/RAG -- we've just moved the "which grounding fact
applies" decision to the place with more context, the LLM call itself.

Works with (checked in this order):
  - ANTHROPIC_API_KEY set  -> calls Claude via the Anthropic SDK
  - GEMINI_API_KEY set     -> calls Gemini via the google-generativeai SDK
  - neither key set        -> falls back to a deterministic template-based
                               "mock LLM" so the pipeline still runs
                               end-to-end for grading/demo purposes. The
                               mock also does a lightweight keyword-overlap
                               check to pick among candidate policies
                               rather than always defaulting to the #1
                               neighbor, so the fix is visible even without
                               an API key.
  You can also force which engine is used regardless of keys present via
  the GENERATION_ENGINE env var: "claude", "gemini", or "mock".
"""
import os
import re
import sys
from retriever import EmailRetriever

# Load a .env file (if present) so GEMINI_API_KEY / ANTHROPIC_API_KEY can be
# set ONCE in a file instead of re-typed with `export` every terminal
# session. Safe no-op if python-dotenv isn't installed or .env doesn't exist.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

SYSTEM_PROMPT = """You are a support agent for Nimbus Cloud, a project-management SaaS.
Write a suggested reply to the customer's email below.

You will be given more than one CANDIDATE policy snippet, drawn from past
tickets that are broadly similar to this one. They may NOT all apply --
your first job is to decide, from the customer's actual email, which
candidate (if any) genuinely matches their specific issue. Do not default
to "Candidate 1" out of habit; read the customer's email carefully first.

Rules:
- Identify which candidate policy actually addresses the customer's specific
  question. If more than one is relevant, you may combine them. If none of
  the candidates cleanly matches, use the closest one but write the reply so
  it asks a clarifying question rather than confidently stating a policy
  that might not apply.
- Ground every factual/policy claim ONLY in the candidate policy text
  provided. Never invent a policy, discount, refund amount, or timeline
  that isn't in one of the candidates.
- Address the customer by first name.
- Be warm and specific, not generic corporate boilerplate.
- Keep it to 4-8 sentences.
- End with a clear next step (what you're doing, or what you need from them).
- Do not sign off with a fake human name; sign off as "Nimbus Cloud Support".
"""


def _dedupe_candidates(few_shot):
    """Collect distinct policy snippets among the retrieved neighbors,
    keeping track of which example(s) each came from (useful for debugging
    / the policy_context_used field)."""
    seen = {}
    for ex in few_shot:
        policy = ex.get("company_policy_context", "")
        if not policy:
            continue
        if policy not in seen:
            seen[policy] = []
        seen[policy].append(ex["id"])
    return [{"policy": policy, "source_ids": ids} for policy, ids in seen.items()]


def build_prompt(incoming_email, subject, candidates, few_shot_examples):
    candidates_block = "\n\n".join(
        f"CANDIDATE {i+1} (from tickets like {', '.join(c['source_ids'])}):\n{c['policy']}"
        for i, c in enumerate(candidates)
    )
    examples_block = "\n\n".join(
        f"---\nExample past email:\n{ex['incoming_email']}\n\nExample sent reply:\n{ex['sent_reply']}\n---"
        for ex in few_shot_examples
    )
    user_prompt = f"""Candidate policy snippets (pick the one(s) that actually apply -- do not assume #1 is correct):
{candidates_block}

Similar past emails and the replies that were actually sent (for tone/structure reference only; do not copy verbatim, adapt to the new email; these are NOT necessarily the same sub-issue as the new email):
{examples_block}

Now write a reply to this NEW incoming email. First privately consider which
candidate policy actually matches this specific issue, then write the reply
using only that grounding.

Subject: {subject}

{incoming_email}
"""
    return user_prompt


def call_claude(system_prompt, user_prompt, model="claude-sonnet-4-6", max_tokens=500):
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return "".join(block.text for block in resp.content if block.type == "text")


def call_gemini(system_prompt, user_prompt, model="gemini-2.5-flash", max_tokens=500):
    """Calls Google's Gemini API instead of Claude. Requires GEMINI_API_KEY
    env var and the `google-generativeai` package (see requirements.txt).
    Kept as a drop-in alternative to call_claude -- same inputs/outputs
    (system prompt + user prompt in, plain text reply out) so ReplyGenerator
    doesn't need to care which provider actually generated the reply."""
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    gmodel = genai.GenerativeModel(model_name=model, system_instruction=system_prompt)
    resp = gmodel.generate_content(
        user_prompt,
        generation_config={"max_output_tokens": max_tokens},
    )
    return resp.text


def _keyword_overlap(text, candidate_policy, candidate_source_emails):
    """Very cheap heuristic used ONLY by the offline mock fallback (no API
    key) to pick among candidate policies, so the fix is visible even
    without calling a real LLM. Scores a candidate by how much its source
    example(s)' email text overlaps in content words with the new email --
    a rough stand-in for "does this candidate's original context resemble
    the new issue" without needing an API call."""
    text_words = set(w for w in re.findall(r"[a-z']+", text.lower()) if len(w) > 3)
    best = 0
    for src_email in candidate_source_emails:
        src_words = set(w for w in re.findall(r"[a-z']+", src_email.lower()) if len(w) > 3)
        overlap = len(text_words & src_words)
        best = max(best, overlap)
    return best


def mock_llm(incoming_email, subject, candidates, few_shot, customer_first_name="there"):
    """Deterministic stand-in used when no API key is configured, so the
    pipeline still runs end-to-end. Picks among candidate policies via a
    cheap keyword-overlap heuristic (rather than always taking candidate
    #1), then writes a templated reply grounded in the picked candidate.
    Not intended to match Claude's quality -- purely so graders without an
    API key can still exercise the full "LLM picks the right policy"
    behavior end-to-end."""
    full_text = subject + " " + incoming_email
    scored = []
    for c in candidates:
        source_emails = [ex["incoming_email"] for ex in few_shot if ex["id"] in c["source_ids"]]
        score = _keyword_overlap(full_text, c["policy"], source_emails)
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    picked = scored[0][1] if scored else {"policy": "", "source_ids": []}

    return (
        f"Hi {customer_first_name},\n\n"
        f"Thanks for writing in about \"{subject}\". Here's what applies to your situation: "
        f"{picked['policy']}\n\n"
        f"Could you share a bit more detail (order/ticket number, screenshots, or timestamps) so I can "
        f"confirm the specifics and get this fully sorted for you? I'll follow up as soon as I hear back.\n\n"
        f"Best,\nNimbus Cloud Support"
    ), picked


def _pick_engine():
    """Decide which generation engine to use. GENERATION_ENGINE env var
    forces a choice; otherwise auto-detect from whichever API key is set,
    checking Claude first, then Gemini, then falling back to mock."""
    forced = os.environ.get("GENERATION_ENGINE", "").strip().lower()
    if forced in ("claude", "gemini", "mock"):
        return forced
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    return "mock"


class ReplyGenerator:
    def __init__(self, dataset_path=None, use_mock=None, exclude_ids=None):
        self.retriever = EmailRetriever(dataset_path, exclude_ids=exclude_ids)
        if use_mock is True:
            self.engine_choice = "mock"
        elif use_mock is False:
            # caller explicitly wants a real LLM; respect auto-detection
            # between claude/gemini but never fall back to mock silently
            self.engine_choice = _pick_engine()
            if self.engine_choice == "mock":
                raise RuntimeError(
                    "use_mock=False but no ANTHROPIC_API_KEY or GEMINI_API_KEY is set."
                )
        else:
            self.engine_choice = _pick_engine()
        self.use_mock = self.engine_choice == "mock"

    def generate(self, incoming_email, subject="", customer_first_name="there", k=5):
        category, top = self.retriever.predict_category(incoming_email, subject, k=k)
        few_shot = top[:k]
        candidates = _dedupe_candidates(few_shot)

        if self.use_mock:
            reply, picked = mock_llm(incoming_email, subject, candidates, few_shot, customer_first_name)
            engine = "mock"
            # Mock reports the single candidate it heuristically picked, but
            # as a list for a consistent shape with the real-LLM path.
            policy_context_used = [picked["policy"]] if picked["policy"] else []
        else:
            user_prompt = build_prompt(incoming_email, subject, candidates, few_shot)
            try:
                if self.engine_choice == "claude":
                    reply = call_claude(SYSTEM_PROMPT, user_prompt)
                    engine = "claude-sonnet-4-6"
                else:  # gemini
                    reply = call_gemini(SYSTEM_PROMPT, user_prompt)
                    engine = "gemini-2.5-flash"
            except Exception as e:
                print(f"[warn] LLM call failed ({e}); falling back to mock.", file=sys.stderr)
                reply, picked = mock_llm(incoming_email, subject, candidates, few_shot, customer_first_name)
                engine = "mock-fallback"
            # For real-LLM calls we don't force a single "policy_context_used"
            # since the LLM may have combined candidates -- report all candidates
            # shown so a reviewer can audit what was available to it.
            policy_context_used = [c["policy"] for c in candidates]

        return {
            "predicted_category": category,
            "retrieved_examples": [ex["id"] for ex in few_shot],
            "candidate_policies_shown": [c["policy"] for c in candidates],
            "policy_context_used": policy_context_used,
            "engine": engine,
            "suggested_reply": reply,
        }


if __name__ == "__main__":
    gen = ReplyGenerator()
    sample_email = (
        "Subject: Can't export my tasks\n\n"
        "Hi, I've been trying to export my project tasks to CSV for the last hour and nothing downloads. "
        "This is blocking a report I owe my manager today.\n\n- Alex"
    )
    result = gen.generate(sample_email, subject="Can't export my tasks", customer_first_name="Alex")
    import json
    print(json.dumps(result, indent=2))
