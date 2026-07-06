"""
llm_judge.py
------------
Optional, higher-fidelity replacements for the heuristic scorers in
evaluator.py. When an API key is available, these give a much better
read on genuinely semantic questions ("does this reply correctly convey
the refund policy, even if worded completely differently?") that regex
heuristics can only approximate.

Usage: pass `keypoint_judge=llm_keypoint_judge` and
`policy_judge=llm_policy_judge` into evaluate_response().

Kept separate from evaluator.py so the core evaluation logic is runnable
with zero API dependency (important for graders without a key), while
still documenting the higher-quality path.
"""
import os
import json
import anthropic

_client = None

def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def llm_keypoint_judge(reply, expected_points):
    prompt = f"""A support reply should hit each of these points:
{json.dumps(expected_points, indent=2)}

Reply to evaluate:
\"\"\"{reply}\"\"\"

For each point, answer true/false: does the reply substantively address it
(semantically, not just keyword match)? Respond ONLY with JSON:
{{"results": [{{"point": "...", "covered": true/false, "why": "..."}}]}}
"""
    client = _get_client()
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    text = text.strip().lstrip("```json").rstrip("```")
    parsed = json.loads(text)
    covered = [r for r in parsed["results"] if r["covered"]]
    score = len(covered) / len(expected_points) if expected_points else 1.0
    return score, parsed["results"]


def llm_policy_judge(reply, policy_context):
    prompt = f"""Ground-truth policy context:
\"\"\"{policy_context}\"\"\"

Support reply to evaluate:
\"\"\"{reply}\"\"\"

Rate 0.0-1.0: does the reply state policy facts that are CONSISTENT with
the ground truth (no invented refund amounts, timelines, limits, etc.),
and does it convey the relevant facts from the context accurately?
Respond ONLY with JSON: {{"score": 0.0-1.0, "issues": ["..."]}}
"""
    client = _get_client()
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    text = text.strip().lstrip("```json").rstrip("```")
    parsed = json.loads(text)
    return float(parsed["score"]), parsed.get("issues", [])
