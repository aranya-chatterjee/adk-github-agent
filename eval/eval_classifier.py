"""
Evaluation harness -- run the classifier against a labeled set of real issues
and compute:
    - classification accuracy
    - tool-call success rate

Why this targets classifier_agent and not root_agent
----------------------------------------------------
classifier_agent is contractually required to answer with a bare label
(BUG / FEATURE / DOCS / QUESTION), so an exact string comparison is meaningful.
root_agent is a coordinator that replies in prose ("I classified #10 as a
QUESTION, and the verifier confirmed..."), so comparing its output to a bare
label would report ~0% accuracy no matter how correct it was. Evaluating the
classifier in isolation keeps the metric attributable to classification
quality rather than to orchestration phrasing.

Usage (Windows PowerShell, from the repo root):
    python eval/eval_classifier.py

Reads GROQ_API_KEY (and optionally GITHUB_TOKEN) from .env.
"""

import asyncio
import os
import re
import sys

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from google.adk import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402

from issue_classifier.agent import classifier_agent  # noqa: E402

APP_NAME = "eval"
USER_ID = "eval_user"
VALID_LABELS = ("BUG", "FEATURE", "DOCS", "QUESTION")

# Labeled issues ground-truth eval set.
# Replace/extend with real issues you have verified by hand -- the credibility
# of any number you quote from this harness depends entirely on this list.
LABELED_ISSUES = [
    ("stanfordnlp/dspy", 10, "QUESTION"),
    ("stanfordnlp/dspy", 50, "FEATURE"),
]


def extract_label(text: str) -> str:
    """Pulls a label out of the model's reply.

    The classifier is instructed to return a bare label, but models
    occasionally wrap it ("Label: BUG."). Matching on a word boundary keeps a
    stray wrapper from being scored as a miss, without being loose enough to
    turn a genuinely wrong answer into a pass.
    """
    upper = text.upper()
    for label in VALID_LABELS:
        if re.search(rf"\b{label}\b", upper):
            return label
    return upper.strip()


async def classify_one(
    runner: Runner,
    session_id: str,
    repo: str,
    issue_number: int,
    max_retries: int = 3,
) -> str:
    prompt = f"Classify issue #{issue_number} in {repo}"
    new_msg = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])

    for attempt in range(max_retries):
        try:
            final_text = ""
            async for event in runner.run_async(
                user_id=USER_ID,
                session_id=session_id,
                new_message=new_msg,
            ):
                if event.is_final_response() and event.content and event.content.parts:
                    final_text = (event.content.parts[0].text or "").strip()
            return final_text
        except Exception as e:
            is_rate_limit = "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e)
            if is_rate_limit and attempt < max_retries - 1:
                wait_time = 30
                print(
                    f"[RATE LIMIT] Groq limit hit. Retrying in {wait_time}s "
                    f"(attempt {attempt + 1}/{max_retries})..."
                )
                await asyncio.sleep(wait_time)
            else:
                raise
    return "ERROR: exceeded max retries"


async def main():
    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set. Add it to .env first.")

    if not LABELED_ISSUES:
        print(
            "LABELED_ISSUES is empty. Add real (repo, issue_number, "
            "expected_label) tuples before running eval."
        )
        return

    session_service = InMemorySessionService()
    runner = Runner(
        app_name=APP_NAME, agent=classifier_agent, session_service=session_service
    )

    correct = 0
    tool_errors = 0
    total = len(LABELED_ISSUES)

    for idx, (repo, issue_number, expected) in enumerate(LABELED_ISSUES):
        if idx > 0:
            # Light pacing so a long eval set does not trip Groq's rate limit.
            await asyncio.sleep(3)

        # A fresh session per issue: session state carries the
        # "already classified" short-circuit, which would otherwise let issue
        # N-1's result satisfy issue N.
        session = await session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID
        )
        result = await classify_one(runner, session.id, repo, issue_number)

        predicted = extract_label(result)

        if predicted not in VALID_LABELS:
            tool_errors += 1
            print(f"[TOOL ERROR] {repo}#{issue_number}: {result[:200]}")
            continue

        is_correct = predicted == expected.upper()
        correct += int(is_correct)
        status = "PASS" if is_correct else "FAIL"
        print(
            f"[{status}] {repo}#{issue_number}: "
            f"predicted={predicted}, expected={expected.upper()}"
        )

    print("\n" + "=" * 50)
    print(f"Classification accuracy: {correct}/{total} ({100 * correct / total:.1f}%)")
    print(
        f"Tool-call success rate:  {total - tool_errors}/{total} "
        f"({100 * (total - tool_errors) / total:.1f}%)"
    )
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(main())
