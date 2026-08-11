"""
DSPy + GEPA -> ADK Bridge
-------------------------
Run this standalone (independent of the ADK agent) to evolve an optimized
instruction string using GEPA, then paste the result into
issue_classifier/agent.py's CLASSIFIER_INSTRUCTION constant.

IMPORTANT: Configure dspy.LM to the SAME model the ADK agents use. That model
is defined once in issue_classifier/config.py (GROQ_MODEL_NAME) and imported
below, so the two cannot drift apart. GEPA-optimized instructions are
model-specific -- re-run this if you change the ADK agent's model.

Usage (Windows PowerShell, from the repo root):
    python optimize/optimize.py

Reads GROQ_API_KEY from .env.
"""

import os
import random
import sys

import dspy
from dotenv import load_dotenv
from dspy.teleprompt import GEPA
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

load_dotenv()

# Import the model name from the agent package so optimization always targets
# the model the agents actually run on.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from issue_classifier.config import GROQ_MODEL_NAME  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Signature -- the declarative I/O contract (Topic: DSPy cheat sheet Sec 2)
# ---------------------------------------------------------------------------
class ClassifyIssue(dspy.Signature):
    """Classify a GitHub issue into one of: BUG, FEATURE, DOCS, QUESTION."""
    title: str = dspy.InputField()
    body: str = dspy.InputField()
    label: str = dspy.OutputField(desc="one of BUG, FEATURE, DOCS, QUESTION")


class IssueClassifier(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(ClassifyIssue)

    def forward(self, title, body):
        return self.classify(title=title, body=body)


# ---------------------------------------------------------------------------
# 2. Training data -- REPLACE with real issues from GEPA / cognee / hermes-agent
#    (this is exactly where your resume-metric numbers come from later)
# ---------------------------------------------------------------------------
RAW_EXAMPLES = [
    ("App crashes on login", "Getting a 500 error when POSTing to /auth/login. Stack trace attached.", "BUG"),
    ("Add dark mode support", "Would love a toggle for dark mode in settings.", "FEATURE"),
    ("README missing setup steps", "The README doesn't explain how to set required env vars.", "DOCS"),
    ("How do I configure a custom LM provider?", "Trying to use a local model, docs don't show how.", "QUESTION"),
    ("Memory leak in long-running sessions", "After ~2 hours the process OOMs. Repro script attached.", "BUG"),
    ("Support batch classification endpoint", "Currently only single-item classify() exists.", "FEATURE"),
    ("Typo in installation guide", "pip install command has a typo in step 3.", "DOCS"),
    ("Is GEPA compatible with async modules?", "Not clear from the docs whether this is supported.", "QUESTION"),
    ("Race condition in session state writer", "Concurrent writes corrupt session JSON intermittently.", "BUG"),
    ("Allow custom metric functions in GEPA.compile", "Right now metric signature is rigid.", "FEATURE"),
    # Add 10-15 more real examples from your own repos here for a credible N.
]

def build_examples():
    examples = [
        dspy.Example(title=t, body=b, label=l).with_inputs("title", "body")
        for t, b, l in RAW_EXAMPLES
    ]
    random.seed(42)
    random.shuffle(examples)
    split = int(0.8 * len(examples))
    return examples[:split], examples[split:]  # train, dev


# ---------------------------------------------------------------------------
# 3. Metric -- how GEPA scores each candidate instruction
# ---------------------------------------------------------------------------
def accuracy_metric(
    example,
    prediction,
    trace=None,
    pred_name=None,
    pred_trace=None,
    program_trace=None,
):
    """Scores one prediction, and explains itself when GEPA asks.

    GEPA invokes the metric with up to six arguments (see GEPAFeedbackMetric),
    so a plain 3-arg metric raises TypeError. The extra parameters are optional
    here, which keeps this callable as an ordinary 2-arg metric for the
    baseline comparison below.

    When GEPA is requesting feedback (pred_name is set) we return
    ScoreWithFeedback: the textual feedback is what GEPA reflects on to propose
    a better instruction, so a bare float wastes most of the algorithm.
    """
    expected = example.label.strip().upper()
    got = (prediction.label or "").strip().upper()
    score = 1.0 if expected == got else 0.0

    if pred_name is None:
        return score

    feedback = (
        f"Correct: predicted {got}."
        if score
        else (
            f"Incorrect: predicted {got} but the correct label is {expected}. "
            f"Issue title: {example.title!r}. Body: {example.body!r}. "
            f"Explain what in this text distinguishes {expected} from {got}."
        )
    )
    return ScoreWithFeedback(score=score, feedback=feedback)


def main():
    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set. Add it to .env first.")

    # Same model the ADK agents run on -- imported, not hard-coded.
    lm = dspy.LM(GROQ_MODEL_NAME)
    dspy.configure(lm=lm)

    train_data, dev_data = build_examples()
    print(f"Train: {len(train_data)} examples | Dev: {len(dev_data)} examples")

    # dspy 3.x requires an explicit reflection_lm -- the model GEPA uses to
    # critique failures and propose new instructions. Omitting it raises
    # "GEPA requires a reflection language model". A higher temperature and a
    # generous max_tokens are recommended for the reflection step.
    gepa_optimizer = GEPA(
        metric=accuracy_metric,
        auto="light",
        reflection_lm=dspy.LM(GROQ_MODEL_NAME, temperature=1.0, max_tokens=8000),
    )

    optimized = gepa_optimizer.compile(
        student=IssueClassifier(),
        trainset=train_data,
        valset=dev_data,
    )

    # Quick baseline vs optimized comparison on dev set
    baseline = IssueClassifier()
    baseline_correct = int(
        sum(
            accuracy_metric(ex, baseline(title=ex.title, body=ex.body))
            for ex in dev_data
        )
    )
    optimized_correct = int(
        sum(
            accuracy_metric(ex, optimized(title=ex.title, body=ex.body))
            for ex in dev_data
        )
    )
    n = len(dev_data)
    print(f"\nBaseline accuracy on dev set:  {baseline_correct}/{n} ({100*baseline_correct/n:.1f}%)")
    print(f"Optimized accuracy on dev set: {optimized_correct}/{n} ({100*optimized_correct/n:.1f}%)")

    optimized_prompt = optimized.classify.signature.instructions
    print("\n" + "=" * 70)
    print("GEPA-OPTIMIZED INSTRUCTION")
    print("(paste into CLASSIFIER_INSTRUCTION in issue_classifier/agent.py):")
    print("=" * 70)
    print(optimized_prompt)


if __name__ == "__main__":
    main()
