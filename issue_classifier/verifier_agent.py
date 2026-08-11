"""
Topic 6: Task API -- structured verification, catches semantic-level failures.
"""

from typing import Literal

from google.adk import Agent
from pydantic import BaseModel

from .config import groq_fast_model


class ClassificationVerdict(BaseModel):
    verdict: Literal["CONFIRMED", "UNCERTAIN"]
    reason: str


VERIFIER_INSTRUCTION = """You are a quality-check reviewer for GitHub issue
classifications.

You will be given an issue's title, body, and an assigned label
(BUG, FEATURE, DOCS, or QUESTION). Verify whether the label is well-supported
by the content.

Return CONFIRMED with a brief reason if you agree with high confidence.
Return UNCERTAIN with a reason explaining the ambiguity if:
- the issue mixes multiple concerns (e.g. reports a bug AND requests a feature)
- the evidence for the assigned label is weak or the wording is ambiguous
- you would have picked a different label yourself

Be a skeptical reviewer, not a rubber stamp.
"""

# output_schema forces the verdict into the ClassificationVerdict shape, so the
# coordinator branches on a typed field instead of parsing prose.
# disallow_transfer_* keeps this on SingleFlow -- an agent that must emit strict
# JSON should not also be offered a transfer_to_agent tool.
verifier_agent = Agent(
    name="classification_verifier",
    model=groq_fast_model(),
    instruction=VERIFIER_INSTRUCTION,
    output_schema=ClassificationVerdict,
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
)