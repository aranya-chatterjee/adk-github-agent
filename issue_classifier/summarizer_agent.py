"""
Topic 4: Multi-Agent Systems -- Specialist Agent #2
Single responsibility: summarize a GitHub issue for a triage report.
"""

from google.adk import Agent

from .config import groq_fast_model
from .tools import fetch_github_issue

INSTRUCTION = """You summarize GitHub issues for a triage report.

Given a repo and issue number, call fetch_github_issue, then write a
2-3 sentence summary covering: what the reporter is experiencing/requesting,
and any technical detail that would matter (error messages, affected
component, repro steps if mentioned).

If fetch_github_issue returns an 'error' key, report the error plainly --
do not fabricate a summary from a title alone.
"""

# Invoked by root via AgentTool, so it never needs to transfer control.
summarizer_agent = Agent(
    name="issue_summarizer",
    model=groq_fast_model(),
    instruction=INSTRUCTION,
    tools=[fetch_github_issue],
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
)