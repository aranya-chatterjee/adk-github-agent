"""
Topic 1: Agent Primitive
Topic 2: Tools
Topic 4: Multi-Agent Systems
Topic 5: Workflow Runtime (LoopAgent)
Topic 7: Human-in-the-Loop
------------------------
This module defines the `root_agent` that `adk web` / `adk run` looks for.

Orchestration Mental Model
--------------------------
`root_agent` is a coordinator. It owns the triage *policy* (verify, retry,
escalate) and delegates the actual work to single-responsibility specialists.
It does not reproduce bugs, write fixes, or open PRs.

Why specialists are AgentTools, not sub_agents
----------------------------------------------
ADK offers two delegation mechanisms, and the difference is load-bearing here:

  * sub_agents  -> the LLM emits `transfer_to_agent`, which hands control away.
                   The callee answers and the invocation ENDS. The coordinator
                   does not get control back within the same turn.
  * AgentTool   -> the specialist runs as a nested invocation and RETURNS its
                   result to the caller, which keeps control.

The verify -> UNCERTAIN -> retry -> escalate policy below is a single-turn
control flow: root must inspect the verifier's verdict and then decide what to
do next. That is only possible if root keeps control, so the classifier,
verifier, and summarizer are exposed as AgentTools.

`batch_classify_loop` remains a genuine sub_agent, because LoopAgent is a
workflow agent whose children must be sub_agents, and because a batch run is a
fire-and-forget hand-off where transfer semantics are the right fit.

Loop Engineering Lens
---------------------
    find work  -> list_open_issues / fetch_github_issue
    act        -> the classification itself
    verify     -> classification_verifier (Topic 6, output_schema)
    remember   -> remember_classification / recall_classifications (Topic 3)
    exit       -> check_batch_complete sets actions.escalate to break the loop
    escalate   -> increment_retry_count + escalate_to_human (Topic 7)
"""

from google.adk import Agent
from google.adk.agents import LoopAgent
from google.adk.tools.agent_tool import AgentTool

# --- Topic 9: MCP integration (parked) -------------------------------------
# Kept intact for a future revisit. The GitHub MCP server currently crashes on
# Windows due to an asyncio event-loop/subprocess issue, so it is deliberately
# not constructed and not attached to any agent's tools list.
#
# Note the second latent bug preserved here for the record: os.environ[...]
# raises KeyError at import time when GITHUB_TOKEN is unset. Use os.environ.get
# with an explicit guard when you re-enable this.
#
# import os
# from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset
# from google.adk.tools.mcp_tool.mcp_session_manager import (
#     StreamableHTTPServerParams,
# )
#
# github_mcp = MCPToolset(
#     connection_params=StreamableHTTPServerParams(
#         url="https://api.githubcopilot.com/mcp/",
#         headers={"Authorization": f"Bearer {os.environ.get('GITHUB_TOKEN', '')}"},
#     ),
# )
# ---------------------------------------------------------------------------

from .config import groq_model
from .summarizer_agent import summarizer_agent
from .tools import (
    check_batch_complete,
    escalate_to_human,
    fetch_github_issue,
    increment_retry_count,
    list_open_issues,
    recall_classifications,
    remember_classification,
)
from .verifier_agent import verifier_agent

# NOTE: If you ran optimize.py (see /optimize/optimize.py) and got a GEPA-evolved
# instruction back, paste it here instead of the hand-written one below.
# Make sure the model you optimized GEPA against matches config.GROQ_MODEL_NAME --
# GEPA-tuned prompts are model-specific.
CLASSIFIER_INSTRUCTION = """You are a triage assistant for open-source GitHub repositories.

You classify ONE issue at a time.

Steps:
1. Call recall_classifications to check whether this issue was already
   classified in this session. If it was, return the stored label and stop.
2. Call fetch_github_issue to get the title and body.
3. Classify it as exactly one of: BUG, FEATURE, DOCS, QUESTION.
4. Call remember_classification to store the result.

Rules:
- Your final answer must be ONLY the label: BUG, FEATURE, DOCS, or QUESTION.
  No preamble, no explanation, no punctuation.
- If a tool call returns an 'error' key, do not guess. Report the error text
  instead of fabricating a classification.
"""

# Topic 4 specialist #1, reached by root via AgentTool.
# disallow_transfer_* forces ADK's SingleFlow: this agent gets no
# transfer_to_agent tool and can only answer, which is what we want from
# something invoked as a function.
classifier_agent = Agent(
    name="issue_classifier",
    model=groq_model(),
    instruction=CLASSIFIER_INSTRUCTION,
    tools=[
        fetch_github_issue,
        remember_classification,
        recall_classifications,
        # NOTE: list_open_issues is deliberately absent. This agent classifies
        # exactly ONE issue and its instruction never lists a repo; carrying
        # the tool only added a schema the model re-reads on every call.
        # The batch worker below has its own copy, which is where listing
        # actually belongs.
        # github_mcp,  # parked -- see the MCP note at the top of this file
    ],
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
)

BATCH_WORKER_INSTRUCTION = """You are a batch triage worker running inside a loop.

You are re-invoked repeatedly. On EACH invocation you handle exactly ONE issue.

Steps for a single invocation:
1. Call list_open_issues for the target repo to see the full batch.
2. Call recall_classifications to see what is already done.
3. Pick the FIRST issue from the list that is not yet in the recalled results.
   - If every issue is already classified, do not classify anything.
4. If you picked one: call fetch_github_issue, classify it as exactly one of
   BUG, FEATURE, DOCS, QUESTION, then call remember_classification.
5. ALWAYS finish by calling check_batch_complete, passing the total number of
   issues returned by list_open_issues as total_issues. This is what stops the
   loop -- if you skip it the loop runs until max_iterations.

Report one line for the issue you handled:
"#<issue_number>: <TITLE> -> <LABEL>"
If there was nothing left to do, say "batch complete".

If a tool returns an 'error' key, report it plainly and still call
check_batch_complete so the loop can terminate.
"""

# A SEPARATE instance from classifier_agent. An ADK agent may have only one
# parent, so the same object cannot be both an AgentTool target for root and a
# sub_agent of the loop. It also needs different instructions: one-issue-per
# -invocation semantics are what make the LoopAgent meaningful.
batch_classifier_agent = Agent(
    name="batch_issue_classifier",
    model=groq_model(),
    instruction=BATCH_WORKER_INSTRUCTION,
    tools=[
        list_open_issues,
        fetch_github_issue,
        remember_classification,
        recall_classifications,
        check_batch_complete,
    ],
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
)

# Topic 5: Workflow Runtime. Runs the worker up to 20 times; the worker breaks
# out early via check_batch_complete -> tool_context.actions.escalate = True.
batch_classify_loop = LoopAgent(
    name="batch_classify_loop",
    sub_agents=[batch_classifier_agent],
    max_iterations=20,
)

ROOT_INSTRUCTION = """You coordinate GitHub issue triage by delegating to specialists.

You have three specialist tools:
- issue_classifier: classifies ONE issue, returns a single label.
- classification_verifier: quality-checks a label, returns CONFIRMED or UNCERTAIN.
- issue_summarizer: writes a short prose summary of one issue.

SINGLE ISSUE workflow:
1. Call issue_classifier for the issue.
2. Call classification_verifier with the issue number, repo, and the label you
   got back, and ask it to verify.
3. If the verdict is CONFIRMED: call remember_classification, then report the
   final label to the user.
4. If the verdict is UNCERTAIN: call increment_retry_count for that issue.
   - If the returned retry_count is 1, call issue_classifier once more, then
     re-verify with classification_verifier.
   - If the verdict is still UNCERTAIN and retry_count is 2 or higher, call
     escalate_to_human with the verifier's reason. Then ASK THE USER DIRECTLY
     which label is correct and STOP. Do not guess a label yourself.
   - When the user replies with a label, call remember_classification with it
     and confirm.

BATCH workflow:
If the user asks to classify multiple issues or all open issues in a repo,
transfer to batch_classify_loop.

SUMMARY requests:
Use issue_summarizer for prose summaries of a specific issue. Use
recall_classifications to report on session progress so far.

If both classification and a summary are requested, classify first (with the
full verify/retry/escalate flow above), then summarize.
"""

root_agent = Agent(
    name="triage_orchestrator",
    model=groq_model(),
    instruction=ROOT_INSTRUCTION,
    tools=[
        AgentTool(agent=classifier_agent),
        AgentTool(agent=verifier_agent),
        AgentTool(agent=summarizer_agent),
        remember_classification,
        recall_classifications,
        increment_retry_count,
        escalate_to_human,
    ],
    sub_agents=[batch_classify_loop],
)
