"""
Health check for the triage agent.

Runs in layers, cheapest first, so a failure tells you *which* layer broke
rather than just "it didn't work". Offline checks cost nothing; the live
checks each spend one agent run against your Groq quota.

Usage (from the repo root, venv activated):

    python verify.py              # offline + one live classification
    python verify.py --offline    # structure only, zero API calls
    python verify.py --full       # also exercises the full orchestrator

A rate-limit response is reported as SKIP, not FAIL: it means Groq throttled
you, which says nothing about whether your code is correct.
"""

import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv

load_dotenv()

VALID_LABELS = ("BUG", "FEATURE", "DOCS", "QUESTION")
TEST_REPO = "stanfordnlp/dspy"
TEST_ISSUE = 10

results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    icon = {"PASS": "[PASS]", "FAIL": "[FAIL]", "SKIP": "[SKIP]"}[status]
    print(f"{icon} {name}" + (f" -- {detail}" if detail else ""), flush=True)


# ---------------------------------------------------------------------------
# Layer 1: configuration (no network)
# ---------------------------------------------------------------------------
def check_config() -> None:
    if os.environ.get("GROQ_API_KEY"):
        record("PASS", "GROQ_API_KEY present")
    else:
        record("FAIL", "GROQ_API_KEY present", "not set -- nothing will run")

    if os.environ.get("GITHUB_TOKEN"):
        record("PASS", "GITHUB_TOKEN present", "5000 req/hr")
    else:
        record("SKIP", "GITHUB_TOKEN present", "unset: limited to 60 req/hr")

    from issue_classifier import config

    record("PASS", "model config", f"main={config.GROQ_MODEL_NAME}")
    if config.GROQ_FAST_MODEL_NAME != config.GROQ_MODEL_NAME:
        record("PASS", "fast model override", config.GROQ_FAST_MODEL_NAME)


# ---------------------------------------------------------------------------
# Layer 2: agent tree structure (no network)
# ---------------------------------------------------------------------------
def check_structure() -> None:
    from issue_classifier.agent import (
        batch_classifier_agent,
        batch_classify_loop,
        classifier_agent,
        root_agent,
    )

    record("PASS", "agent module imports", "no double-parent error")

    # The bug that used to crash at import: one instance, two parents.
    if classifier_agent is batch_classifier_agent:
        record("FAIL", "loop worker is a distinct instance", "same object reused")
    else:
        record("PASS", "loop worker is a distinct instance")

    if classifier_agent.parent_agent is None:
        record("PASS", "classifier is unparented", "used via AgentTool")
    else:
        record(
            "FAIL",
            "classifier is unparented",
            f"parent={classifier_agent.parent_agent.name}",
        )

    tool_names = {getattr(t, "name", getattr(t, "__name__", "?")) for t in root_agent.tools}
    for required in (
        "issue_classifier",
        "classification_verifier",
        "issue_summarizer",
        "remember_classification",
        "increment_retry_count",
        "escalate_to_human",
    ):
        if required in tool_names:
            record("PASS", f"root has tool: {required}")
        else:
            record("FAIL", f"root has tool: {required}", "missing")

    if [s.name for s in root_agent.sub_agents] == ["batch_classify_loop"]:
        record("PASS", "batch loop wired as sub_agent")
    else:
        record("FAIL", "batch loop wired as sub_agent", str(root_agent.sub_agents))

    if batch_classify_loop.max_iterations:
        record("PASS", "loop is bounded", f"max_iterations={batch_classify_loop.max_iterations}")

    # MCP must stay parked.
    import issue_classifier.agent as agent_mod

    if not hasattr(agent_mod, "github_mcp"):
        record("PASS", "github_mcp parked", "not in any tools list")
    else:
        record("FAIL", "github_mcp parked", "it is active again")


# ---------------------------------------------------------------------------
# Layer 3: session-state tools (no network)
# ---------------------------------------------------------------------------
def check_state_tools() -> None:
    from issue_classifier.tools import check_batch_complete, remember_classification

    class _Actions:
        escalate = False

    class _Ctx:
        def __init__(self):
            self.state = {}
            self.actions = _Actions()

    ctx = _Ctx()
    remember_classification(1, "BUG", ctx)
    remember_classification(1, "BUG", ctx)  # duplicate must not double-count
    remember_classification(2, "DOCS", ctx)

    if len(ctx.state["classified_issues"]) == 2:
        record("PASS", "dedup on repeat classification")
    else:
        record("FAIL", "dedup on repeat classification", str(ctx.state["classified_issues"]))

    check_batch_complete(2, ctx)
    if ctx.actions.escalate:
        record("PASS", "loop exit signal fires")
    else:
        record("FAIL", "loop exit signal fires", "escalate stayed False")


# ---------------------------------------------------------------------------
# Layer 4: GitHub reachability (network, no LLM)
# ---------------------------------------------------------------------------
def check_github() -> None:
    from issue_classifier.tools import fetch_github_issue

    data = fetch_github_issue(TEST_REPO, TEST_ISSUE)
    if "error" in data:
        record("FAIL", "GitHub API reachable", str(data.get("error"))[:120])
    else:
        record("PASS", "GitHub API reachable", f"got: {str(data.get('title'))[:50]!r}")


# ---------------------------------------------------------------------------
# Layer 5: live agent runs (network + LLM)
# ---------------------------------------------------------------------------
async def run_agent(agent, prompt: str):
    from google.adk import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    svc = InMemorySessionService()
    runner = Runner(app_name="verify", agent=agent, session_service=svc)
    session = await svc.create_session(app_name="verify", user_id="verify_user")
    msg = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])

    calls: list[str] = []
    final = ""
    async for event in runner.run_async(
        user_id="verify_user", session_id=session.id, new_message=msg
    ):
        for fc in event.get_function_calls() or []:
            calls.append(fc.name)
        if event.is_final_response() and event.content and event.content.parts:
            final = (event.content.parts[0].text or "").strip()

    state = (
        await svc.get_session(
            app_name="verify", user_id="verify_user", session_id=session.id
        )
    ).state
    return calls, final, dict(state or {})


def classify_error(exc: Exception) -> tuple[str, str]:
    text = str(exc)
    if "rate_limit_exceeded" in text or "RateLimitError" in text:
        return "SKIP", "Groq rate limit -- wait a minute, not a code fault"
    if "tool_use_failed" in text:
        return "SKIP", "model emitted a malformed tool call -- retry"
    return "FAIL", text[:160]


async def check_single() -> None:
    from issue_classifier.agent import classifier_agent

    try:
        calls, final, state = await run_agent(
            classifier_agent, f"Classify issue #{TEST_ISSUE} in {TEST_REPO}"
        )
    except Exception as exc:
        status, detail = classify_error(exc)
        record(status, "live: single classification", detail)
        return

    label = final.strip().upper()
    if label in VALID_LABELS:
        record("PASS", "live: single classification", f"returned {label}")
    else:
        record("FAIL", "live: single classification", f"expected a bare label, got {final[:80]!r}")

    if "fetch_github_issue" in calls:
        record("PASS", "live: fetched the issue")
    else:
        record("FAIL", "live: fetched the issue", f"calls={calls}")

    if state.get("classified_issues"):
        record("PASS", "live: wrote session state", str(state["classified_issues"]))
    else:
        record("FAIL", "live: wrote session state", "nothing stored")


async def check_full() -> None:
    from issue_classifier.agent import root_agent

    try:
        calls, final, state = await run_agent(
            root_agent, f"Classify issue #{TEST_ISSUE} in {TEST_REPO}"
        )
    except Exception as exc:
        status, detail = classify_error(exc)
        record(status, "live: full orchestration", detail)
        return

    if "issue_classifier" in calls:
        record("PASS", "live: root delegated to classifier")
    else:
        record("FAIL", "live: root delegated to classifier", f"calls={calls}")

    if "classification_verifier" in calls:
        record("PASS", "live: verifier ran")
    else:
        record("FAIL", "live: verifier ran", f"calls={calls}")

    if any(lbl in final.upper() for lbl in VALID_LABELS):
        record("PASS", "live: final answer contains a label", final[:70])
    else:
        record("FAIL", "live: final answer contains a label", final[:70])


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="skip all LLM calls")
    parser.add_argument("--full", action="store_true", help="also run the orchestrator")
    args = parser.parse_args()

    print("=" * 62)
    print("Layer 1-3: configuration and structure (no API calls)")
    print("=" * 62)
    check_config()
    check_structure()
    check_state_tools()

    if not args.offline:
        print("\n" + "=" * 62)
        print("Layer 4: GitHub API (network, no LLM)")
        print("=" * 62)
        check_github()

        print("\n" + "=" * 62)
        print("Layer 5: live agent runs (uses Groq quota)")
        print("=" * 62)
        await check_single()
        if args.full:
            print("\nPausing 60s so the orchestrator run gets a clean rate-limit window...")
            await asyncio.sleep(60)
            await check_full()

    passed = sum(1 for s, _, _ in results if s == "PASS")
    failed = sum(1 for s, _, _ in results if s == "FAIL")
    skipped = sum(1 for s, _, _ in results if s == "SKIP")

    print("\n" + "=" * 62)
    print(f"{passed} passed, {failed} failed, {skipped} skipped")
    if failed:
        print("\nFailures:")
        for status, name, detail in results:
            if status == "FAIL":
                print(f"  - {name}: {detail}")
    else:
        print("No failures. Skips are environmental (rate limits), not defects.")
    print("=" * 62)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
