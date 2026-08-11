"""
Topic 2: Tools
--------------
Function tools that give the agent the ability to reach out to GitHub's REST API.
Docstrings here are NOT decoration -- ADK parses them to build the tool schema
the model sees. Keep them precise, like an OpenAPI spec.
"""

import os
from typing import Optional

import requests

from google.adk.tools import ToolContext

GITHUB_API_BASE = "https://api.github.com"


def _as_int(value, field: str) -> int:
    """Coerces a tool argument to int, tolerating a quoted number.

    Why these tools take str instead of int: Groq validates tool arguments
    against the declared schema *server-side* and rejects the call before it
    reaches Python. Llama models routinely emit {"issue_number": "1234"} --
    a quoted number -- which a declared `int` rejects with
    "expected integer, but got string", losing the whole turn. Declaring the
    parameter as a string and narrowing it here accepts both forms.

    Raises ValueError with a message aimed at the model, so a genuinely
    non-numeric argument still produces a usable error instead of a crash.
    """
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number, got a boolean")
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a whole number, got {value!r}")


def _auth_headers() -> dict:
    """Builds auth headers using GITHUB_TOKEN if present (raises rate limits)."""
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_github_issue(repo: str, issue_number: str) -> dict:
    """Fetches a single GitHub issue's title, body, and labels.

    Args:
        repo: repository in 'owner/name' format, e.g. 'stanfordnlp/dspy'
        issue_number: the issue number to fetch, e.g. '1234'

    Returns:
        A dict with keys: title, body, labels, number, url. On failure,
        returns a dict with an 'error' key describing what went wrong,
        so the calling agent gets a structured signal instead of a crash.
    """
    try:
        issue_number = _as_int(issue_number, "issue_number")
    except ValueError as e:
        return {"error": str(e)}

    url = f"{GITHUB_API_BASE}/repos/{repo}/issues/{issue_number}"
    try:
        resp = requests.get(url, headers=_auth_headers(), timeout=15)
        resp.raise_for_status()
    except requests.exceptions.HTTPError as e:
        return {"error": f"HTTP {resp.status_code}: could not fetch issue #{issue_number} from {repo}", "detail": str(e)}
    except requests.exceptions.RequestException as e:
        return {"error": f"Network error fetching issue #{issue_number} from {repo}", "detail": str(e)}

    data = resp.json()
    return {
        "number": data.get("number"),
        "title": data.get("title"),
        "body": (data.get("body") or "")[:3000],  # cap length to protect context window
        "labels": [l["name"] for l in data.get("labels", [])],
        "url": data.get("html_url"),
    }


def list_open_issues(
    repo: str, label: Optional[str] = None, max_results: str = "10"
) -> list[dict]:
    """Lists open GitHub issues for a repo, optionally filtered by label.

    Args:
        repo: repository in 'owner/name' format, e.g. 'stanfordnlp/dspy'
        label: optional label to filter by (e.g. 'bug'). Omit to list all open issues.
        max_results: maximum number of issues to return (default 10, keeps context small)

    Returns:
        A list of dicts, each with 'number' and 'title'. Returns a single-item
        list with an 'error' key on failure.
    """
    try:
        max_results = _as_int(max_results, "max_results")
    except ValueError as e:
        return [{"error": str(e)}]

    params = {"state": "open", "per_page": min(max_results, 30)}
    if label:
        params["labels"] = label

    url = f"{GITHUB_API_BASE}/repos/{repo}/issues"
    try:
        resp = requests.get(url, headers=_auth_headers(), params=params, timeout=15)
        resp.raise_for_status()
    except requests.exceptions.HTTPError as e:
        return [{"error": f"HTTP {resp.status_code}: could not list issues for {repo}", "detail": str(e)}]
    except requests.exceptions.RequestException as e:
        return [{"error": f"Network error listing issues for {repo}", "detail": str(e)}]

    issues = resp.json()
    # GitHub's issues endpoint also returns PRs -- filter those out.
    return [
        {"number": i["number"], "title": i["title"]}
        for i in issues
        if "pull_request" not in i
    ][:max_results]


def remember_classification(
    issue_number: str, label: str, tool_context: ToolContext
) -> dict:
    """Stores a classification result in session state so it isn't repeated
    or lost across turns.

    Calling this twice for the same issue updates the existing entry rather
    than adding a second one. That matters for two reasons: the orchestrator
    and the classifier it delegates to may both record the same result, and
    check_batch_complete counts entries to decide when the batch is finished --
    duplicates would make it exit before every distinct issue was handled.

    Args:
        issue_number: the GitHub issue number that was classified, e.g. '1234'
        label: the assigned label (BUG, FEATURE, DOCS, QUESTION)
    """
    try:
        issue_number = _as_int(issue_number, "issue_number")
    except ValueError as e:
        return {"error": str(e)}

    history = tool_context.state.get("classified_issues", [])

    updated = False
    for entry in history:
        if entry.get("issue_number") == issue_number:
            entry["label"] = label
            updated = True
            break
    if not updated:
        history.append({"issue_number": issue_number, "label": label})

    tool_context.state["classified_issues"] = history
    return {
        "stored": True,
        "updated_existing": updated,
        "total_remembered": len(history),
    }


def recall_classifications(tool_context: ToolContext) -> dict:
    """Returns everything classified so far in this session, so the agent
    can avoid re-classifying the same issue and can summarize progress.
    """
    history = tool_context.state.get("classified_issues", [])
    return {"classified_issues": history, "count": len(history)}


def check_batch_complete(total_issues: str, tool_context: ToolContext) -> dict:
    """Checks whether all issues in the current batch have been classified.
    If complete, signals the surrounding LoopAgent to exit early instead of
    running until max_iterations.

    Args:
        total_issues: total number of issues expected in this batch, e.g. '5'
            (get this from list_open_issues' result length)
    """
    try:
        total_issues = _as_int(total_issues, "total_issues")
    except ValueError as e:
        return {"error": str(e)}

    history = tool_context.state.get("classified_issues", [])
    done = len(history) >= total_issues
    if done:
        tool_context.actions.escalate = True
    return {
        "done": done,
        "classified_so_far": len(history),
        "total_expected": total_issues,
    }


def increment_retry_count(issue_number: str, tool_context: ToolContext) -> dict:
    """Increments and returns the retry count for a specific issue's
    classification attempts. Used to enforce a bounded retry limit before
    escalating to a human, instead of retrying indefinitely.

    Args:
        issue_number: the GitHub issue number being retried, e.g. '1234'
    """
    try:
        issue_number = _as_int(issue_number, "issue_number")
    except ValueError as e:
        return {"error": str(e)}

    counts = tool_context.state.get("retry_counts", {})
    key = str(issue_number)
    counts[key] = counts.get(key, 0) + 1
    tool_context.state["retry_counts"] = counts
    return {"issue_number": issue_number, "retry_count": counts[key]}


def escalate_to_human(
    issue_number: str, reason: str, tool_context: ToolContext
) -> dict:
    """Escalates an issue to human review after verification remains
    UNCERTAIN past the retry limit. Records it in session state instead of
    silently guessing a label or looping indefinitely.

    Args:
        issue_number: the GitHub issue number needing human review, e.g. '1234'
        reason: why automated classification could not resolve confidently
    """
    try:
        issue_number = _as_int(issue_number, "issue_number")
    except ValueError as e:
        return {"error": str(e)}

    pending = tool_context.state.get("pending_human_review", [])
    pending.append({"issue_number": issue_number, "reason": reason})
    tool_context.state["pending_human_review"] = pending
    return {"escalated": True, "total_pending": len(pending)}
