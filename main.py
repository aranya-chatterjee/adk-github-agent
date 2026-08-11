"""
Topic 10: Deployment -- FastAPI wrapper around the ADK agent.

This builds on ADK's own FastAPI factory rather than hand-rolling a server, so
the container exposes the standard ADK surface (/run, /run_sse, /list-apps and
the dev UI at /dev-ui) plus a purpose-built POST /classify for programmatic use.

Run locally:
    uvicorn main:app --reload --port 8080

Then:
    GET  http://127.0.0.1:8080/health     (provided by ADK)
    POST http://127.0.0.1:8080/classify   {"repo": "...", "issue_number": 1}
    GUI  http://127.0.0.1:8080/dev-ui

Note on rate limits: this pipeline makes several LLM calls per request
(classify -> verify, plus retries). Groq's free on-demand tier caps at roughly
12,000 tokens/minute, which one /classify call can approach on a long issue.
A 502 mentioning rate_limit_exceeded means you were throttled, not broken.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env before importing the agent: LiteLlm reads GROQ_API_KEY at call time,
# and the GitHub tools read GITHUB_TOKEN.
load_dotenv()

from fastapi import HTTPException
from google.adk import Runner
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field

from issue_classifier.agent import root_agent

APP_NAME = "issue_classifier"
API_USER_ID = "api_user"

# How many times to re-run after a malformed-tool-call failure from the model.
TOOL_FAILURE_RETRIES = 2

# agents_dir is the directory *containing* the agent package, i.e. the repo root.
AGENTS_DIR = str(Path(__file__).parent.resolve())

app = get_fast_api_app(agents_dir=AGENTS_DIR, web=True)

# A single long-lived Runner. InMemorySessionService means session state is
# per-process and lost on restart -- fine for local testing and a single
# container. Swap in a DatabaseSessionService (session_service_uri) if you need
# durable sessions across replicas.
_session_service = InMemorySessionService()
_runner = Runner(
    app_name=APP_NAME,
    agent=root_agent,
    session_service=_session_service,
)


class ClassifyRequest(BaseModel):
    repo: str = Field(..., description="Repository in 'owner/name' form.")
    issue_number: int = Field(..., ge=1, description="The issue number to classify.")


class ClassifyResponse(BaseModel):
    repo: str
    issue_number: int
    result: str = Field(
        ...,
        description=(
            "The orchestrator's final text. Normally the label, but if the "
            "verifier stayed UNCERTAIN past the retry limit this is the "
            "human-review question instead (see escalated)."
        ),
    )
    escalated: bool = Field(
        ...,
        description="True if this issue was escalated for human review.",
    )
    session_id: str


# NOTE: no /health route is defined here on purpose. get_fast_api_app already
# registers one, and FastAPI resolves to the first matching route -- a second
# /health defined here would silently never be called.


@app.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest) -> ClassifyResponse:
    """Runs the full triage pipeline (classify -> verify -> retry -> escalate)
    against a single GitHub issue.

    Each call gets a fresh session, so results are independent and the
    'already classified this session' short-circuit does not fire across
    unrelated API calls.
    """
    session = await _session_service.create_session(
        app_name=APP_NAME, user_id=API_USER_ID
    )
    message = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text=f"Classify issue #{req.issue_number} in {req.repo}"
            )
        ],
    )

    final_text = ""
    last_error: Optional[Exception] = None

    # Groq's llama-3.3-70b intermittently emits malformed tool-call syntax
    # ("tool_use_failed"), which is nondeterministic -- the identical request
    # usually succeeds on a second pass. Retry that case only. Rate limits are
    # NOT retried here: the free-tier window is a full minute, far longer than
    # a request should block, so those surface as 429 for the caller to pace.
    for attempt in range(TOOL_FAILURE_RETRIES + 1):
        try:
            final_text = ""
            async for event in _runner.run_async(
                user_id=API_USER_ID,
                session_id=session.id,
                new_message=message,
            ):
                if event.is_final_response() and event.content and event.content.parts:
                    final_text = (event.content.parts[0].text or "").strip()
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            text = str(exc)

            if "rate_limit_exceeded" in text or "RateLimitError" in text:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "Groq rate limit reached. One classify+verify run uses "
                        "most of the free tier's 12k tokens/minute; wait about "
                        "a minute and retry."
                    ),
                    headers={"Retry-After": "60"},
                )

            if "tool_use_failed" in text and attempt < TOOL_FAILURE_RETRIES:
                continue

            raise HTTPException(status_code=502, detail=f"Agent run failed: {exc}")

    if last_error is not None:
        raise HTTPException(status_code=502, detail=f"Agent run failed: {last_error}")

    if not final_text:
        raise HTTPException(
            status_code=502, detail="Agent produced no final response."
        )

    # Read HITL state back out of the session rather than pattern-matching prose.
    refreshed = await _session_service.get_session(
        app_name=APP_NAME, user_id=API_USER_ID, session_id=session.id
    )
    pending = (refreshed.state or {}).get("pending_human_review", []) if refreshed else []
    escalated = any(p.get("issue_number") == req.issue_number for p in pending)

    return ClassifyResponse(
        repo=req.repo,
        issue_number=req.issue_number,
        result=final_text,
        escalated=escalated,
        session_id=session.id,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8080")),
        reload=False,
    )
