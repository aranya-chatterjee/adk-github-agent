# ADK GitHub Issue Triage Agent

A multi-agent ADK system that triages GitHub issues, covering **Topics 1-10**
of the ADK mastery series plus the DSPy/GEPA -> ADK bridge.

## What this is

An ADK agent system that fetches GitHub issues via the REST API and classifies
them as `BUG`, `FEATURE`, `DOCS`, or `QUESTION` -- then independently verifies
each classification, retries once when the verdict is uncertain, and escalates
to a human rather than guessing. Single-responsibility by design: it does not
fix bugs, write tests, or open PRs.

```
adk-github-agent/
├── issue_classifier/
│   ├── __init__.py            # exposes root_agent for `adk web` / `adk run`
│   ├── config.py              # single source of truth for the Groq model
│   ├── agent.py               # root_agent, classifier, batch loop
│   ├── tools.py               # GitHub REST tools + session-state tools
│   ├── summarizer_agent.py    # specialist: prose summaries
│   └── verifier_agent.py      # specialist: structured CONFIRMED/UNCERTAIN
├── main.py                    # FastAPI wrapper (ADK app + POST /classify)
├── Dockerfile
├── optimize/optimize.py       # DSPy + GEPA -- evolves the instruction string
├── eval/eval_classifier.py    # accuracy + tool-call success numbers
├── requirements.txt
├── .env.example
└── .gitignore
```

## Architecture

`root_agent` (`triage_orchestrator`) owns the triage *policy* and delegates:

| Specialist | Reached via | Responsibility |
|---|---|---|
| `issue_classifier` | AgentTool | classify one issue, return a bare label |
| `classification_verifier` | AgentTool | `output_schema` verdict: CONFIRMED / UNCERTAIN |
| `issue_summarizer` | AgentTool | 2-3 sentence prose summary |
| `batch_classify_loop` | sub_agent | LoopAgent, one issue per iteration |

**Why AgentTool and not sub_agents for the specialists.** `sub_agents` delegate
via `transfer_to_agent`, which hands control away — the callee answers and the
invocation ends, so the coordinator never regains control. The
verify → retry → escalate policy is a single-turn control flow that requires
root to inspect the verdict and decide what to do next, so those specialists
must *return* to their caller. `batch_classify_loop` stays a real sub_agent
because `LoopAgent` is a workflow agent whose children must be sub_agents.

**One parent per agent.** ADK enforces that an agent instance has exactly one
parent. `batch_classifier_agent` is therefore a separate instance from
`classifier_agent`, not the same object reused — it also carries different
instructions (one issue per invocation) that make the loop meaningful.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then copy `.env.example` to `.env` and fill in:

- `GROQ_API_KEY` — **required**. Every agent runs on Groq via LiteLlm.
- `GITHUB_TOKEN` — optional; raises GitHub rate limits from 60/hr to 5000/hr.

`GOOGLE_API_KEY` is no longer used; delete it from `.env` if present.

## Run interactively

```powershell
adk web issue_classifier
```

Opens `http://localhost:8000` with `issue_classifier` as the only app.

Pointing at the repo root (`adk web .`) also works, but ADK treats every
subdirectory as a candidate agent, so `eval` and `optimize` clutter the app
dropdown.

Try:
- `Classify issue #10 in stanfordnlp/dspy` — single-issue verify flow
- `Classify all open issues in <owner>/<repo>` — routes to the LoopAgent
- `Summarize issue #10 in stanfordnlp/dspy`
- An invalid repo name, to watch structured tool-error handling

## Run the API

```powershell
uvicorn main:app --reload --port 8080
```

- `POST /classify` with `{"repo": "owner/name", "issue_number": 10}`
- `GET /health`, `GET /list-apps`, `POST /run` — provided by ADK
- Dev UI at `/dev-ui`

## Known Groq free-tier behaviour

Two failure modes are worth recognising, because neither means the code is
broken.

**Rate limiting.** The pipeline makes several LLM calls per request (classify,
verify, plus any retry). Groq's free on-demand tier allows roughly **12,000
tokens/minute**, and a single `/classify` call can consume most of it.
Back-to-back runs return **429** with a `Retry-After: 60` header. Pace your
requests, upgrade to Groq's Dev tier, or move the verifier and summarizer to a
smaller model in `config.py`. Do not run `adk web` and the API against the same
key simultaneously.

**Malformed tool calls.** `llama-3.3-70b-versatile` intermittently emits invalid
function-call syntax, which Groq rejects as `tool_use_failed`. It is
nondeterministic — the same request usually succeeds on a retry — and gets more
likely as an agent's tool count grows. `/classify` retries this case
automatically (`TOOL_FAILURE_RETRIES` in `main.py`). In `adk web` there is no
such retry, so just resend the message. If it becomes frequent, trim the root
agent's tool list or switch to a model with stronger tool-calling.

## Optimize the instruction with DSPy + GEPA

```powershell
python optimize/optimize.py
```

1. Fill in `RAW_EXAMPLES` with real issues you have hand-labeled.
2. GEPA evolves the instruction and prints a baseline-vs-optimized accuracy
   comparison on a held-out dev split.
3. Paste the printed instruction into `CLASSIFIER_INSTRUCTION` in `agent.py`.

`optimize.py` imports `GROQ_MODEL_NAME` from `issue_classifier/config.py`, so
GEPA always targets the model the agents actually run on. Optimized prompts do
not transfer cleanly across models — re-run GEPA if you change it.

## Evaluate

```powershell
python eval/eval_classifier.py
```

Fill in `LABELED_ISSUES` with `(repo, issue_number, expected_label)` tuples you
have manually verified. Prints classification accuracy and tool-call success
rate.

This harness targets `classifier_agent`, not `root_agent`: the classifier is
contractually required to answer with a bare label, so exact comparison is
meaningful. `root_agent` replies in prose and would score ~0% regardless of
correctness.

## Docker

```powershell
docker build -t adk-triage .
docker run --rm -p 8080:8080 --env-file .env adk-triage
```

Secrets are passed at run time and never baked into the image.

## Parked: MCP integration (Topic 9)

The GitHub MCP toolset is kept in `agent.py` as a commented-out block. It
currently crashes on Windows due to an asyncio event-loop issue, so it is not
attached to any agent's tool list. The import and definition are preserved for
a future revisit.
