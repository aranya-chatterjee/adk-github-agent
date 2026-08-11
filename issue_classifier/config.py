"""
Shared model configuration.

Single source of truth for which LLM every agent in this package runs on.
This lives in its own module (rather than in agent.py) because the specialist
agents are imported *by* agent.py -- importing the model constant from there
would create a circular import.

Every agent is on Groq via LiteLlm. If you switch models, change it here and
re-run optimize/optimize.py: GEPA-evolved instructions are model-specific.
"""

import os

from google.adk.models.lite_llm import LiteLlm

# The reasoning model, used by the orchestrator and the classifiers.
GROQ_MODEL_NAME = os.environ.get("GROQ_MODEL", "groq/llama-3.3-70b-versatile")

# The model for the narrow support roles (verifier, summarizer). Defaults to
# the same model, so the system is single-model unless you opt out.
#
# Why you might opt out: a /classify request fans out to several LLM calls
# (root -> classifier -> verifier -> root) at roughly 1.7k tokens each, and any
# retry adds another. On Groq's free tier (12,000 tokens/minute) a run that
# fumbles a few tool calls can exhaust the budget and return 429.
#
#     GROQ_FAST_MODEL=groq/llama-3.1-8b-instant
#
# MEASURED CAVEAT: llama-3.1-8b-instant is not reliable at tool calling here --
# when used for the orchestrator or classifier it hallucinated a nonexistent
# tool ("classify_issue"). It is only safe for the verifier, which has no tools
# and is constrained by output_schema. Do NOT set GROQ_MODEL to the 8b model.
GROQ_FAST_MODEL_NAME = os.environ.get("GROQ_FAST_MODEL", GROQ_MODEL_NAME)


def groq_model() -> LiteLlm:
    """Returns a fresh LiteLlm instance bound to the main Groq model.

    A factory rather than a module-level singleton so each Agent owns its own
    model object instead of sharing mutable state across the agent tree.

    Requires GROQ_API_KEY in the environment (LiteLlm reads it directly).
    """
    return LiteLlm(model=GROQ_MODEL_NAME)


def groq_fast_model() -> LiteLlm:
    """Returns a fresh LiteLlm instance for the verifier and summarizer."""
    return LiteLlm(model=GROQ_FAST_MODEL_NAME)
