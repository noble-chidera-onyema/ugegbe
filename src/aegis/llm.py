"""
Shared Groq call helper for classify, obligations and grounded Q&A.

Why this exists. Two things made classification fail intermittently on the
live app:

1. Token-per-minute limit. Groq's free tier allows about 8,000 tokens per
   minute for openai/gpt-oss-120b, and a single request counts its prompt plus
   its max_tokens against that. The v4 classify prompt (8 retrieved chunks,
   about 7,000 tokens) plus max_tokens=800 sat right on the limit, so larger
   retrieved chunks tipped it over and Groq rejected the call.
2. Reasoning tokens. gpt-oss is a reasoning model, and its hidden reasoning
   counts against max_tokens, so very small limits can leave no room for the
   answer.

This helper:
- reads the model name from GROQ_MODEL in one place, so every module agrees;
- sends reasoning_effort only to models that support it;
- keeps every request under REQUEST_TOKEN_BUDGET, and gives callers
  fit_passages() to trim retrieved text to a character budget;
- retries rate limits (waiting as long as Groq's retry-after header asks),
  timeouts, server errors, JSON-validation failures and empty replies;
- raises RequestTooLargeError on a 413 so callers can shrink the prompt.
"""

from __future__ import annotations

import logging
import os
import time

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    Groq,
    InternalServerError,
    RateLimitError,
)

logger = logging.getLogger("aegis.llm")

DEFAULT_MODEL = "openai/gpt-oss-120b"
REASONING_MODEL_PREFIXES = ("openai/gpt-oss", "qwen/", "deepseek")

# Groq free tier: about 8,000 tokens per minute for gpt-oss-120b, counting the
# prompt plus max_tokens. Stay safely below it.
REQUEST_TOKEN_BUDGET = int(os.getenv("GROQ_REQUEST_TOKEN_BUDGET", "7400"))
CHARS_PER_TOKEN = 3.5  # conservative estimate for English legal text

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (2, 5)   # wait before attempt 2, then before attempt 3
MAX_RATE_LIMIT_WAIT = 30   # cap on waiting for a retry-after header


class EmptyResponseError(RuntimeError):
    """The model returned no answer text (usually the token budget ran out)."""


class RequestTooLargeError(RuntimeError):
    """Groq rejected the request as too large for the per-minute token limit."""


def get_model() -> str:
    """The Groq model to use. Set GROQ_MODEL in .env or Streamlit secrets to override."""
    return os.getenv("GROQ_MODEL") or DEFAULT_MODEL


def is_reasoning_model(model: str) -> bool:
    return model.lower().startswith(REASONING_MODEL_PREFIXES)


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


def fit_passages(nodes, char_budget: int) -> list:
    """Keep nodes in order until their text would exceed char_budget.

    The first node is always kept, cut to the budget if it alone is too long,
    so a prompt never ends up with no passages at all.
    """
    kept, used = [], 0
    for node in nodes:
        size = len(node.text)
        if used + size <= char_budget:
            kept.append(node)
            used += size
        elif not kept:
            node.text = node.text[:char_budget]
            kept.append(node)
            break
    return kept


def _is_retryable_bad_request(exc: BadRequestError) -> bool:
    """A 400 is only worth retrying when the model, not the request, was at fault."""
    text = str(exc).lower()
    return "json_validate_failed" in text or "failed to generate" in text


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after")
    try:
        return min(float(value), MAX_RATE_LIMIT_WAIT) if value else None
    except (TypeError, ValueError):
        return None


def chat(client: Groq, messages: list[dict], *, max_tokens: int,
         temperature: float = 0.0, json_mode: bool = False,
         reasoning_effort: str = "low") -> str:
    """
    Run one chat completion and return the reply text.

    max_tokens is capped so prompt plus completion stays inside
    REQUEST_TOKEN_BUDGET. Raises the last error if every attempt fails, so
    callers' error boundaries still see a real exception.
    """
    model = get_model()
    prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in messages)
    ceiling = max(REQUEST_TOKEN_BUDGET - prompt_tokens, 400)
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": min(max_tokens, ceiling),
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if is_reasoning_model(model):
        kwargs["reasoning_effort"] = reasoning_effort

    last_exc: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        wait = BACKOFF_SECONDS[attempt - 1] if attempt < MAX_ATTEMPTS else 0
        try:
            response = client.chat.completions.create(**kwargs)
            content = (response.choices[0].message.content or "").strip()
            if not content:
                raise EmptyResponseError(
                    f"Empty reply from {model} "
                    f"(finish_reason={response.choices[0].finish_reason})"
                )
            return content
        except RateLimitError as exc:
            if "request too large" in str(exc).lower():
                raise RequestTooLargeError(str(exc)) from exc
            last_exc = exc
            wait = max(wait, _retry_after_seconds(exc) or 0)
        except BadRequestError as exc:
            if not _is_retryable_bad_request(exc):
                raise
            last_exc = exc
        except (APITimeoutError, APIConnectionError, InternalServerError,
                EmptyResponseError) as exc:
            last_exc = exc
        except APIStatusError as exc:
            if exc.status_code == 413:
                raise RequestTooLargeError(str(exc)) from exc
            raise

        logger.warning("Groq call failed (attempt %d of %d): %s",
                       attempt, MAX_ATTEMPTS, last_exc)
        if attempt < MAX_ATTEMPTS:
            time.sleep(wait)

    assert last_exc is not None
    raise last_exc
