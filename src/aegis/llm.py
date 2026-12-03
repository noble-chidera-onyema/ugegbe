"""
Shared Groq call helper for classify, obligations and grounded Q&A.

Why this exists: in August 2026 the model moved from llama-3.3-70b-versatile
to openai/gpt-oss-120b. gpt-oss is a reasoning model, and its hidden reasoning
counts against the completion token limit. The old limits (200 to 800 tokens)
were sized for Llama, so on harder inputs the model could run out of tokens
before writing the answer. In JSON mode Groq then rejects the call with a 400
(json_validate_failed), which surfaced in the app as "Something went wrong".

This helper:
1. Reads the model name from GROQ_MODEL in one place, so every module agrees.
2. Sends reasoning_effort only to models that support it.
3. Retries rate limits, timeouts, server errors, JSON-validation failures and
   empty replies with a short backoff, instead of failing on the first try.
"""

from __future__ import annotations

import logging
import os
import time

from groq import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    Groq,
    InternalServerError,
    RateLimitError,
)

logger = logging.getLogger("aegis.llm")

DEFAULT_MODEL = "openai/gpt-oss-120b"
REASONING_MODEL_PREFIXES = ("openai/gpt-oss", "qwen/", "deepseek")

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (2, 5)  # wait before attempt 2, then before attempt 3


class EmptyResponseError(RuntimeError):
    """The model returned no answer text (usually the token budget ran out)."""


def get_model() -> str:
    """The Groq model to use. Set GROQ_MODEL in .env or Streamlit secrets to override."""
    return os.getenv("GROQ_MODEL") or DEFAULT_MODEL


def is_reasoning_model(model: str) -> bool:
    return model.lower().startswith(REASONING_MODEL_PREFIXES)


def _is_retryable_bad_request(exc: BadRequestError) -> bool:
    """A 400 is only worth retrying when the model, not the request, was at fault."""
    text = str(exc).lower()
    return "json_validate_failed" in text or "failed to generate" in text


def chat(client: Groq, messages: list[dict], *, max_tokens: int,
         temperature: float = 0.0, json_mode: bool = False,
         reasoning_effort: str = "low") -> str:
    """
    Run one chat completion and return the reply text.

    Raises the last error if every attempt fails, so callers' error
    boundaries still see a real exception.
    """
    model = get_model()
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if is_reasoning_model(model):
        kwargs["reasoning_effort"] = reasoning_effort

    last_exc: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            content = (response.choices[0].message.content or "").strip()
            if not content:
                raise EmptyResponseError(
                    f"Empty reply from {model} "
                    f"(finish_reason={response.choices[0].finish_reason})"
                )
            return content
        except BadRequestError as exc:
            if not _is_retryable_bad_request(exc):
                raise
            last_exc = exc
        except (RateLimitError, APITimeoutError, APIConnectionError,
                InternalServerError, EmptyResponseError) as exc:
            last_exc = exc

        logger.warning("Groq call failed (attempt %d of %d): %s",
                       attempt, MAX_ATTEMPTS, last_exc)
        if attempt < MAX_ATTEMPTS:
            time.sleep(BACKOFF_SECONDS[attempt - 1])
            # Give the model more room on the retry in case it ran out.
            kwargs["max_tokens"] = int(kwargs["max_tokens"] * 1.5)

    assert last_exc is not None
    raise last_exc
