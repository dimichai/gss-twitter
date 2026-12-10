"""One OpenRouter client shared by every stage, plus token and cost accounting."""

import os

import dotenv
from openai import OpenAI

dotenv.load_dotenv()

# The SDK default of 2 retries does not ride out upstream 429s on OpenRouter.
# Retries back off exponentially up to 8s each, so 200 is roughly 25 minutes.
MAX_RETRIES = 200

# Prompt/completion tokens and cost (OpenRouter credits = USD) of every call since the last reset (see run.py).
usage = {"input": 0, "output": 0, "cost": 0.0}

_client = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url="https://openrouter.ai/api/v1",
                         api_key=os.environ["OPENROUTER_API_KEY"], max_retries=MAX_RETRIES)
    return _client


def reasoning_off(model: str) -> dict:
    """Request body that turns reasoning off (or to its minimum) for models that
    reason by default, so they stay comparable to non-reasoning models."""
    model = model.lower()
    if model.startswith("deepseek"):
        return {"reasoning": {"enabled": False}}
    if model.startswith(("gpt-6", "openai/gpt-6", "mistralai/mistral-small-2603")):
        return {"reasoning": {"effort": "none"}}
    if model.startswith("google/gemini-3"):  # cannot switch thinking off entirely
        return {"reasoning": {"effort": "minimal"}}
    return {}


def chat(model: str, system: str, user: str | None = None, response_format=None, **kwargs):
    """One chat call at temperature 1.0. Returns the message; with `response_format`
    (a pydantic model) its `.parsed` field holds the structured answer."""
    messages = [{"role": "system", "content": system}]
    if user is not None:
        messages.append({"role": "user", "content": user})
    kwargs = dict(model=model, messages=messages, temperature=1.0, extra_body=reasoning_off(model), **kwargs)
    if response_format is None:
        response = client().chat.completions.create(**kwargs)
    else:
        response = client().beta.chat.completions.parse(response_format=response_format, **kwargs)
    if response.usage is not None:
        usage["input"] += response.usage.prompt_tokens
        usage["output"] += response.usage.completion_tokens
        usage["cost"] += getattr(response.usage, "cost", None) or 0  # OpenRouter extension
    return response.choices[0].message
