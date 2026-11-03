import os
from contextlib import contextmanager

from gpt_few_shot import k_shot_gpt_prompting
from utils import gpt_utils

try:
    from portkey_ai import Portkey
except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
    Portkey = None
    PORTKEY_IMPORT_ERROR = exc
else:
    PORTKEY_IMPORT_ERROR = None


REASONING_LEVELS = {
    "none": "none",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "max": "max"}


def _build_ai_sandbox_client():
    if Portkey is None:
        raise ModuleNotFoundError(
            "portkey_ai is not installed. Install it with: pip install portkey-ai"
        ) from PORTKEY_IMPORT_ERROR

    api_key = os.getenv("AI_SANDBOX_KEY")
    if not api_key:
        raise ValueError(
            "AI_SANDBOX_KEY environment variable is not set. "
            "Export it before running this script."
        )
    return Portkey(api_key=api_key)


@contextmanager
def _portkey_patch(reasoning_level):
    client = _build_ai_sandbox_client()
    normalized_level = REASONING_LEVELS[reasoning_level]

    original_authenticate = gpt_utils.authenticate
    original_submit_request = gpt_utils.submit_request

    def authenticate(azure=True, region="us-east"):
        return client

    def submit_request(
        messages,
        client,
        model,
        temperature=0,
        top_p=1,
        n_choices=1,
        presence_penalty=0,
        frequency_penalty=0,
        max_tokens=None,
    ):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "n": n_choices,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if model == "gpt-6-luna":
            payload["reasoning_effort"] = normalized_level
        return client.chat.completions.create(**payload)

    gpt_utils.authenticate = authenticate
    gpt_utils.submit_request = submit_request
    try:
        yield
    finally:
        gpt_utils.authenticate = original_authenticate
        gpt_utils.submit_request = original_submit_request


def k_shot_gpt_prompting_ai_sandbox(reasoning_level, **kwargs):
    if reasoning_level not in REASONING_LEVELS:
        raise ValueError(
            f"Unsupported reasoning level '{reasoning_level}'. "
            f"Expected one of {sorted(REASONING_LEVELS.keys())}"
        )
    with _portkey_patch(reasoning_level):
        return k_shot_gpt_prompting(**kwargs)
