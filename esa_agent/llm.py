"""Minimal Anthropic Messages API client (plain HTTP, no SDK) plus a scripted fake for tests."""
import os
import time

import requests

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = os.environ.get("ESA_MODEL", "claude-haiku-5-5")


class AnthropicClient:
    def __init__(self, api_key=None, model=DEFAULT_MODEL, timeout=60):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY (see .env.example)")
        self.model, self.timeout = model, timeout

    def create(self, system, messages, tools, max_tokens=1024):
        body = {"model": self.model, "max_tokens": max_tokens, "system": system,
                "messages": messages, "tools": tools, "temperature": 0}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        for attempt in range(3):
            r = requests.post(API_URL, json=body, headers=headers, timeout=self.timeout)
            if r.status_code in (429, 500, 529) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 400 and "temperature" in r.text and "temperature" in body:
                body.pop("temperature")  # some models only accept the default
                continue
            if r.status_code >= 400:
                raise RuntimeError("Claude API error %s: %s" % (r.status_code, r.text[:500]))
            return r.json()
        raise RuntimeError("Claude API request failed after retries")


class FakeClient:
    """Returns pre-written responses in order; records what it was sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, system, messages, tools, max_tokens=1024):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages], "tools": tools})
        return self.responses.pop(0)
