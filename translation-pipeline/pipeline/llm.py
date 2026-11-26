"""One model call: indexed items in, the same index set back.

Request: system = instruction; user = json.dumps({"items": [...], "context"?}, ensure_ascii=False);
temperature 0; JSON schema {results: [{i, ...}]}; max output = min(32768, 2048 + 8 * max(64, chars));
no thinking. Env vars (never printed; a blank value means the default):
  LLM_PROVIDER   vertex (default) or openrouter
  LLM_MODEL      default gemini-3.8-flash (the model the released data was made with)
  GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION (default global)  - vertex
  OPENROUTER_API_KEY                                            - openrouter
  LLM_REASONING  openrouter only: off (default) or an effort such as minimal/low; some models
                 (e.g. google/gemini-3.8-flash there) refuse "off"
  MAX_USD        stop before a call could push this run's spend past it (default 1)
  PRICE_IN_PER_M, PRICE_OUT_PER_M   price per million tokens (default 0.30 / 2.50): the Vertex
                 cost, and the worst case of a running call that the cap counts
"""
import json
import os
import random
import threading
import time

import httpx

DEFAULT_MODEL = "gemini-3.8-flash"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class SpendCapReached(RuntimeError):
    pass


class BadAnswer(RuntimeError):
    pass


class Fatal(RuntimeError):
    """The provider refused the request (login, project, model, bad request): retrying cannot help."""


def env(name, default):
    """os.environ[name], or `default` when it is unset or blank."""
    return os.environ.get(name, "").strip() or default


def load_dotenv(path):
    """Put KEY=VALUE lines of `path` into os.environ (existing variables win). Values are never printed."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _openrouter_schema(model_cls):
    """Strict JSON schema {results: [{i: integer, <field>: string}]} from a pydantic batch class."""
    item_cls = model_cls.model_fields["results"].annotation.__args__[0]
    props = {name: {"type": "integer" if f.annotation is int else "string"}
             for name, f in item_cls.model_fields.items()}
    item = {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}
    return {"type": "object", "properties": {"results": {"type": "array", "items": item}},
            "required": ["results"], "additionalProperties": False}


class Client:
    def __init__(self):
        self.provider = env("LLM_PROVIDER", "vertex")
        self.model = env("LLM_MODEL", DEFAULT_MODEL)
        self.max_usd = float(env("MAX_USD", "1"))
        self.price_in = float(env("PRICE_IN_PER_M", "0.30"))
        self.price_out = float(env("PRICE_OUT_PER_M", "2.50"))
        self.spent = 0.0
        self.calls = 0
        self._running = 0.0          # worst-case cost of the calls still in flight
        self._in_flight = 0          # how many calls are in flight (a float sum never returns to exactly 0)
        self._cond = threading.Condition()
        if self.provider == "vertex":
            from google import genai
            project = env("GOOGLE_CLOUD_PROJECT", None)
            if not project:
                raise SystemExit("GOOGLE_CLOUD_PROJECT is not set (put it in .env)")
            self._genai = genai
            self._vertex = genai.Client(
                vertexai=True, project=project, location=env("GOOGLE_CLOUD_LOCATION", "global"),
                http_options=genai.types.HttpOptions(timeout=600000))
        elif self.provider == "openrouter":
            if not env("OPENROUTER_API_KEY", None):
                raise SystemExit("OPENROUTER_API_KEY is not set (put it in .env)")
            self._http = httpx.Client(timeout=600)
            effort = env("LLM_REASONING", "off")
            self.reasoning = {"enabled": False} if effort == "off" else {"effort": effort}
        else:
            raise SystemExit(f"LLM_PROVIDER must be vertex or openrouter, not {self.provider!r}")

    def _reserve(self, usd):
        """Wait until a call costing up to `usd` fits under MAX_USD, counting calls in flight."""
        with self._cond:
            while self.spent + self._running + usd > self.max_usd:
                if not self._in_flight:
                    raise SpendCapReached(f"spend ${self.spent:.4f}; the next call (up to ${usd:.4f}) "
                                          f"could pass MAX_USD={self.max_usd}")
                self._cond.wait()
            self._running += usd
            self._in_flight += 1

    def _release(self, usd):
        with self._cond:
            self._running -= usd
            self._in_flight -= 1
            self._cond.notify_all()

    def _add_cost(self, usd):
        with self._cond:
            self.spent += usd
            self.calls += 1

    def _call_vertex(self, instruction, user, schema, max_output):
        from google.auth.exceptions import GoogleAuthError
        types, errors = self._genai.types, self._genai.errors
        try:
            response = self._vertex.models.generate_content(
                model=self.model, contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=instruction, temperature=0.0,
                    response_mime_type="application/json", response_schema=schema,
                    max_output_tokens=max_output,
                    thinking_config=types.ThinkingConfig(thinking_budget=0), safety_settings=[]))
        except errors.ClientError as exc:
            if exc.code in (408, 429):
                raise
            raise Fatal(f"Vertex AI refused the request (HTTP {exc.code} {exc.status}): "
                        f"{str(exc.message)[:300]}") from None
        except GoogleAuthError as exc:
            raise Fatal(f"Google Cloud login failed ({type(exc).__name__}); "
                        "run: gcloud auth application-default login") from None
        usage = response.usage_metadata
        tokens_in = getattr(usage, "prompt_token_count", None) or 0
        tokens_out = ((getattr(usage, "candidates_token_count", None) or 0)
                      + (getattr(usage, "thoughts_token_count", None) or 0))
        self._add_cost((tokens_in * self.price_in + tokens_out * self.price_out) / 1e6)
        return response.text or ""

    def _call_openrouter(self, instruction, user, schema, max_output):
        body = {"model": self.model, "temperature": 0, "max_tokens": max_output,
                "messages": [{"role": "system", "content": instruction},
                             {"role": "user", "content": user}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "results", "strict": True, "schema": _openrouter_schema(schema)}},
                "reasoning": self.reasoning, "usage": {"include": True}}
        r = self._http.post(OPENROUTER_URL, json=body, headers={
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY'].strip()}"})
        if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
            raise Fatal(f"OpenRouter refused the request (HTTP {r.status_code}): {r.text[:300]}")
        if r.status_code != 200:
            raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
        data = r.json()
        self._add_cost(float((data.get("usage") or {}).get("cost") or 0.0))
        if "error" in data:
            raise BadAnswer(str(data["error"])[:200])
        return data["choices"][0]["message"].get("content") or ""

    def generate_indexed(self, items, instruction, schema, context=None):
        """Send indexed items; return {i: entry}. Raises after 3 bad answers or 8 failed calls,
        and at once on Fatal or SpendCapReached."""
        payload = {"items": items}
        if context:
            payload["context"] = context
        user = json.dumps(payload, ensure_ascii=False)
        chars = sum(len(json.dumps(it, ensure_ascii=False)) for it in items)
        max_output = min(32768, 2048 + 8 * max(64, chars))
        worst = ((len(instruction) + len(user)) * self.price_in + max_output * self.price_out) / 1e6
        wanted = {it["i"] for it in items}
        call = self._call_vertex if self.provider == "vertex" else self._call_openrouter
        bad = failed = 0
        while True:
            self._reserve(worst)
            try:
                raw = call(instruction, user, schema, max_output)
                entries = [e.model_dump() for e in schema.model_validate(json.loads(raw)).results]
                if {int(e["i"]) for e in entries} != wanted:
                    raise BadAnswer("index set differs from the one sent")
                return {int(e["i"]): e for e in entries}
            except Fatal:
                raise
            except (BadAnswer, ValueError) as exc:   # unparsable JSON, schema or index mismatch
                bad += 1
                if bad > 2:
                    raise BadAnswer(str(exc)[:200])
                pause = 0.75 * 2 ** (bad - 1)
            except Exception:                          # network, 408, 429, 5xx
                failed += 1
                if failed >= 8:
                    raise
                pause = min(60.0, 3.0 * 2 ** (failed - 1))
            finally:
                self._release(worst)
            time.sleep(pause + random.random())
