"""Model calls for the live agent, behind one small interface.

    client = make_client("openrouter", "deepseek/deepseek-v4.1-flash-1017", max_cost_usd=0.25,
                         usage_log="run/usage.jsonl")
    client = make_client("vertex", "gemini-3.8-flash")
    client = make_client("openai", "my-model", base_url="http://localhost:8000/v1",
                         api_key_env="MY_KEY")
    text = client.complete(messages)    # messages = [{role, content}] from agent.build_messages

complete() returns the reply text. It retries rate limits and network errors itself and raises
FatalLLMError (kind: context_overflow | cost_guard | llm_error | llm_unavailable | no_json) when
the run should stop. FatalLLMError is a BaseException on purpose: the agent retries the same
messages on any Exception, and a stop must get past that. The same messages sent a 4th time in a
row also stop the run (no_json): the model keeps giving an answer that cannot be parsed.

Sampling is the provider's default unless a model preset (MODELS) or `sampling=` says otherwise;
the live runs did not set temperature. Env vars (never printed): OPENROUTER_API_KEY,
GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION (default "global").
"""
import hashlib
import json
import os
import random
import re
import sys
import time

# Settings of the models used in the runs. provider = OpenRouter provider pin (no fallbacks);
# reasoning = OpenRouter "reasoning" field (default {"enabled": False}); price = USD per token
# (input, output), used only when the API reply has no cost. For another model whose API sends
# no cost, pass price=[in, out] (run.py --opts '{"price": [0, 0]}'), or the run stops.
MODELS = {
    "deepseek/deepseek-v4.1-flash-1017": {
        "provider": {"order": ["deepinfra/fp8"], "allow_fallbacks": False},
        "price": (0.098e-6, 0.294e-6)},
    "qwen/qwen3.6-35b-a3b": {
        "provider": {"order": ["deepinfra/fp8"], "allow_fallbacks": False},
        "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
        "price": (0.10e-6, 0.95e-6)},
    "openai/gpt-6-luna": {          # with reasoning off it writes text after the JSON
        "provider": {"order": ["openai"], "allow_fallbacks": False},
        "reasoning": {"effort": "minimal"},
        "price": (0.10e-6, 0.50e-6)},
}

_OVERFLOW_PAT = re.compile(r"context.?length|context.?window|maximum context|too many tokens|"
                           r"exceeds? .*(limit|context)|input.*too long|prompt.*too long|"
                           r"reduce the length", re.I)


def load_dotenv(path=".env"):
    """Put KEY=VALUE lines of `path` into os.environ (existing variables win). Values are never printed."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


class FatalLLMError(BaseException):
    """The run must stop. kind: context_overflow | cost_guard | llm_unavailable | llm_error | no_json."""

    def __init__(self, kind, detail=""):
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail = kind, detail


class _Client:
    """Shared part: the repeated-request guard and the usage hooks run.py reads."""
    last_usage = None           # dict for the last call (OpenAI-style APIs only)

    def __init__(self, model):
        self.model, self._same, self._last_h = model, 0, None

    def _guard(self, messages):
        h = hashlib.sha1(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self._same = self._same + 1 if h == self._last_h else 1
        self._last_h = h
        if self._same > 3:
            raise FatalLLMError("no_json", "3 replies on the same step had no parsable JSON")

    def totals(self):
        return None


# ----------------------------------------------------------------------------- OpenAI-style

class OpenAIClient(_Client):
    """Any OpenAI-compatible chat-completions API. Stops the run once its spend passes
    max_cost_usd (checked before each call, so the last call can go over it). Writes one usage
    line per call to `usage_log` (if given)."""
    def __init__(self, model, base_url, api_key_env, max_tokens=4096, max_cost_usd=0.25,
                 sampling=None, extra=None, usage_log=None, max_retries=8, transport=None, price=None):
        import httpx
        super().__init__(model)
        preset = MODELS.get(model, {})
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.max_tokens, self.max_cost_usd = max_tokens, max_cost_usd
        self.sampling = dict(preset.get("sampling", {}) if sampling is None else sampling)
        self.extra = dict(extra or {})
        self.price = tuple(price) if price is not None else preset.get("price")
        self.usage_log, self.max_retries = usage_log, max_retries
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"environment variable {api_key_env} is not set (put it in .env)")
        self._http = httpx.Client(timeout=300, transport=transport,
                                  headers={"Authorization": f"Bearer {key}"})
        self.total_cost = 0.0
        self.total_prompt = self.total_completion = self.n_calls = 0

    def request_body(self, messages):
        """The JSON body sent for one call."""
        return {"model": self.model, "messages": messages, **self.sampling,
                "max_tokens": self.max_tokens, **self.extra}

    def complete(self, messages):
        import httpx
        if self.total_cost > self.max_cost_usd:
            raise FatalLLMError("cost_guard", f"run cost ${self.total_cost:.4f} > ${self.max_cost_usd}")
        self._guard(messages)
        body = self.request_body(messages)
        last = ""
        for a in range(self.max_retries):
            try:
                r = self._http.post(self.url, json=body)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = f"{type(e).__name__}: {e}"
                self._sleep(a, last)
                continue
            if r.status_code == 200:
                d = r.json()
                if d.get("error") and not d.get("choices"):      # an error inside a 200
                    last = str(d["error"])[:300]
                    code = (d["error"] or {}).get("code") if isinstance(d["error"], dict) else None
                    if code in (429,) or (isinstance(code, int) and code >= 500):
                        self._sleep(a, last)
                        continue
                    raise FatalLLMError("context_overflow" if _OVERFLOW_PAT.search(last) else "llm_error", last)
                return self._ok(d)
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code == 429 or r.status_code >= 500:
                self._sleep(a, last)
                continue
            if _OVERFLOW_PAT.search(r.text):
                raise FatalLLMError("context_overflow", last)
            raise FatalLLMError("llm_error", last)
        raise FatalLLMError("llm_unavailable", f"{self.max_retries} tries failed; last {last}")

    @staticmethod
    def _sleep(a, why):
        s = min(2 ** a + random.random(), 60)
        print(f"[llm] {why[:120]} - retry in {s:.1f}s", file=sys.stderr)
        time.sleep(s)

    def _ok(self, d):
        u = d.get("usage") or {}
        pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        cost = u.get("cost")
        if cost is None:
            if self.price is None:
                raise FatalLLMError("cost_guard", f"the reply has no cost and {self.model} has no price; "
                                    "pass --opts '{\"price\": [usd_per_input_token, usd_per_output_token]}'")
            cost = pt * self.price[0] + ct * self.price[1]
        ch = (d.get("choices") or [{}])[0]
        rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": self.model,
               "provider": d.get("provider"), "prompt_tokens": pt, "completion_tokens": ct,
               "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
               "cost_usd": cost, "cost_from_api": u.get("cost") is not None,
               "finish_reason": ch.get("finish_reason"), "id": d.get("id"),
               "raw_content": ((ch.get("message") or {}).get("content") or "")[:6000]}
        self.total_cost += cost
        self.total_prompt += pt
        self.total_completion += ct
        self.n_calls += 1
        self.last_usage = rec
        if self.usage_log:
            with open(self.usage_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return (ch.get("message") or {}).get("content") or ""

    def totals(self):
        return {"n_calls": self.n_calls, "prompt_tokens": self.total_prompt,
                "completion_tokens": self.total_completion, "cost_usd": round(self.total_cost, 6),
                "max_cost_usd": self.max_cost_usd}


class OpenRouterClient(OpenAIClient):
    """OpenRouter: adds usage accounting, the reasoning field and the provider pin from MODELS
    (or `provider=`). think=True turns reasoning on and raises max_tokens to at least 8192
    (used for DeepSeek; off by default)."""
    API = "https://openrouter.ai/api/v1"

    def __init__(self, model, provider=None, reasoning=None, think=False, max_tokens=4096, **kw):
        assert ":free" not in model, "do not use :free models (rate-limited)"
        preset = MODELS.get(model, {})
        reasoning = reasoning or preset.get("reasoning", {"enabled": False})
        if think:
            reasoning, max_tokens = {"enabled": True}, max(max_tokens, 8192)
        provider = provider or preset.get("provider")
        if not provider:
            print(f"[llm] no provider pin for {model}: OpenRouter picks the host", file=sys.stderr)
        extra = {"usage": {"include": True}, "reasoning": reasoning,
                 **({"provider": provider} if provider else {})}
        super().__init__(model, self.API, "OPENROUTER_API_KEY", max_tokens=max_tokens, extra=extra, **kw)


# ----------------------------------------------------------------------------- Vertex (Gemini)

_RATE_LIMIT_PAT = re.compile(r"429|RESOURCE_EXHAUSTED|rate.?limit|quota|too many requests|"
                             r"503|UNAVAILABLE|overloaded", re.I)
_NET_PAT = re.compile(r"connection reset|connection aborted|connection refused|connect.?error|"
                      r"read.?error|write.?error|connect.?timeout|pool.?timeout|disconnect|"
                      r"broken pipe|timed out|timeout|temporary failure in name resolution|"
                      r"name or service not known|network is unreachable|EOF occurred|SSL", re.I)
_NET_TYPES = {"ReadError", "ConnectError", "ReadTimeout", "WriteError", "ConnectTimeout",
              "RemoteProtocolError", "PoolTimeout", "ConnectionError", "ProtocolError",
              "ServiceUnavailable", "DeadlineExceeded", "ClientConnectorError",
              "ServerDisconnectedError", "gaierror", "OSError"}


def _is_wait(e):
    """Rate limit or network drop: wait and retry, never fail the run for it."""
    if any(getattr(e, a, None) in (429, 503) for a in ("code", "status_code")):
        return True
    s = f"{type(e).__name__}: {e}"
    return type(e).__name__ in _NET_TYPES or bool(_RATE_LIMIT_PAT.search(s) or _NET_PAT.search(s))


class VertexClient(_Client):
    """Gemini on Vertex AI (google-genai). Sends the system prompt as system_instruction and no
    other settings (model defaults, as in the runs). Rate limits and network drops are waited out
    for up to max_wait_s in total; other errors are tried 5 times."""
    def __init__(self, model, project=None, location=None, max_wait_s=3600, max_retries=5):
        super().__init__(model)
        from google import genai
        project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = location or os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
        if not project:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT is not set (put it in .env)")
        self._cli = genai.Client(vertexai=True, project=project, location=location)
        self.max_wait_s, self.max_retries = max_wait_s, max_retries

    def request(self, messages):
        """(contents, config) passed to generate_content."""
        from google.genai import types
        system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
        contents = "\n\n".join(m["content"] for m in messages if m.get("role") != "system")
        return contents, (types.GenerateContentConfig(system_instruction=system) if system else None)

    def complete(self, messages):
        """Reply text (may be None when Gemini returns no text; the agent then asks again)."""
        self._guard(messages)
        contents, cfg = self.request(messages)
        attempt, waited, n_wait = 0, 0.0, 0
        while True:
            try:
                return self._cli.models.generate_content(model=self.model, contents=contents, config=cfg).text
            except Exception as e:
                if _is_wait(e):
                    if waited >= self.max_wait_s:
                        raise FatalLLMError("llm_unavailable", f"waited {waited:.0f}s: {e}")
                    s = min(2 ** min(n_wait, 6) + random.random(), 60.0)
                    n_wait, waited = n_wait + 1, waited + s
                    print(f"[vertex] {type(e).__name__} - waiting {s:.1f}s ({waited:.0f}s so far)", file=sys.stderr)
                    time.sleep(s)
                    continue
                attempt += 1
                if attempt >= self.max_retries:
                    raise FatalLLMError("llm_error", f"{type(e).__name__}: {str(e)[:300]}")
                s = min(2 ** attempt + random.random(), 30)
                print(f"[vertex] {type(e).__name__} (attempt {attempt}/{self.max_retries}); retry in {s:.1f}s",
                      file=sys.stderr)
                time.sleep(s)


def make_client(kind, model, /, **opts):
    """kind: "vertex", "openrouter" or "openai" (needs base_url and api_key_env)."""
    if kind == "vertex":
        return VertexClient(model, **opts)
    if kind == "openrouter":
        return OpenRouterClient(model, **opts)
    if kind == "openai":
        return OpenAIClient(model, **opts)
    raise ValueError(f"unknown provider {kind!r} (vertex, openrouter, openai)")
