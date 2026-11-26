"""Model calls behind one small interface, so the rest of the code never sees an API.

    client = make_client("vertex", "gemini-3.1-flash-lite")
    client = make_client("openrouter", "qwen/qwen3.5-9b",
                         provider={"order": ["deepinfra"], "quantizations": ["bf16"],
                                   "allow_fallbacks": False})
    client = make_client("openai", "my-model", base_url="http://localhost:8000/v1",
                         api_key_env="MY_KEY")

    reply = client.generate(messages)                     # online, one call
    job = client.batch_submit([(key, messages), ...], workdir)   # also writes client.JOB_FILE
    replies = client.batch_collect(job, workdir)          # {key: Reply}; None if not done

`messages` is the [{role, content}] list from prompt.build_messages. A failed call never raises:
it comes back as Reply(error=...). Env vars (never printed): GOOGLE_CLOUD_PROJECT,
GOOGLE_CLOUD_LOCATION (default "global"), M2W_GCS_BUCKET (Vertex batch), OPENROUTER_API_KEY.
"""
import hashlib
import json
import os
import random
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

import httpx

from m2w.parse import RESPONSE_SCHEMA, openrouter_schema


def load_dotenv(path=".env"):
    """Put KEY=VALUE lines of `path` into os.environ (existing variables win). Values are never printed."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


@dataclass
class Reply:
    """One model answer. `usage` keys (when the API gives them): prompt_tokens, output_tokens,
    thinking_tokens, total_tokens, cost_usd. Note: on Vertex output_tokens EXCLUDES thinking
    tokens; on OpenAI-style APIs it INCLUDES reasoning tokens. `error` is None on success; an
    overflow of the model's context window starts with "context_overflow". `meta` holds extras
    (provider host, request id); run.py saves it in predictions.jsonl."""
    text: str = ""
    usage: dict = field(default_factory=dict)
    finish_reason: str = None
    error: str = None
    meta: dict = field(default_factory=dict)


class Retry(Exception):
    """Raised inside a call to say: transient failure, try again."""


def with_retry(fn, tries=7):
    """Run fn(); on Retry wait 2, 4, 8 ... s (max 60, plus jitter) and try again."""
    last = None
    for i in range(tries):
        try:
            return fn()
        except Retry as e:
            last = e
            if i < tries - 1:
                time.sleep(min(2 ** (i + 1), 60) + random.random())
    raise RuntimeError(f"retries exhausted: {last}")


def split_messages(messages):
    """(system text, user text): same-role messages joined by a blank line."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
    return system, user


def request_hash(system, user):
    return hashlib.sha1((system + "\n<<<>>>\n" + user).encode("utf-8")).hexdigest()


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


# ----------------------------------------------------------------------------- Vertex (Gemini)

class VertexClient:
    """Gemini through google-genai on Vertex AI. Settings: temperature 0, 8192 output tokens,
    JSON reply with RESPONSE_SCHEMA. `thinking_budget=None` sends no thinking config at all (the
    model's own default, as in the old runs); an int sends that budget (0 = off)."""
    JOB_FILE = "vertex_job.json"

    def __init__(self, model, temperature=0.0, max_tokens=8192, thinking_budget=None,
                 project=None, location=None, bucket=None, timeout_s=300):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.thinking_budget, self.timeout_s = thinking_budget, timeout_s
        self.project = project or os.environ.get("GOOGLE_CLOUD_PROJECT") or None
        self.location = location or os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
        self.bucket = bucket or os.environ.get("M2W_GCS_BUCKET") or None
        self._cli = None

    def _client(self):
        if self._cli is None:
            from google import genai
            from google.genai import types
            self._cli = genai.Client(vertexai=True, project=self.project, location=self.location,
                                     http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)))
        return self._cli

    def _gen_config(self):
        """The generation settings as a plain dict in REST (camelCase) form, used by batch."""
        c = {"temperature": self.temperature, "maxOutputTokens": self.max_tokens,
             "responseMimeType": "application/json", "responseSchema": RESPONSE_SCHEMA}
        if self.thinking_budget is not None:
            c["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}
        return c

    def _config(self, system):
        from google.genai import types
        kw = dict(system_instruction=system or None, temperature=self.temperature,
                  max_output_tokens=self.max_tokens, response_mime_type="application/json",
                  response_schema=RESPONSE_SCHEMA)
        if self.thinking_budget is not None:
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        return types.GenerateContentConfig(**kw)

    @staticmethod
    def _retryable(e):
        code = getattr(e, "code", None)
        name = type(e).__name__.lower()
        return code in (408, 429, 500, 502, 503, 504) or "timeout" in name or isinstance(e, httpx.TransportError)

    def generate(self, messages):
        system, user = split_messages(messages)
        cfg = self._config(system)

        def call():
            try:
                return self._client().models.generate_content(model=self.model, contents=user, config=cfg)
            except Exception as e:
                if self._retryable(e):
                    raise Retry(f"{type(e).__name__}: {str(e)[:200]}")
                raise
        try:
            r = with_retry(call)
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:300]}"
            if getattr(e, "code", None) == 400 and "exceeds the maximum number of tokens" in str(e):
                msg = "context_overflow: " + msg      # Gemini: "input token count (N) exceeds the maximum number of tokens allowed (M)"
            return Reply(error=msg)
        cand = (r.candidates or [None])[0]
        parts = ((cand.content.parts if cand and cand.content else None) or [])
        fin = str(cand.finish_reason).split(".")[-1] if cand and cand.finish_reason else None
        u = r.usage_metadata
        return Reply(text="".join(p.text or "" for p in parts if not p.thought),
                     usage=_vertex_usage(getattr(u, "prompt_token_count", None), getattr(u, "candidates_token_count", None),
                                         getattr(u, "thoughts_token_count", None), getattr(u, "total_token_count", None)),
                     finish_reason=fin)

    # -- batch: JSONL to a GCS bucket, one Vertex batch job, results joined back by request hash.
    def _gcloud_cp(self, *args):
        subprocess.run(["gcloud", "storage", "cp", *args], check=True)

    def batch_submit(self, items, workdir):
        assert self.bucket, "set M2W_GCS_BUCKET (a GCS bucket the project can write to)"
        from google.genai import types
        os.makedirs(workdir, exist_ok=True)
        hashes, lines = {}, []
        for key, messages in items:
            system, user = split_messages(messages)
            hashes[key] = request_hash(system, user)
            lines.append({"request": {"contents": [{"role": "user", "parts": [{"text": user}]}],
                                      "systemInstruction": {"parts": [{"text": system}]},
                                      "generationConfig": self._gen_config()}})
        assert len(set(hashes.values())) == len(hashes), "duplicate prompts: cannot join results back"
        local = os.path.join(workdir, "vertex_input.jsonl")
        with open(local, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        base = f"gs://{self.bucket}/m2w/{self.model}/{os.path.basename(os.path.abspath(workdir))}-{int(time.time())}"
        info = {"job_id": None, "gcs_out": base + "/output/", "model": self.model, "hashes": hashes}
        _write_json(os.path.join(workdir, self.JOB_FILE), info)    # before the paid call: no double submit
        self._gcloud_cp(local, base + "/input.jsonl")
        job = self._client().batches.create(
            model=self.model, src=base + "/input.jsonl",
            config=types.CreateBatchJobConfig(display_name="m2w-" + os.path.basename(base), dest=base + "/output/"))
        _write_json(os.path.join(workdir, self.JOB_FILE), {**info, "job_id": job.name})
        return job.name

    def batch_collect(self, job_id, workdir):
        info = _read_json(os.path.join(workdir, self.JOB_FILE))
        state = str(self._client().batches.get(name=job_id).state)
        if any(s in state for s in ("FAILED", "CANCELLED", "EXPIRED")):
            raise RuntimeError(f"batch job ended: {state}")
        if not any(s in state for s in ("SUCCEEDED", "PARTIALLY")):
            return None
        tmp = tempfile.mkdtemp(prefix="m2w_vx_")
        self._gcloud_cp("-r", info["gcs_out"].rstrip("/") + "/*", tmp)
        by_hash = {}
        for root, _, files in os.walk(tmp):
            for fn in files:
                if fn.endswith(".jsonl"):
                    for line in open(os.path.join(root, fn), encoding="utf-8"):
                        if line.strip():
                            row = json.loads(line)
                            rq = row["request"]
                            by_hash[request_hash(rq["systemInstruction"]["parts"][0]["text"],
                                                 rq["contents"][0]["parts"][0]["text"])] = row
        return {key: self._parse_batch_row(by_hash.get(h)) for key, h in info["hashes"].items()}

    @staticmethod
    def _parse_batch_row(row):
        resp = (row or {}).get("response")
        if not resp:
            return Reply(error="missing from batch output" if row is None else str(row.get("status"))[:300])
        cand = (resp.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        um = resp.get("usageMetadata") or {}
        return Reply(text="".join(p.get("text", "") for p in parts if not p.get("thought")),
                     usage=_vertex_usage(um.get("promptTokenCount"), um.get("candidatesTokenCount"),
                                         um.get("thoughtsTokenCount"), um.get("totalTokenCount")),
                     finish_reason=cand.get("finishReason"))


def _vertex_usage(prompt, out, thoughts, total):
    if thoughts is None and None not in (total, prompt, out):
        thoughts = max(0, total - prompt - out)    # some responses only give the total
    return {"prompt_tokens": prompt, "output_tokens": out or 0, "thinking_tokens": thoughts or 0,
            "total_tokens": total}


# ----------------------------------------------------------------------------- OpenAI-style APIs

class OpenAIClient:
    """Any OpenAI-compatible chat-completions API. Settings: temperature 0, 8192 max tokens, strict
    JSON schema from openrouter_schema(). `response_format`: "json_schema" (default),
    "json_object" or None. `extra` is merged into the request body (provider-specific fields)."""

    def __init__(self, model, base_url, api_key_env, temperature=0.0, max_tokens=8192,
                 response_format="json_schema", extra=None, timeout_s=300):
        self.model, self.url = model, base_url.rstrip("/") + "/chat/completions"
        self.temperature, self.max_tokens = temperature, max_tokens
        self.response_format, self.extra = response_format, dict(extra or {})
        self.key_env, self.timeout_s = api_key_env, timeout_s
        if not os.environ.get(api_key_env):
            raise RuntimeError(f"environment variable {api_key_env} is not set (put it in .env)")
        # OpenAI strict JSON schema: every property must be listed as required.
        self.all_required = model.startswith("openai/") or "api.openai.com" in base_url
        self._http = None

    def _headers(self):
        return {"Authorization": f"Bearer {os.environ[self.key_env]}"}

    def _session(self):
        if self._http is None:
            self._http = httpx.Client(timeout=self.timeout_s, headers=self._headers())
        return self._http

    JOB_FILE = "batch_job.json"

    def _schema(self):
        s = openrouter_schema()
        if self.all_required:
            s["required"] = list(s["properties"])
        return s

    def request_body(self, messages):
        """The JSON body sent for one request."""
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens}
        if self.response_format == "json_schema":
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "web_action", "strict": True, "schema": self._schema()}}
        elif self.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        body.update(self.extra)
        return body

    def generate(self, messages):
        body = self.request_body(messages)

        def call():
            try:
                r = self._session().post(self.url, json=body)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                raise Retry(f"{type(e).__name__}: {e}")
            if r.status_code == 429 or r.status_code >= 500:
                raise Retry(f"HTTP {r.status_code}: {r.text[:200]}")
            if r.status_code >= 400:
                return r.status_code, r.text
            d = r.json()
            if "error" in d and "choices" not in d:      # OpenRouter sometimes answers 200 with an error
                if ((d["error"] or {}).get("code")) in (408, 429, 502, 503, 504):
                    raise Retry(str(d["error"])[:200])
                return 200, json.dumps(d)
            return 200, d
        try:
            code, d = with_retry(call)
        except Exception as e:
            return Reply(error=f"{type(e).__name__}: {str(e)[:300]}")
        if not isinstance(d, dict) or "choices" not in d:
            low = str(d).lower()
            if code == 400 and any(w in low for w in ("context", "maximum", "too long", "token limit")) \
                    and "response_format" not in low and "schema" not in low:
                return Reply(error="context_overflow: " + str(d)[:300])
            return Reply(error=f"HTTP {code}: {str(d)[:300]}")
        return self.parse_body(d)

    @staticmethod
    def parse_body(d):
        """Reply from one chat-completions response dict."""
        ch = d["choices"][0]
        u = d.get("usage") or {}
        return Reply(text=(ch.get("message") or {}).get("content") or "",
                     usage={"prompt_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                            "thinking_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                            "total_tokens": u.get("total_tokens"), "cost_usd": u.get("cost")},
                     finish_reason=ch.get("finish_reason"),
                     meta={"provider": d.get("provider"), "id": d.get("id")})

    def batch_submit(self, items, workdir):
        raise NotImplementedError("batch is not available for the generic 'openai' provider "
                                  "(each vendor's batch API differs); use provider 'openrouter' or 'vertex'")

    batch_collect = batch_submit


class OpenRouterClient(OpenAIClient):
    """OpenRouter. Extra opts: `provider` (pin, e.g. {"order": ["deepinfra"], "allow_fallbacks":
    False}), `reasoning` (default {"enabled": False}; None sends nothing; {"effort": "minimal"} for
    models that cannot switch it off), `batch_provider` (top-level provider of a batch).
    Usage cost is requested and returned as usage["cost_usd"]."""
    API = "https://openrouter.ai/api/v1"
    JOB_FILE = "openrouter_job.json"
    FINAL = {"completed", "failed", "expired", "cancelled"}

    def __init__(self, model, provider=None, reasoning=False, batch_provider=None, extra=None, **kw):
        assert ":free" not in model, "do not use :free models (rate-limited)"
        extra = dict(extra or {})
        extra["usage"] = {"include": True}
        if reasoning is False:                       # False = default (off); None = send nothing
            reasoning = {"enabled": False}
        if reasoning is not None:
            extra["reasoning"] = reasoning
        if provider:
            extra["provider"] = provider
        super().__init__(model, self.API, "OPENROUTER_API_KEY", extra=extra, **kw)
        self.batch_provider = batch_provider

    def batch_submit(self, items, workdir):
        keymap = {key: f"s{i:05d}" for i, (key, _) in enumerate(items)}   # short ids (some hosts cap at 64)
        payload = {"endpoint": "/v1/chat/completions", "model": self.model, "completion_window": "24h"}
        if self.batch_provider:
            payload["provider"] = {"only": [self.batch_provider], "allow_fallbacks": False}
        payload["requests"] = [{"custom_id": keymap[k], "body": self.request_body(m)} for k, m in items]
        job_file = os.path.join(workdir, self.JOB_FILE)
        info = {"job_id": None, "model": self.model, "custom_ids": keymap}
        _write_json(job_file, info)                  # before the paid call: no double submit
        r = httpx.post(self.API + "/batches", timeout=600, headers=self._headers(),
                       content=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        if r.status_code != 202:
            os.remove(job_file)                      # the server said no: safe to submit again
            raise RuntimeError(f"batch submit failed: HTTP {r.status_code}: {r.text[:300]}")
        _write_json(job_file, {**info, "job_id": r.json()["id"]})
        return r.json()["id"]

    def batch_collect(self, job_id, workdir):
        r = httpx.get(f"{self.API}/batches/{job_id}", headers=self._headers(), timeout=600)
        if r.status_code == 200:
            b = r.json()
            if not (b["status"] in self.FINAL and (b["status"] != "completed" or b.get("results") is not None)):
                return None
        elif r.status_code == 429 or r.status_code >= 500:
            return None
        else:
            raise RuntimeError(f"batch poll failed: HTTP {r.status_code}: {r.text[:300]}")
        _write_json(os.path.join(workdir, "openrouter_batch_raw.json"), b)
        if b["status"] != "completed":
            raise RuntimeError(f"batch ended {b['status']}: {b.get('error')}")
        res = {x["custom_id"]: x for x in b["results"]}
        keymap = _read_json(os.path.join(workdir, self.JOB_FILE))["custom_ids"]
        out = {}
        for key, cid in keymap.items():
            x = res.get(cid) or {}
            d = None if x.get("error") else (x.get("response") or {}).get("body")
            if isinstance(d, dict) and d.get("choices"):
                out[key] = self.parse_body(d)
                out[key].meta.setdefault("provider", b.get("provider"))
            else:
                out[key] = Reply(error=json.dumps(x.get("error") or x.get("response") or "missing from results")[:400])
        return out


# ----------------------------------------------------------------------------- factory

def make_client(kind, model, /, **opts):
    """kind: "vertex", "openrouter" or "openai" (needs base_url and api_key_env). Other
    opts are the settings of that client class (temperature, max_tokens, ...)."""
    if kind == "vertex":
        return VertexClient(model, **opts)
    if kind == "openrouter":
        return OpenRouterClient(model, **opts)
    if kind == "openai":
        return OpenAIClient(model, **opts)
    raise ValueError(f"unknown provider {kind!r} (vertex, openrouter, openai)")
