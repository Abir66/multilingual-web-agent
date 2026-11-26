"""ours (new file): model callers for the X-WebAgentBench `direct` method: OpenRouter (any model) and Vertex AI (Gemini).
Same prompts / history handling as upstream gpt_generator (direct mode). Adds:
 - hard cap of XWAB_STEP_CAP model calls per episode (default 40) -> returns the text 'CAPPED' (no call)
 - every call appended to XWAB_STEP_LOG (jsonl, flushed) and to XWAB_USAGE_LOG
 - money guard XWAB_MAX_USD (sum of cost in the usage log, incl. earlier runs of the same folder): process exits (code 3)
 - wall-clock timeout per call + max 5 tries with backoff on timeouts/429/5xx, all logged
 - temperature 0 and seed 1 on every call
Secrets: OpenRouter key from env OPENROUTER_API_KEY (fallback: the file /dev/shm/or_key).
Vertex: project GOOGLE_CLOUD_PROJECT, location GOOGLE_CLOUD_LOCATION (default global); access token from the file XWAB_TOKEN_FILE
(read at every call) or, if there is no such file, from `gcloud auth application-default print-access-token`."""
import os, json, time, random, subprocess, requests
from WebShop_prompt import get_base_prompt

CAP = int(os.environ.get('XWAB_STEP_CAP', '40'))   # ours: step cap (model calls per episode)
MAX_USD = float(os.environ.get('XWAB_MAX_USD', '0'))
TIMEOUT = float(os.environ.get('XWAB_TIMEOUT', '120'))
MAX_TRIES = 5
USAGE_LOG = os.environ.get('XWAB_USAGE_LOG', 'usage_log.jsonl')
STEP_LOG = os.environ.get('XWAB_STEP_LOG', 'steps.jsonl')
OR_MODEL = os.environ.get('OR_MODEL', 'qwen/qwen3.6-35b-a3b')
OR_PROVIDER = os.environ.get('XWAB_OR_PROVIDER', 'deepinfra/fp8')   # endpoint tag, no fallbacks; '' = no provider pin
VX_MODEL = os.environ.get('VX_MODEL', 'gemini-3.8-flash')
VX_PRICE = (0.75, 3.75)   # USD per 1M in / out (out includes thinking), global, intro price to 2026-12-31
TOKEN_FILE = os.environ.get('XWAB_TOKEN_FILE', '/dev/shm/gcp_token')
VX_PROJECT = os.environ.get('GOOGLE_CLOUD_PROJECT', '')   # ours: was hard-coded
VX_LOCATION = os.environ.get('GOOGLE_CLOUD_LOCATION', 'global')
OR_KEY_FILE = '/dev/shm/or_key'
STATE = {'task': None, 'cost': None, 'lang': None}

def set_task(task, lang):
    STATE['task'] = task; STATE['lang'] = lang

def _cost_so_far():
    if STATE['cost'] is None:
        s = 0.0
        try:
            for l in open(USAGE_LOG):
                try: s += float(json.loads(l).get('cost') or 0)
                except Exception: pass
        except FileNotFoundError: pass
        STATE['cost'] = s
    return STATE['cost']

def _append(path, rec):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()

def _guard():
    if MAX_USD and _cost_so_far() >= MAX_USD:
        _append(STEP_LOG, {'event': 'MONEY_STOP', 'cost': STATE['cost'], 'limit': MAX_USD, 't': time.time()})
        print(f'MONEY_STOP cost={STATE["cost"]:.4f} limit={MAX_USD}', flush=True)
        os._exit(3)

def _rate_wait():
    """ours: shared limiter across all processes on the machine: at most XWAB_RPM calls/min (we used 17 for gpt-6-luna, whose OpenRouter limit was 20/min)."""
    rpm = float(os.environ.get('XWAB_RPM', '0'))
    if not rpm: return
    import fcntl
    gap = 60.0 / rpm
    with open('/tmp/xwab_ratelimit', 'a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0); txt = f.read().strip()
        last = float(txt) if txt else 0.0
        now = time.time(); t = max(now, last + gap)
        f.seek(0); f.truncate(); f.write(str(t)); f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)
    if t > now: time.sleep(t - now)

def _or_key():
    key = os.environ.get('OPENROUTER_API_KEY')
    if key: return key
    return open(OR_KEY_FILE).read().strip()   # ours: old fallback (key on a RAM disk)

def _vx_token():
    if os.path.exists(TOKEN_FILE): return open(TOKEN_FILE).read().strip()
    return subprocess.check_output(['gcloud', 'auth', 'application-default', 'print-access-token'], text=True).strip()

def _call_or(history):
    _rate_wait()
    msgs = history
    if os.environ.get('XWAB_OR_ASSIST_ROLE') == '1':   # ours: Gemini via OpenRouter. The Vertex call sent replies as role 'model'; a 'system' role would be merged into the system instruction
        msgs = [history[0]] + [{'role': 'assistant' if m['role'] == 'system' else m['role'], 'content': m['content']} for m in history[1:]]
    body = {'model': OR_MODEL, 'messages': msgs, 'max_tokens': int(os.environ.get('XWAB_MAX_TOKENS', '4096')), 'stream': False,   # ours: max tokens from env
            'temperature': 0, 'seed': 1,   # ours: temp0 / seed
            'reasoning': json.loads(os.environ.get('XWAB_OR_REASONING', '{"enabled": false}')),   # ours: thinking off by default; on for the thinking runs; gpt-6-luna: {"effort":"minimal"}
            'usage': {'include': True}}
    if OR_PROVIDER: body['provider'] = {'order': [OR_PROVIDER], 'allow_fallbacks': False}
    r = requests.post('https://openrouter.ai/api/v1/chat/completions', json=body, timeout=TIMEOUT,
                      headers={'Authorization': 'Bearer ' + _or_key()})
    return r, lambda j: _parse_or(j)

def _parse_or(j):
    u = j.get('usage') or {}
    ch = j['choices'][0]
    return (ch['message'].get('content') or '', dict(prompt_tokens=u.get('prompt_tokens'), completion_tokens=u.get('completion_tokens'),
            cost=u.get('cost'), finish=ch.get('finish_reason'), provider=j.get('provider'),
            reasoning_tokens=(u.get('completion_tokens_details') or {}).get('reasoning_tokens')))

def _call_vx(history):
    token = _vx_token()
    sysmsg = history[0]['content']
    contents = []
    for m in history[1:]:
        role = 'user' if m['role'] == 'user' else 'model'   # replies are stored with role 'system' upstream
        if contents and contents[-1]['role'] == role:
            contents[-1]['parts'][0]['text'] += '\n' + m['content']
        else:
            contents.append({'role': role, 'parts': [{'text': m['content']}]})
    body = {'systemInstruction': {'parts': [{'text': sysmsg}]}, 'contents': contents,
            'generationConfig': {'temperature': 0, 'seed': 1, 'maxOutputTokens': 4096,
                                 'thinkingConfig': json.loads(os.environ.get('XWAB_VX_THINKING', '{"thinkingBudget": 0}'))}}
    assert VX_PROJECT, 'set GOOGLE_CLOUD_PROJECT'
    host = 'aiplatform.googleapis.com' if VX_LOCATION == 'global' else f'{VX_LOCATION}-aiplatform.googleapis.com'
    url = f'https://{host}/v1/projects/{VX_PROJECT}/locations/{VX_LOCATION}/publishers/google/models/{VX_MODEL}:generateContent'
    r = requests.post(url, json=body, timeout=TIMEOUT, headers={'Authorization': 'Bearer ' + token, 'x-goog-user-project': VX_PROJECT})
    return r, _parse_vx

def _parse_vx(j):
    c = j['candidates'][0] if j.get('candidates') else {}
    parts = (c.get('content') or {}).get('parts') or []
    text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
    u = j.get('usageMetadata') or {}
    pt = u.get('promptTokenCount') or 0
    ot = (u.get('candidatesTokenCount') or 0) + (u.get('thoughtsTokenCount') or 0)
    cost = (pt * VX_PRICE[0] + ot * VX_PRICE[1]) / 1e6   # full price, cached-token discount ignored (conservative)
    return text, dict(prompt_tokens=pt, completion_tokens=u.get('candidatesTokenCount'), thinking_tokens=u.get('thoughtsTokenCount'),
                      cached_tokens=u.get('cachedContentTokenCount'), cost=cost, finish=c.get('finishReason'))

def _generate(caller, history, text, language):
    if history == []:
        history = [{'role': 'system', 'content': get_base_prompt(language)}, {'role': 'user', 'content': text}]
    else:
        history.append({'role': 'user', 'content': text})
    n_calls = sum(1 for m in history[1:] if m['role'] == 'system')
    step = n_calls + 1
    if n_calls >= CAP:
        history.append({'role': 'system', 'content': 'CAPPED'})
        _append(STEP_LOG, {'event': 'CAPPED', 'task': STATE['task'], 'lang': language, 'step': step, 't': time.time()})
        return 'CAPPED', history
    _guard()
    message, info, tries = 'API_FAILURE', {}, []
    for attempt in range(1, MAX_TRIES + 1):
        t0 = time.time(); rec = {'t': t0, 'lang': language, 'task': STATE['task'], 'step': step, 'attempt': attempt, 'n_msgs': len(history)}
        wait = 0
        try:
            r, parse = caller(history)
            rec['status'] = r.status_code; rec['latency'] = round(time.time() - t0, 2)
            if r.status_code == 200:
                j = r.json()
                try:
                    message, info = parse(j)
                    rec.update({k: v for k, v in info.items()})
                    STATE['cost'] = _cost_so_far() + float(info.get('cost') or 0)
                    _append(USAGE_LOG, rec); tries.append(attempt); break
                except Exception as e:
                    rec['error'] = 'parse ' + repr(e)[:200] + ' ' + r.text[:200]; wait = 2 ** attempt
            elif r.status_code in (429, 500, 502, 503, 504, 408) or r.status_code >= 500:
                rec['error'] = f'HTTP {r.status_code} ' + r.text[:200]
                ra = r.headers.get('retry-after'); wait = float(ra) if ra and ra.replace('.', '').isdigit() else 2 ** attempt * 2
            else:
                rec['error'] = f'HTTP {r.status_code} ' + r.text[:300]; wait = 0 if r.status_code != 401 else 5   # 401: token may be refreshing
                if r.status_code != 401: _append(USAGE_LOG, rec); break
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            rec['error'] = type(e).__name__ + ' ' + str(e)[:150]; rec['latency'] = round(time.time() - t0, 2); wait = 2 ** attempt * 2
        except Exception as e:
            rec['error'] = 'other ' + repr(e)[:200]; wait = 2 ** attempt
        _append(USAGE_LOG, rec)
        if attempt < MAX_TRIES: time.sleep(wait + random.random())
    history.append({'role': 'system', 'content': message})
    _append(STEP_LOG, {'event': 'step', 'task': STATE['task'], 'lang': language, 'step': step, 'observation': text,
                       'response': message, 'attempts': rec.get('attempt'), **{k: v for k, v in info.items()}, 't': time.time()})
    return message, history

def openrouter_generator(text, history=[], language='en', mode='direct'):
    assert mode == 'direct'
    return _generate(_call_or, history, text, language)

def vertex_generator(text, history=[], language='en', mode='direct'):
    assert mode == 'direct'
    return _generate(_call_vx, history, text, language)
