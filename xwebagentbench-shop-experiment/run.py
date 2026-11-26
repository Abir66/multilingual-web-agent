"""Run the shopping agent on the 47 shop requests, in one or more languages.

Example (needs the shop site running, see README):
  python run.py --model deepseek/deepseek-v4.1-flash-1017 --host deepinfra/fp8 --reasoning off --langs en hi --out runs

Results go to <out>/<model name>/<setting>/<language>/. A finished request is skipped when you run again.
"""
import argparse, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LANGS = ['en', 'hi', 'zh', 'ru', 'es']

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--model', required=True, help='full model id, e.g. openai/gpt-6-luna (OpenRouter) or gemini-3.8-flash (Vertex)')
p.add_argument('--api', choices=['openrouter', 'vertex'], default='openrouter', help='where the model is called (default openrouter)')
p.add_argument('--host', default='', help='OpenRouter only: force one hosting company, e.g. deepinfra/fp8 (default: any)')
p.add_argument('--reasoning', choices=['off', 'minimal', 'on'], help='OpenRouter only: whether the model thinks before answering (default: the model decides)')
p.add_argument('--max-tokens', help='longest answer in tokens (default 4096)')
p.add_argument('--rules', choices=['benchmark', 'relaxed'], default='benchmark',
               help='benchmark: a wrong action ends the request with score 0. relaxed: a wrong action is ignored and the agent goes on')
p.add_argument('--prompt', choices=['plain', 'page-language'], default='plain',
               help='page-language adds one sentence: "Write your search text in the language of the page."')
p.add_argument('--resume-from', help='folder of earlier benchmark-rules runs: replay the requests they ended early, then go on with relaxed rules')
p.add_argument('--fix-option-encoding', choices=['on', 'off'], default='off', help='encode the characters % # ? in product options (they break the page address)')
p.add_argument('--assistant-role', action='store_true', help='send the agent replies as "assistant" messages (needed for Gemini on OpenRouter when resuming)')
p.add_argument('--langs', nargs='+', choices=LANGS, default=['en'], help='languages to run, e.g. --langs en hi zh ru es')
p.add_argument('--max-usd', help='stop a language run at this logged cost (default: 0.60 benchmark, 1.0 resumed, 1.5 relaxed)')
p.add_argument('--limit', type=int, default=47, help='number of requests per language (default 47 = all)')
p.add_argument('--calls-per-minute', help='keep under this many model calls per minute (default: no limit)')
p.add_argument('--out', default='runs', help='output folder (default runs)')
args = p.parse_args()

# ---- names ----
model_name = args.model.split('/')[-1]            # google/gemini-3.8-flash -> gemini-3.8-flash
model_name = re.sub(r'-\d{4}$', '', model_name)   # drop a date tag like -1017 (same folder names as the published runs)
if args.resume_from:
    setting = 'relaxed-resumed'
elif args.rules == 'relaxed' and args.reasoning == 'on':
    setting = 'thinking-relaxed'
elif args.rules == 'relaxed':
    setting = 'relaxed'
elif args.prompt == 'page-language':
    setting = 'benchmark-rules-page-language-prompt'
else:
    setting = 'benchmark-rules'

# ---- secrets from .env ----
env = dict(os.environ)
if os.path.exists(f'{HERE}/.env'):
    for line in open(f'{HERE}/.env'):
        if '=' in line and not line.startswith('#'):
            k, v = line.strip().split('=', 1)
            env[k] = v
if args.api == 'openrouter':
    key_file_ok = os.path.exists('/dev/shm/or_key') and os.path.getsize('/dev/shm/or_key') > 0
    if not env.get('OPENROUTER_API_KEY') and not key_file_ok:
        sys.exit('OPENROUTER_API_KEY is not set (put it in .env)')
else:
    if not env.get('GOOGLE_CLOUD_PROJECT'):
        sys.exit('GOOGLE_CLOUD_PROJECT is not set (put it in .env)')
    has_token_file = os.path.exists(env.get('XWAB_TOKEN_FILE', '/dev/shm/gcp_token')) and os.path.getsize(env.get('XWAB_TOKEN_FILE', '/dev/shm/gcp_token')) > 0
    if not has_token_file and subprocess.run('gcloud auth application-default print-access-token', shell=True, capture_output=True).returncode != 0:
        sys.exit('no Vertex token: run gcloud auth application-default login (or set XWAB_TOKEN_FILE)')

# ---- clear settings left over in your shell, so they cannot sneak in ----
for name in ['XWAB_LENIENT', 'XWAB_PROMPT_LINE', 'XWAB_FIX_HASH', 'XWAB_OR_ASSIST_ROLE', 'XWAB_RESUME_FILE', 'XWAB_SITE_FIXED_LOG',
             'XWAB_MAX_TOKENS', 'XWAB_OR_REASONING', 'XWAB_OR_PROVIDER', 'XWAB_RPM', 'XWAB_VX_THINKING', 'OR_MODEL', 'VX_MODEL', 'XWAB_TASK_IDS']:
    env.pop(name, None)
site_fixed_log = os.environ.get('XWAB_SITE_FIXED_LOG') or f'{HERE}/fixed_log.jsonl'   # where the site writes one line per purchase

# ---- which model, and how ----
if args.api == 'vertex':
    backend = 'xwab-vertex'
    env['VX_MODEL'] = args.model                                    # Gemini model name on Vertex AI
else:
    backend = 'xwab-or'
    env['OR_MODEL'] = args.model                                    # model id on OpenRouter
    env['XWAB_OR_PROVIDER'] = args.host                             # hosting company to force ('' = any)
    if args.reasoning == 'off': env['XWAB_OR_REASONING'] = '{"enabled": false}'      # model does not think first
    if args.reasoning == 'minimal': env['XWAB_OR_REASONING'] = '{"effort": "minimal"}'  # model thinks as little as possible
    if args.reasoning == 'on': env['XWAB_OR_REASONING'] = '{"enabled": true}'        # model may think before answering
if args.max_tokens: env['XWAB_MAX_TOKENS'] = args.max_tokens         # longest answer allowed
if args.calls_per_minute: env['XWAB_RPM'] = args.calls_per_minute    # slow down to stay under the host's rate limit
if args.assistant_role: env['XWAB_OR_ASSIST_ROLE'] = '1'             # send agent replies as "assistant" messages

# ---- rules and prompt ----
if args.rules == 'relaxed' and not args.resume_from:
    env['XWAB_LENIENT'] = '1'                                        # a wrong action is ignored, the agent keeps going
if args.prompt == 'page-language':
    env['XWAB_PROMPT_LINE'] = '1'                                    # adds "Write your search text in the language of the page."
if args.fix_option_encoding == 'on':
    env['XWAB_FIX_HASH'] = '1'                                       # encode % # ? in product options
if args.resume_from:
    # pick, from the earlier benchmark-rules runs, the requests the benchmark rules ended early, with their full history
    pairs = json.load(open(f'{HERE}/tasks/pairs5.json'))             # the 47 matched requests, one id per language
    ended_early = ('invalid_action', 'research_limit', 'click_error')
    kept = []
    for lang in LANGS:
        path = f'{args.resume_from}/{model_name}/benchmark-rules/{lang}/episodes.jsonl'
        if not os.path.exists(path):
            sys.exit(f'missing {path}: --resume-from needs benchmark-rules runs of this model in all 5 languages')
        episodes = {}
        for line in open(path, encoding='utf-8'):
            e = json.loads(line)
            episodes[e['task']] = e
        for pair in pairs:
            if pair[lang] not in episodes:
                sys.exit(f'{model_name} {lang}: request {pair[lang]} has no episode (run all 47 requests first)')
            e = episodes[pair[lang]]
            if e['end'] in ended_early:
                kept.append(dict(model=model_name, lang=lang, task=e['task'], en_task=pair['en'], old_end=e['end'],
                                 old_reward=e['reward'], old_n_calls=e['n_calls'], history=e['history']))
    os.makedirs(f'{HERE}/inputs', exist_ok=True)
    resume_file = f'{HERE}/inputs/{model_name}.jsonl'
    with open(resume_file, 'w', encoding='utf-8') as f:
        for r in kept: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{model_name}: {len(kept)} early-ended requests will be replayed and continued')
    env['XWAB_RESUME_FILE'] = resume_file                            # earlier runs to replay, then continue live
    env['XWAB_SITE_FIXED_LOG'] = site_fixed_log                      # site log of purchases (used to score the fixed reward)

# ---- limits ----
if args.max_usd: env['XWAB_MAX_USD'] = args.max_usd                  # stop when the logged cost reaches this
elif setting == 'relaxed-resumed': env['XWAB_MAX_USD'] = '1.0'
elif setting in ('benchmark-rules', 'benchmark-rules-page-language-prompt'): env['XWAB_MAX_USD'] = '0.60'
else: env['XWAB_MAX_USD'] = '1.5'
env['XWAB_STEP_CAP'] = env.get('XWAB_STEP_CAP', '40')                # most model calls per request
env['XWAB_TAG'] = re.sub('[^A-Za-z0-9]', '', model_name + setting)   # makes the shop session names unique for this run

# ---- one run per language ----
out = os.path.abspath(args.out)
worst = 0
for lang in args.langs:
    folder = f'{out}/{model_name}/{setting}/{lang}'
    os.makedirs(folder, exist_ok=True)
    env['XWAB_USAGE_LOG'] = f'{folder}/usage_log.jsonl'              # cost of every call
    env['XWAB_STEP_LOG'] = f'{folder}/steps.jsonl'                   # every step, saved as it happens
    env['XWAB_EPISODES'] = f'{folder}/episodes.jsonl'                # one line per finished request
    ids = json.load(open(f'{HERE}/tasks/ids_{lang}.json'))[:args.limit]
    env['XWAB_TASK_IDS'] = json.dumps(ids)                           # the requests to run
    print(f'running {model_name} / {setting} / {lang} -> {folder}')
    with open(f'{folder}/stdout.log', 'a') as so, open(f'{folder}/stderr.log', 'a') as se:
        rc = subprocess.run(['python', 'main.py', '--model', backend, '--method', 'direct', '--language', lang,
                             '--test_n', str(args.limit), '--root_log_path', f'{folder}/saved_log'],
                            cwd=f'{HERE}/Eval', env=env, stdout=so, stderr=se).returncode
        so.write(f'exit={rc}\n')
    worst = worst or rc
sys.exit(worst)
