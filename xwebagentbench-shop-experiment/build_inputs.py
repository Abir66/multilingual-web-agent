"""Build the inputs for condition (c), resume. Picks the plain-prompt episodes (condition a) that the benchmark rules ended early
(end = invalid_action / research_limit / click_error) among the 47 matched requests, and writes them, with their full logged history,
to inputs/<model>.jsonl. run.sh c reads these files.
usage: python build_inputs.py <runs_dir> [models=gem,ds,lu]   (e.g. `python build_inputs.py runs ds`; needs condition a for all 5 languages and all 47 requests of each model you list)     (runs_dir = the --outdir you gave run.sh for condition a)
reads  <runs_dir>/<model>/plain/<lang>/episodes.jsonl   and   tasks/pairs5.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = sys.argv[1]
MODELS = (sys.argv[2] if len(sys.argv) > 2 else 'gem,ds,lu').split(',')
LANGS = ['en', 'hi', 'zh', 'ru', 'es']
KILL = ('invalid_action', 'research_limit', 'click_error')
pairs = json.load(open(f'{HERE}/tasks/pairs5.json'))
os.makedirs(f'{HERE}/inputs', exist_ok=True)
for m in MODELS:
    out = []
    for l in LANGS:
        eps = {}
        path = f'{RUNS}/{m}/plain/{l}/episodes.jsonl'
        if not os.path.exists(path): sys.exit(f'missing {path}: run condition a for all 5 languages (47 requests each) for model {m}')
        for x in open(path, encoding='utf-8'):
            e = json.loads(x); eps[e['task']] = e
        for pr in pairs:   # the 47 matched requests
            if pr[l] not in eps: sys.exit(f'{m} {l}: request {pr[l]} has no episode (run all 47 requests)')
            e = eps[pr[l]]
            if e['end'] in KILL:
                H = e['history']
                assert H[0]['role'] == 'system' and all(H[k]['role'] == ('user' if k % 2 else 'system') for k in range(1, len(H))), (m, l, e['task'])
                assert H[-1]['role'] == 'user' and sum(1 for x in H[1:] if x['role'] == 'system') == e['n_calls']
                out.append(dict(model=m, lang=l, task=e['task'], en_task=pr['en'], old_end=e['end'], old_reward=e['reward'],
                                old_n_calls=e['n_calls'], history=H))
    with open(f'{HERE}/inputs/{m}.jsonl', 'w', encoding='utf-8') as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(m, len(out), {l: sum(r['lang'] == l for r in out) for l in LANGS})
