"""Score the shop runs (multilingual-shop-runs) and print the fixed reward per model x condition x language.

usage: python score.py --runs <path to multilingual-shop-runs> [--out results.csv]      (the published runs)
       python score.py --new <run.sh outdir> [--fixed-log fixed_log.jsonl] [--out results.csv]   (your own run.sh runs)

Reward: 0..1 per request, shown x100 as the mean over the 47 requests. "fixed" = the shop's own score had a bug
that missed some purchases (option text), so for bought episodes we take the re-scored reward from site_logs/.
Gap = mean over requests of (lang fixed reward - EN fixed reward), 95% range = bootstrap (5000 draws, seed 0),
p = two-sided sign test on the non-tied requests, Holm = Holm correction over all gaps of one condition.
Standard library only.
"""
import argparse, csv, json, os, random
from math import comb

LANGS = ['en', 'hi', 'zh', 'ru', 'es']
MODELS = ['gemini-3.8-flash', 'deepseek-v4.1-flash', 'qwen3.6-35b-a3b', 'gpt-6-luna']
CONDS = ['benchmark-rules', 'benchmark-rules-line', 'relaxed-resumed', 'thinking-relaxed']
THINK_CSV = {'deepseek-v4.1-flash': 'shop10/episodes10.csv', 'gemini-3.8-flash': 'shop11/episodes11.csv'}
LUNA = 'gpt-6-luna'


def jl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def rows(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


class Runs:
    def __init__(self, root):
        self.root = root
        self.site = os.path.join(root, 'site_logs')
        # the 47 matched requests: one id per language (pairs5.json lists them in order)
        self.pairs = json.load(open(os.path.join(self.site, 'shop5', 'pairs5.json')))
        # fixed reward of bought episodes: gemini/deepseek/qwen, keyed (model, prompt, lang, English task id)
        self.fx5 = {(r['model'], r['prompt'], r['lang'], int(r['task_en_id'])): float(r['reward_fixed'])
                    for r in rows(os.path.join(self.site, 'shop5', 'rescore_full', 'purchases_fixed.csv'))}
        # fixed reward of bought episodes: luna, keyed (lang, task id); the first log that has an episode wins
        self.fxlu = {}
        for name in ['fixed_log_full.jsonl', 'fixed_log.jsonl']:
            for x in jl(os.path.join(self.site, 'shop6', name)):
                if x['session'].startswith('fixed_lup_'):
                    self.fxlu.setdefault((x['language'], int(x['session'].rsplit('_', 1)[1])), x['reward_fixed'])

    def episodes(self, model, cond, lang):
        return {e['task']: e for e in jl(os.path.join(self.root, 'runs', model, cond, lang, 'episodes.jsonl'))}

    def strict(self, model, prompt):
        """benchmark-rules (prompt 'plain') or benchmark-rules-line ('line') -> {lang: [(original, fixed)] * 47}"""
        cond = 'benchmark-rules' if prompt == 'plain' else 'benchmark-rules-line'
        out = {}
        for lang in LANGS:
            eps = self.episodes(model, cond, lang)
            out[lang] = []
            for p in self.pairs:
                e = eps[p[lang]]
                fixed = e['reward']
                if e['end'] == 'bought':
                    fixed = self.fxlu[(lang, p[lang])] if model == LUNA else self.fx5[(model, prompt, lang, p['en'])]
                out[lang].append((e['reward'], fixed))
        return out

    def resumed(self, model):
        """Strict-killed episodes are replaced by the relaxed resumed ones (shop9); the rest stay as in benchmark-rules."""
        out = self.strict(model, 'plain')
        new = {(r['lang'], int(r['task'])): r for r in rows(os.path.join(self.site, 'shop9', 'episodes9.csv'))
               if r['model'] == model}
        for lang in LANGS:
            for j, p in enumerate(self.pairs):
                r = new.get((lang, p[lang]))
                if r:
                    out[lang][j] = (float(r['new_reward']), float(r['new_reward_fixed']))
        return out

    def thinking(self, model):
        """thinking-relaxed: all 235 episodes run again; the fixed reward is in shop10 / shop11."""
        fx = {(r['lang'], int(r['task'])): float(r['fixed']) for r in rows(os.path.join(self.site, THINK_CSV[model]))}
        out = {}
        for lang in LANGS:
            eps = self.episodes(model, 'thinking-relaxed', lang)
            out[lang] = [(eps[p[lang]]['reward'], fx[(lang, p[lang])]) for p in self.pairs]
        return out

    def get(self, model, cond):
        if cond == 'benchmark-rules': return self.strict(model, 'plain')
        if cond == 'benchmark-rules-line': return self.strict(model, 'line')
        if cond == 'relaxed-resumed': return self.resumed(model)
        return self.thinking(model)


CODE = {'plain': 'a', 'line': 'b', 'resume': 'c', 'think': 'd'}   # run.sh folder -> condition letter (it is also in the site session id)


def fresh(out, fixed_log):
    """Your own run.sh output <out>/<model>/<plain|line|resume|think>/<lang>/episodes.jsonl. Fixed reward of a bought episode = the site's
    fixed log line for session fixed_<tag>_<task> (tag = model name without non-letters + condition letter, as in run.sh).
    Resumed (c): the early-ended plain episodes are replaced by the resumed ones. Only requests present in all 5 languages are used."""
    pairs = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tasks', 'pairs5.json')))
    log = {}
    for x in (jl(fixed_log) if os.path.exists(fixed_log) else []):
        log[(x['language'], x['session'].split('/')[-1])] = x['reward_fixed']
    res = {}
    for model in sorted(os.listdir(out)):
        for folder in ['plain', 'line', 'resume', 'think']:
            def load(f):
                return {l: {e['task']: e for e in jl(p)} if os.path.exists(p := os.path.join(out, model, f, l, 'episodes.jsonl')) else {} for l in LANGS}
            eps = load(folder)
            if folder == 'resume' and any(eps.values()):
                base = load('plain'); eps = {l: {**base[l], **eps[l]} for l in LANGS}
            tag = ''.join(c for c in model if c.isalnum()) + CODE[folder]
            keep = [p for p in pairs if all(p[l] in eps[l] for l in LANGS)]
            if not keep: continue
            res[(model, folder)] = {l: [(eps[l][p[l]]['reward'], eps[l][p[l]].get('reward_fixed') if folder == 'resume' and eps[l][p[l]].get('reward_fixed') is not None
                                    else log.get((l, f"fixed_{tag}_{p[l]}"), eps[l][p[l]]['reward'])) for p in keep] for l in LANGS}
    return res


def mean(x):
    return sum(x) / len(x)


def boot_ci(x, n=5000, seed=0):
    rng = random.Random(seed)
    k = len(x)
    ms = sorted(sum(x[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def sign_test(x):
    better, worse = sum(v > 0 for v in x), sum(v < 0 for v in x)
    n, k = better + worse, min(better, worse)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return better, worse, p


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [None] * len(ps), 0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', help='path to multilingual-shop-runs (published runs)')
    ap.add_argument('--new', help='run.sh output folder (your own runs)')
    ap.add_argument('--fixed-log', default='fixed_log.jsonl', help='site log of purchases, for --new')
    ap.add_argument('--out', help='write all rows to this csv')
    args = ap.parse_args()
    assert args.runs or args.new, 'give --runs or --new'
    runs = Runs(args.runs) if args.runs else None
    mine = fresh(args.new, args.fixed_log) if args.new else {}
    header = ['model', 'condition', 'lang', 'n', 'fixed_x100', 'original_x100', 'gap_x100', 'ci_lo', 'ci_hi',
              'n_better', 'n_worse', 'n_ties', 'p_sign', 'p_holm']
    table = []
    for cond in (CONDS if runs else ['plain', 'line', 'resume', 'think']):
        block = []  # Holm is over all gaps of one condition
        for model in (MODELS if runs else sorted({m for m, c in mine if c == cond})):
            if runs and not os.path.isdir(os.path.join(args.runs, 'runs', model, cond)): continue
            d = runs.get(model, cond) if runs else mine[(model, cond)]
            for lang in LANGS:
                orig = [a for a, b in d[lang]]
                fixed = [b for a, b in d[lang]]
                row = dict(model=model, condition=cond, lang=lang, n=len(fixed),
                           fixed_x100=round(100 * mean(fixed), 2), original_x100=round(100 * mean(orig), 2))
                if lang != 'en':
                    gap = [b - e for (a, b), (c, e) in zip(d[lang], d['en'])]
                    lo, hi = boot_ci(gap)
                    w, l, p = sign_test(gap)
                    row.update(gap_x100=round(100 * mean(gap), 2), ci_lo=round(100 * lo, 2), ci_hi=round(100 * hi, 2),
                               n_better=w, n_worse=l, n_ties=len(gap) - w - l, p_sign=round(p, 5))
                block.append(row)
        gaps = [r for r in block if 'p_sign' in r]
        for r, h in zip(gaps, holm([r['p_sign'] for r in gaps])): r['p_holm'] = round(h, 5)
        table += block
    print(f"{'model':20} {'condition':21} {'lang':4} {'fixed':>6} {'orig':>6} {'gap':>7}  {'95% range':>16} {'p':>8} {'Holm':>8}")
    for r in table:
        gap = '' if 'p_sign' not in r else f"{r['gap_x100']:7.2f}  {r['ci_lo']:7.2f} {r['ci_hi']:7.2f} {r['p_sign']:8.5f} {r['p_holm']:8.5f}"
        print(f"{r['model']:20} {r['condition']:21} {r['lang']:4} {r['fixed_x100']:6.2f} {r['original_x100']:6.2f} {gap}")
    if args.out:
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, header, restval='')
            w.writeheader(); w.writerows(table)


if __name__ == '__main__':
    main()
