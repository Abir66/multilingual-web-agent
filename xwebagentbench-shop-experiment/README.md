# X-WebAgentBench shop experiment (online shop, 5 languages)
A web agent shops on the X-WebAgentBench site in English (en), Hindi (hi), Chinese (zh), Russian (ru)
and Spanish (es): 47 matched requests, the same product and goal in every language (ids in `tasks/`).
It reads page text, then searches, clicks and buys, with at most 40 model calls per request. This
folder is upstream commit 15ad2ab, trimmed to what our runs used, with our changes written in
(marked `# ours:`, listed in `CHANGES.md`).
## Setup
1. Site env: `conda create -n xwebagentbench python=3.8.13 -c conda-forge`, then
   `conda install -c conda-forge faiss-cpu openjdk=11`, `pip install -r requirements.txt`,
   `python -m spacy download en_core_web_lg`. Runner env (Python 3.10): `pip install tqdm requests beautifulsoup4`.
2. Data (about 5 GB, not here): download as in the [upstream README](https://github.com/WPENGxs/X-WebAgentBench#data-prepare), unzip into `data/`.
3. Index (5 languages, about 1.5 min each): `bash build_index.sh`
4. Site (port 3000, about 2 min to load): `bash start_site.sh`
5. `cp .env.example .env`; fill in `OPENROUTER_API_KEY` (and `GOOGLE_CLOUD_PROJECT` for Vertex Gemini).
## Conditions
`bash run.sh <cond> <model> <lang> <outdir> [max_usd] [n_tasks=47]`. All: temperature 0, seed 1, step cap 40.
| cond | rules | prompt | main flags (set by run.sh) | folder |
|---|---|---|---|---|
| a | benchmark: a wrong action ends the request | plain | (none) | `plain` |
| b | benchmark | plain + "Write your search text in the language of the page." | `XWAB_PROMPT_LINE=1` | `line` |
| c | relaxed: note, same page, go on; resumed from a | plain | `XWAB_RESUME_FILE`, `XWAB_SITE_FIXED_LOG` | `resume` |
| d | relaxed, thinking on | plain | `XWAB_LENIENT=1`, `XWAB_OR_REASONING={"enabled": true}`, `XWAB_MAX_TOKENS` 8192 (ds) / 16384 (gem) | `think` |
Pins (aliases in run.sh; `or:<openrouter-id>` and `vertex:<name>` also work, the latter in a, b):
| alias | model | host and setting |
|---|---|---|
| gem | gemini-3.8-flash | a, b: Vertex AI, thinking budget 0. c: OpenRouter `google/gemini-3.8-flash`, provider google-vertex, effort minimal. d: OpenRouter, no provider pin |
| ds | deepseek/deepseek-v4.1-flash-1017 | OpenRouter, provider deepinfra/fp8, thinking off (d: on) |
| qw | qwen/qwen3.6-35b-a3b | OpenRouter, provider deepinfra/fp8 (a, b) |
| lu | openai/gpt-6-luna | OpenRouter, provider openai, effort minimal, 17 calls/min (a, b, c) |

```bash
for L in en hi zh ru es; do bash run.sh a ds $L runs 0.60; done   # plain, all 5 languages, stop at 0.60 USD per call of run.sh (b: same plus the prompt line)
python build_inputs.py runs ds     # for c: needs a for all 5 languages and 47 requests of each model you list; picks requests the benchmark rules ended early
for L in en hi zh ru es; do bash run.sh c ds $L runs 1.0; done   # relaxed, resumed (d: bash run.sh d ds hi runs 1.5)
```
`run.sh` stops at once (exit 2) if the OpenRouter key, the Google project or the Vertex token is missing. It uses the `python` on your PATH (activate the runner env); `start_site.sh --log` writes `user_session_logs/`.
Option-encoding fix (only options with `%`, `#`, `?`): run.sh defaults to the paper settings (off for gem, ds, qw in a, b and for c gem, ds; on for lu, d and c lu). `FIX_HASH=0|1` overrides.
`max_usd` stops a run at that logged cost (exit 3); finished requests are skipped on re-run (a request that failed because of the API is retried).
Known limit (as in the paper runs): in c, a failed step is not undone in the site state, although the model is told "Nothing was performed" (session-tag mismatch in `WebShop_test.py`).
## Scoring
`python score.py --runs <multilingual-shop-runs> [--out results.csv]` (published runs; for your own `run.sh` output: `--new runs --fixed-log fixed_log.jsonl`) prints, per model, condition and language, the mean fixed reward (x100) over the 47 requests, the original reward, and the gap vs EN
with a 95% bootstrap range (5000 draws, seed 0), the sign-test p and the Holm p. It reproduces the paper tables exactly (`--runs` needs `site_logs/` from the run data).
Credit: site, data, prompts and reward are from [X-WebAgentBench](https://github.com/WPENGxs/X-WebAgentBench) (ACL 2025 Findings, MIT licence, kept in `LICENSE`).
