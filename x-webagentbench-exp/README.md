# X-WebAgentBench shop experiment (online shop, 5 languages)
## What it is
An AI agent shops on the X-WebAgentBench site in English, Hindi, Chinese, Russian and Spanish. It gets
47 matched requests (same product, same goal in every language), reads the page text, then searches,
clicks and buys, with at most 40 model calls per request. This is upstream commit 15ad2ab, trimmed to
what we used; our changes are marked `# ours:` and listed in `CHANGES.md`.
## Setup
1. Python environments and the data (about 5 GB, not included): follow the
   [upstream README](https://github.com/WPENGxs/X-WebAgentBench#data-prepare), unzip into `data/`. Extra packages: `pip install -r requirements.txt`.
2. `bash build_index.sh` builds the search index for the 5 languages. `bash start_site.sh` starts the shop on port 3000 (about 2 minutes).
3. `cp .env.example .env` and fill in `OPENROUTER_API_KEY` (and `GOOGLE_CLOUD_PROJECT` if you use Google Vertex).
## Run one experiment
```bash
python run.py --model deepseek/deepseek-v4.1-flash-1017 --host deepinfra/fp8 --reasoning off --langs en hi zh ru es --out runs
```
Options: `--rules benchmark|relaxed` (benchmark: a wrong action ends the request with score 0; relaxed: it is ignored and the agent goes on),
`--prompt plain|page-language` (page-language adds "Write your search text in the language of the page."),
`--reasoning off|minimal|on` (whether the model thinks before answering), `--resume-from <folder>` (redo only the requests benchmark rules ended early),
`--max-usd`, `--limit`, `--calls-per-minute`. Run `python run.py --help` for all. Results: `runs/<model>/<experiment>/<language>/`.
## Reproduce the paper
`bash paper_runs.sh` runs everything (it costs money); or copy single commands from it. Each is commented in plain words.
## Score
`python score.py --runs runs --fixed-log fixed_log.jsonl` (your runs) or `--runs <multilingual-shop-runs>` (published runs). It prints, per model, experiment and language,
the average reward (x100) over the 47 requests and the gap to English with a 95% range and p-values. It reproduces the paper tables.
## Known limits
- A request stopped by `--max-usd` can be finished by running the same command again.
- Resumed runs: when a step fails, the shop page is not rolled back, although the model is told "Nothing was performed".
- The shop's own reward missed some purchases (option text); `score.py` uses the re-scored "fixed" reward.
## Credit
Site, data, prompts and reward come from [X-WebAgentBench](https://github.com/WPENGxs/X-WebAgentBench) (ACL 2025 Findings, MIT licence, see `LICENSE`).
