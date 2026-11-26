# X-WebAgentBench Shop Experiment

An online test of a shopping agent in the [X-WebAgentBench](https://github.com/WPENGxs/X-WebAgentBench)
shop, in English, Hindi, Chinese, Russian and Spanish. The agent gets 47 shopping requests that
exist in all five languages (same product, same goal), reads each page as text, and searches,
clicks and buys, with at most 40 model calls per request. The shop scores each purchase from 0
to 1 by how well it matches the request.

This folder is the X-WebAgentBench code (commit 15ad2ab, MIT licence in `LICENSE`), trimmed to
what we used. Our changes are marked `# ours:` in the code and listed in `CHANGES.md`.

## Setup

1. Set up the Python environment and download the shop data (about 5 GB) as described in the
   [X-WebAgentBench README](https://github.com/WPENGxs/X-WebAgentBench#data-prepare), unzip the
   data into `data/`, then run `pip install -r requirements.txt`.
2. Build the search index for the five languages with `bash build_index.sh`.
3. Start the shop with `bash start_site.sh`. It serves on port 3000 and takes about two minutes to
   load. It gives every product the same price in every language, and logs each purchase to
   `fixed_log.jsonl` for scoring.
4. Run `cp .env.example .env` and set `OPENROUTER_API_KEY`, or `GOOGLE_CLOUD_PROJECT` if you call
   Gemini on Vertex AI (after `gcloud auth application-default login`).

## Running

With the shop running:

```bash
python run.py --model deepseek/deepseek-v4.1-flash-1017 --host deepinfra/fp8 --reasoning off \
    --langs en hi zh ru es --out runs --limit 3
```

Drop `--limit` to run all 47 requests. Results go to `runs/<model>/<setting>/<language>/`, and a
finished request is skipped when you run the same command again, so a run that stopped at its
`--max-usd` cap can be finished that way. The main options are:

- `--api openrouter|vertex`: where the model is called; `--host` picks one OpenRouter host.
- `--rules benchmark|relaxed`: under the benchmark's own rules a wrong action, such as an invalid
  click, ends the request with score 0; under relaxed rules it is ignored and the agent goes on.
- `--prompt plain|page-language`: `page-language` adds the sentence "Write your search text in the
  language of the page." to the benchmark prompt.
- `--reasoning off|minimal|on`: whether an OpenRouter model thinks before it answers.
- `--resume-from <folder>`: redo only the requests that benchmark-rules runs ended early,
  replaying the earlier answers and then going on under relaxed rules.

`python run.py --help` lists the rest.

## Reproducing the paper

`bash paper_runs.sh` runs every experiment in the paper with Gemini 3.8 Flash, DeepSeek V4.1
Flash, Qwen3.6 35B-A3B and GPT-6 Luna, each command commented in plain words. It costs money, so
you may prefer to copy single commands from it. The resumed runs need the benchmark-rules runs of
the same model first.

## Evaluation

```bash
python score.py --runs runs                       # your own runs
python score.py --runs <download>/x-webagentbench # our published runs
```

For each model, setting and language, `score.py` prints the average score over the 47 requests
(times 100) and the gap to English, with a 95% bootstrap interval and a sign-test p-value. The
shop's built-in score misses some correct purchases when option names are translated, so
`score.py` uses a corrected score that also checks the options against the English product. Our published runs are in the `x-webagentbench/` folder of [Abir66/multilingual-web-agent-runs](https://huggingface.co/datasets/Abir66/multilingual-web-agent-runs); on
them it reproduces the tables in the paper.
