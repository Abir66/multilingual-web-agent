# Multilingual live websites (online, whole task)

A test of a web agent on real websites in 7 languages: English (en), Bengali (bn), Hindi (hi),
Spanish (es), Portuguese (pt), Chinese (zh) and Russian (ru). There are 35 task families; each
family is one task on one website, written in all 7 languages, so there are 245 tasks. The 9
websites are Google Flights, YouTube, Google News, Wikipedia, BBC, Wikimedia Commons, Wikidata,
Wiktionary and Wikisource. No task needs a sign-in, a payment or writing to a site.

The agent reads the page as text only (no screenshots go to the model). At each step it picks
one element and one action (click, type, select) until it says it is done or a limit is hit.
The agent is a trimmed copy of [SeeAct](https://github.com/OSU-NLP-Group/SeeAct); its licence
is in `web/LICENSE-SeeAct`. The tasks are in `tasks/live_tasks.json` (`meta` explains them).

## Setup

```bash
pip install -r requirements.txt          # Python 3.10+; lxml is needed by the grader
python -m playwright install chromium
cp .env.example .env                     # then fill in the keys you need
```

`.env` holds `OPENROUTER_API_KEY` (OpenRouter), `GOOGLE_CLOUD_PROJECT` and
`GOOGLE_CLOUD_LOCATION` (Vertex AI; log in with `gcloud auth application-default login`) and
`LIVE_GCS_BUCKET` (a Cloud Storage bucket, only for batch grading). `.env` is read from this
folder (next to `run.py`) wherever you run the commands from.

## Run

```bash
# one task (id = family-language)
python run.py --task-id FL01-bn --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless

# a suite: all 245 tasks, or a part with --languages / --families / --shard
python run.py --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless \
    --languages en,bn --families FL01,WK01 --tag try1

# resume a suite (finished tasks are skipped; error, timeout and blocked ones run again)
python run.py --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless \
    --sweep-dir runs/sweep_<date>_try1_deepseek_deepseek-v4.1-flash-1017

# Gemini on Vertex AI; --dry-run lists the tasks and stops
python run.py --provider vertex --model gemini-3.8-flash --headless --dry-run

# any OpenAI-style API
python run.py --task-id WK01-es --provider openai --model <model> --headless \
    --opts '{"base_url": "http://localhost:8000/v1", "api_key_env": "MY_KEY"}'
```

- `--think` turns reasoning on for OpenRouter models (and raises the output cap to 8192 tokens).
- Limits per run: `--max-steps` (default 20), `--max-cost-usd` (default $0.25; not for Vertex;
  checked before each call, so the last call can go over it), `--max-failed-actions` (6), and it
  also stops when the agent repeats itself on an unchanged page. An OpenAI-style API that sends
  no cost needs a price per token in `--opts` (`"price": [0, 0]` for a free local server).
- In a suite each task runs in its own process with `--timeout` seconds (900) and `--delay`
  seconds between tasks (20). See `python run.py --help` for every option.

## Grade

A Gemini grader reads each run and says success, failure or unjudgeable. `runs.txt` lists one
run folder per line (a task id after it is optional).

```bash
# online, one call at a time (OpenRouter or Vertex), with a spending cap
python grade.py online --runs-file runs.txt --grader both --provider openrouter --max-usd 1

# or Vertex batch (half price): --part kp first, then steps and task; each goes prepare, submit, status, collect
python grade.py batch prepare --part kp --runs-file runs.txt --work grading/b1

# final verdict: no model calls; writes final_verdict.json per run and prints the counts
python grade.py verdict --runs-file runs.txt --csv grading/b1/verdicts.csv
```

The final verdict rule:
- For YT04 (the 20th video) and WK01 (row 25 of a page history) a page check counts the
  element the agent clicked; it decides in every language.
- For YT02 and GN02 a page check is used only when the grader said unjudgeable.
- Otherwise the grader's verdict stands. Anything that is not success or failure is "not sure".

Try it on the saved example (one Bengali BBC task, 3 steps; no browser, no key needed):

```bash
python grade.py verdict --runs examples/BB03-bn --dry-run
# success 1 / failure 0 / not sure 0 of 1 runs (0 set by a page check, 0 without a grader file)
```

## Output (in `--out`, default `runs/`)

- One task: `runs/<lang>/<date>_<lang>_<model>/`. A suite: `runs/sweep_<date>_<tag>_<model>/` with
  `index.json`, `manifest.json` and one folder per language holding the runs.
- A run folder: `run.json` (task, steps, why it stopped, final URL; rewritten after every step),
  `step_NN.png` and `final.png` (what the page looked like), `steps/step_NN/` (`messages.json`
  = the exact messages sent, `result_ret.json` = the parsed answer, `usage.json`), `usage.jsonl`,
  `dump/` and `agent_files/`. Grading adds `judge_*.json`, `deterministic_verdict.json`
  (a second opinion from the visited URLs, kept as a record only) and `final_verdict.json`.
- `run.json` has `agent_fp` and `judge_fp`, hashes of the code. This cleaned-up code gives other
  hashes than our published runs, so they cannot be used to match new runs with those.

## Our runs

All 980 run folders (4 models x 245 tasks) with their grader files are on Hugging Face:
`<RUNS_URL>`. Final verdicts, success of 245:

| Model | Success | Failure | Not sure |
|---|---|---|---|
| DeepSeek V4.1 Flash | 196 | 49 | 0 |
| GPT-6 Luna | 195 | 50 | 0 |
| Gemini 3.8 Flash | 224 | 20 | 1 |
| DeepSeek V4.1 Flash, thinking on (`--think`) | 198 | 45 | 2 |

`python grade.py verdict --runs-file <list of those folders>` gives the same counts.

## Re-running

Live websites change every day (new articles, videos, layouts), so a new run will not give the
same results. The Google Flights tasks use fixed dates (December 2026 to January 2027); move
those dates forward in `tasks/live_tasks.json` before running them later.

## Code map

- `run.py`: runs one task or a suite and writes the run folders.
- `grade.py`: grader calls (online or batch) and the final verdict.
- `web/agent.py`, `web/dom.py`, `web/browser.py`: the agent, the page-to-text step and the browser.
- `web/llm.py`: model calls (OpenRouter, Vertex, OpenAI-style) with the cost cap.
- `web/judge.py`, `web/page_checks.py`: grader prompts and the page checks.

## Citation

TODO: citation
