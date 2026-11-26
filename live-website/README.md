# Multilingual Live Websites

An online test of a web agent doing whole tasks on real websites in seven languages: English (en),
Bengali (bn), Hindi (hi), Spanish (es), Portuguese (pt), Chinese (zh) and Russian (ru). There are
35 tasks on nine websites (Google Flights, YouTube, Google News, Wikipedia, BBC, Wikimedia
Commons, Wikidata, Wiktionary and Wikisource), each written in all seven languages, so 245 runs
per model. No task needs a sign-in, a payment or any change to a site.

The agent is a trimmed version of [SeeAct](https://github.com/OSU-NLP-Group/SeeAct) (licence in
`web/LICENSE-SeeAct`). It reads the page as text, and at each step picks one element and one
action (click, type or select) until it says it is done or reaches 20 steps. The tasks are in
`tasks/live_tasks.json`; a task id such as `FL01-bn` means task FL01 (Google Flights) in Bengali.

## Setup

```bash
pip install -r requirements.txt     # Python 3.10+
python -m playwright install chromium
cp .env.example .env
```

In `.env`, set `OPENROUTER_API_KEY` for OpenRouter, or `GOOGLE_CLOUD_PROJECT` (and optionally
`GOOGLE_CLOUD_LOCATION`) for Gemini on Vertex AI, after `gcloud auth application-default login`.
`LIVE_GCS_BUCKET` is a Cloud Storage bucket, needed only for batch grading.

## Running

```bash
# one task
python run.py --task-id FL01-bn --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless

# a suite: all 245 tasks, or a subset with --languages and --families
python run.py --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless \
    --languages en,bn --families FL01,WK01 --tag try1

# resume a suite (its folder is printed at the start): finished tasks are skipped, failed ones run again
python run.py --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless \
    --sweep-dir runs/sweep_<date>_try1_deepseek_deepseek-v4.1-flash-1017
```

`--provider` is `openrouter`, `vertex` or `openai` (any OpenAI-compatible API, configured with
`--opts '{"base_url": "...", "api_key_env": "..."}'`). `--think` turns on reasoning for OpenRouter
models. On OpenRouter each run stops once it has spent `--max-cost-usd` (default $0.25), and `--dry-run` lists the tasks
without running them; `python run.py --help` shows the other options.

Results go to `runs/`: one folder per run with `run.json` (the task, every step and why the run
stopped), a screenshot per step, and the exact messages sent to the model. A suite writes one
`runs/sweep_<date>_<tag>_<model>/` folder with a subfolder per language.

## Evaluation

A Gemini grader reads each run's final screenshot, actions and URL and says success, failure or
unjudgeable; `--grader both` also runs a second grader that rates every step. For a few tasks
where a screenshot is not enough, such as "open the 20th video", a page check looks at the
element the agent actually clicked. Runs that end up neither success nor failure count as "not
sure". `runs.txt` lists one run folder per line:

```bash
# grade the runs (OpenRouter or Vertex), with a spending cap
python grade.py online --runs-file runs.txt --grader both --provider openrouter --max-usd 1

# or as Vertex batch jobs at half price: --part kp (key points), then steps, then task;
# each part goes through prepare, submit, status and collect
python grade.py batch prepare --part kp --runs-file runs.txt --work grading/b1

# final verdict: no model calls; writes final_verdict.json per run and prints the counts
python grade.py verdict --runs-file runs.txt --csv grading/verdicts.csv
```

You can try the last step on the saved example, a Bengali BBC task, without a key:
`python grade.py verdict --runs examples/BB03-bn --dry-run` should report one success.

## Reproducing the paper

The paper runs all 245 tasks with four agents:

```bash
python run.py --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless
python run.py --provider openrouter --model deepseek/deepseek-v4.1-flash-1017 --headless --think
python run.py --provider openrouter --model openai/gpt-6-luna --headless
python run.py --provider vertex --model gemini-3.8-flash --headless
```

All 980 run folders and their grader files are in the `live-website/` folder of [Abir66/multilingual-web-agent-runs](https://huggingface.co/datasets/Abir66/multilingual-web-agent-runs).
Running `grade.py verdict` on them gives these counts out of 245:

| Agent | Success | Failure | Not sure |
|---|---|---|---|
| DeepSeek V4.1 Flash | 196 | 49 | 0 |
| DeepSeek V4.1 Flash, thinking on | 198 | 45 | 2 |
| GPT-6 Luna | 195 | 50 | 0 |
| Gemini 3.8 Flash | 224 | 20 | 1 |

Live websites change every day, so new runs will not match ours exactly. The Google Flights tasks
use fixed dates in December 2026 and January 2027; move them forward in `tasks/live_tasks.json`
before running those tasks later.
