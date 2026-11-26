# Multilingual Mind2Web (offline, step level)

An offline test of web agents on Mind2Web pages in 7 languages: English (en), Bengali (bn),
Hindi (hi), Spanish (es), Portuguese (pt), Chinese (zh) and Russian (ru). There are 100 tasks
with 790 steps in total. Every language has the same tasks, the same pages and the same page
structure; only the text is translated. At each step a text-only model sees the task, the
history of earlier steps (always the correct history, not its own earlier answers) and the
page HTML. It picks one element and one action (CLICK, TYPE or SELECT, plus the text to type
or the option to select). Each step is scored on its own.

## Setup

```bash
pip install -r requirements.txt     # Python 3.10+
cp .env.example .env                # then fill in the keys you need
```

Vertex AI (Gemini) uses your normal Google login (`gcloud auth application-default login`).
Vertex batch also needs the `gcloud` command and a Cloud Storage bucket.

## Data

Download from Hugging Face: `<HF_DATASET_URL>` and put the files in `data/`:

```
data/en.json  data/bn.json  data/hi.json  data/es.json  data/pt.json  data/zh.json  data/ru.json
```

Each file is a JSON list of 100 tasks (~140 MB per file). A task has `annotation_id`,
`website`, `domain`, `subdomain`, `split`, `confirmed_task` (the task sentence),
`action_reprs` (one history line per earlier step) and `actions`. Each action has
`action_uid`, `cleaned_html` (the page), `operation` (`op`, `value`), `target` (the gold
element, or null) and `pos_candidates` (the gold element ids; empty = no answer on this page).
Ids are the same in every language. See `examples/sample_task.json` for one real task.

## Run

```bash
# online, one call per step (resumable: run it again to finish or retry failed steps)
python run.py --data data/bn.json --provider openrouter --model mistralai/mistral-small-2603 \
    --out runs/bn_mistral --opts '{"max_tokens": 1024}'

# batch: the first run submits, the same command later collects
python run.py --data data/bn.json --provider vertex --model gemini-3.1-flash-lite \
    --mode batch --out runs/bn_flash-lite

# mixed languages: task sentence from --task-data, page from --data (here: Bengali task, English page)
python run.py --data data/en.json --task-data data/bn.json ... --out runs/bn-task_en-page

# prompt variant: one extra sentence asking the agent to type in the page's language
python run.py ... --prompt-variant type-in-page-language --out runs/bn_mistral_type-in-page-language

# quick try on the first N steps
python run.py ... --limit 20
```

Re-running in the same `--out` with a different model, provider, `--opts`, prompt variant,
data, task-data or `--no-skip` stops with a message (use a new folder). Ctrl-C stops an online
run; what is saved is kept.

Batch jobs: the job file in `--out` (`vertex_job.json` or `openrouter_job.json`) is written
before the paid submit, so a crash cannot cause a second paid job. If a job FAILED or EXPIRED,
or a submit left a job file without a job id, check the provider's batch list, delete the job
file and run again to resubmit. Failed steps of a finished batch are not retried by a batch
re-run; re-run the same folder with `--mode online` to retry only the failed steps.

`--provider` is `vertex`, `openrouter` or `openai` (any OpenAI-style API; pass `base_url` and
`api_key_env` in `--opts`). `--opts` is a JSON object passed to the model client as-is.
Steps with no gold answer (51 of 790) are not sent to the model unless you add `--no-skip`.
An element id the model invents (not on the page) is stored as `?<id>` and never counts as right.
Context overflow (`skipped_context_overflow`) is detected for OpenAI-style providers and, from
the Gemini message "exceeds the maximum number of tokens", for Vertex (not tested on the live API).

## Score

```bash
python score.py runs/bn_mistral --data data/bn.json
```

Use the same `--data` as the run (for a mixed run, the page file). Every step of the dataset counts: a step that
is missing, skipped, failed or has no gold answer scores 0, so the denominator is always the
790 steps (a `--limit` run scores low on purpose). 181 of the 790 steps can never be right:
51 have no gold answer and in 130 the gold element is not interactive, so it gets no id and the
model cannot choose it (same counts in every language). The top possible `element_acc` is 609/790.

- `element_acc`: the chosen element is one of the gold elements.
- `op_f1`: word-overlap F1 between "OP value" of the answer and of the gold (Mind2Web's operation F1).
- `step_acc`: element right and `op_f1` = 1 (strict; the Mind2Web standard).
- `step_acc_loose`: element right, same operation, and the typed words equal after Unicode
  NFKC and ignoring case (so "Hotel Xcaret" = "hotel xcaret", but word order or spelling still count).
- `task_success`: every step of the task is strictly right (share of the 100 tasks).
- The same numbers per operation (CLICK, TYPE, SELECT) are in `by_op`.

Sanity check (one real task, 8 steps, takes a second):

```bash
python score.py examples/sample_run --data examples/sample_task.json
```

It should print element 0.500, op_f1 0.750, step 0.500 over 8 steps (one of the 8 steps has
no gold answer, so it is 0 whatever the model says).

## Output files (in `--out`)

- `config.json`: the command-line settings, `--opts`, number of steps and date (no keys).
- `predictions.jsonl`: one line per step: ids, the parsed answer, the raw reply, token use,
  finish reason, error, `meta` (serving host and request id, when the API gives them) and
  `status` (ok, error, skipped_no_answer, skipped_context_overflow). Token counts: on Vertex
  `output_tokens` excludes thinking tokens, on OpenAI-style APIs it includes reasoning tokens.
- `metrics.json`: written by `score.py`: the scores above, plus status and parse counts.

Example: `examples/sample_run/` (real answers of gemini-3.8-flash on the sample task, from the
paper run, converted to this format; that run also asked the model on the no-answer step).

## Settings used in the paper

Temperature 0 for all. `--opts` default for Vertex is 8192 output tokens and the model's own
thinking setting; for OpenRouter it is 8192 tokens and reasoning off.

| Model | Provider (host) | `--model` | Mode | `--opts` |
|---|---|---|---|---|
| Gemini 3.8 Flash | vertex | `gemini-3.8-flash` | online | `{}` (default thinking on) |
| Gemini 3.1 Flash-Lite | vertex | `gemini-3.1-flash-lite` | batch | `{}` |
| Claude Haiku 5.5 | openrouter (Anthropic) | `anthropic/claude-haiku-5.5` | batch | `{"max_tokens": 1024, "batch_provider": "Anthropic"}` |
| DeepSeek V4.1 Flash | openrouter (Sail Research) | `deepseek/deepseek-v4.1-flash-1017` | batch | `{"max_tokens": 1024, "batch_provider": "Sail Research"}` |
| GPT-6 Luna | openrouter (OpenAI) | `openai/gpt-6-luna` | batch | `{"max_tokens": 4096, "reasoning": {"effort": "minimal"}, "batch_provider": "OpenAI"}` |
| Mistral Small 2603 | openrouter (Mistral) | `mistralai/mistral-small-2603` | online | `{"max_tokens": 1024, "provider": {"order": ["mistral"], "allow_fallbacks": false}}` |
| Qwen3.5 9B | openrouter (DeepInfra, bf16) | `qwen/qwen3.5-9b` | online | `{"max_tokens": M, "provider": {"order": ["deepinfra"], "quantizations": ["bf16"], "allow_fallbacks": false}}` |
| Qwen3.6 35B-A3B | openrouter (DeepInfra, fp8) | `qwen/qwen3.6-35b-a3b` | online | `{"max_tokens": M, "provider": {"order": ["deepinfra"], "quantizations": ["fp8"], "allow_fallbacks": false}}` |

For the two Qwen models, M = 8192 for en, bn, zh and 1024 for hi, es, pt, ru (as run).
GPT-6 Luna needs minimal reasoning: with reasoning off its replies break the answer format.

## Code map

- `run.py`: runs a model over a dataset file and writes `config.json` and `predictions.jsonl`.
- `score.py`: scores a run folder and writes `metrics.json`.
- `m2w/data.py`: loads a dataset file (or a task file + page file) into a flat list of steps.
- `m2w/observation.py`: turns the page HTML into the text the model sees (elements numbered 1..N).
- `m2w/prompt.py`: builds the system and user messages; holds the prompt variants.
- `m2w/parse.py`: reads the model's JSON reply and maps its element number back to the page id.
- `m2w/llm.py`: model calls (Vertex, OpenRouter, OpenAI-style), online and batch, with retries.
- `m2w/metrics.py`: the step and task scores.

## Citation

TODO: citation
