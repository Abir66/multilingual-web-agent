# Multilingual Mind2Web

An offline, step-level test of web agents on [Mind2Web](https://github.com/OSU-NLP-Group/Mind2Web)
pages in seven languages: English (en), Bengali (bn), Hindi (hi), Spanish (es), Portuguese (pt),
Chinese (zh) and Russian (ru). There are 100 tasks with 790 steps. Every language has the same
tasks and the same page structure; only the text is translated (see [`../translation/`](../translation/)).

At each step a text-only model sees the task, the correct history of earlier steps and the page
HTML. It picks one element and one action (CLICK, TYPE or SELECT, with the text to type or the
option to select), and each step is scored on its own, as in Mind2Web.

## Setup

```bash
pip install -r requirements.txt     # Python 3.10+
cp .env.example .env
```

In `.env`, set `OPENROUTER_API_KEY` for OpenRouter, or `GOOGLE_CLOUD_PROJECT` (and optionally
`GOOGLE_CLOUD_LOCATION`) for Gemini on Vertex AI, after `gcloud auth application-default login`.
Vertex batch jobs also need the `gcloud` command and a Cloud Storage bucket in `M2W_GCS_BUCKET`.

## Data

The dataset is on Hugging Face: [Abir66/multilingual-mind2web](https://huggingface.co/datasets/Abir66/multilingual-mind2web). It comes from Mind2Web's
test split, so it is a password-protected, gated download. Unzip it into `data/` to get
`data/en.json`, `data/bn.json`, ... `data/ru.json`: the 100 tasks in Mind2Web's format, with the
same ids in every language. `examples/sample_task.json` is one real task to look at.

## Running

```bash
# online, one call per step; run it again to resume or retry failed steps
python run.py --data data/bn.json --provider openrouter --model mistralai/mistral-small-2603 \
    --out runs/bn_mistral --opts '{"max_tokens": 1024}'

# batch: the first call submits the job, the same command later collects it
python run.py --data data/bn.json --provider vertex --model gemini-3.1-flash-lite \
    --mode batch --out runs/bn_flash-lite

# mixed languages: the task sentence from --task-data, the page from --data (Bengali task, English page)
python run.py --data data/en.json --task-data data/bn.json --provider openrouter \
    --model mistralai/mistral-small-2603 --out runs/bn-task_en-page
```

`--provider` is `vertex`, `openrouter` or `openai` (any OpenAI-compatible API; pass `base_url`
and `api_key_env` in `--opts`). `--opts` is a JSON object handed to the model client, for example
`max_tokens`, `reasoning` or an OpenRouter `provider` routing block. Add `--limit 20` for a quick
try on the first 20 steps, and `--prompt-variant type-in-page-language` to add one sentence asking
the agent to type in the language of the page. Use a new `--out` folder for each setting. If a
batch job fails or expires, delete its job file in `--out` (`vertex_job.json` or
`openrouter_job.json`) and run again.

Each `--out` folder gets `config.json` (the settings, never the keys) and `predictions.jsonl` (one
line per step with the parsed answer, the raw reply, token use and a status). `examples/sample_run/`
is a small real example.

## Evaluation

```bash
python score.py runs/bn_mistral --data data/bn.json     # --data = the page file of the run
```

`score.py` writes `metrics.json` with these scores, overall and per operation. As a quick check,
`python score.py examples/sample_run --data examples/sample_task.json` should print element
0.500, op_f1 0.750 and step 0.500.

- `element_acc`: the chosen element is one of the correct ones.
- `op_f1`: word-overlap F1 between the predicted and correct "operation + value" (Mind2Web's operation F1).
- `step_acc`: right element and `op_f1` = 1 (the strict Mind2Web step accuracy).
- `step_acc_loose`: like `step_acc`, but typed text only has to match after Unicode (NFKC) normalisation and ignoring case.
- `task_success`: share of the 100 tasks where every step is right.

Scores are always out of all 790 steps, so missing or failed steps count as wrong. Not every
step can be solved: in 51 steps the page has no correct answer, and in 130 the correct element is
not one the model can choose, so the best possible element accuracy is 609 of 790.

## Reproducing the paper

All runs use temperature 0. By default the client allows 8192 output tokens, keeps Gemini's own
thinking setting and turns reasoning off on OpenRouter.

| Model | `--provider` | `--model` | `--mode` | `--opts` |
|---|---|---|---|---|
| Gemini 3.8 Flash | vertex | `gemini-3.8-flash` | online | `{}` |
| Gemini 3.1 Flash-Lite | vertex | `gemini-3.1-flash-lite` | batch | `{}` |
| Claude Haiku 5.5 | openrouter | `anthropic/claude-haiku-5.5` | batch | `{"max_tokens": 1024, "batch_provider": "Anthropic"}` |
| DeepSeek V4.1 Flash | openrouter | `deepseek/deepseek-v4.1-flash-1017` | batch | `{"max_tokens": 1024, "batch_provider": "Sail Research"}` |
| GPT-6 Luna | openrouter | `openai/gpt-6-luna` | batch | `{"max_tokens": 4096, "reasoning": {"effort": "minimal"}, "batch_provider": "OpenAI"}` |
| Mistral Small 2603 | openrouter | `mistralai/mistral-small-2603` | online | `{"max_tokens": 1024, "provider": {"order": ["mistral"], "allow_fallbacks": false}}` |
| Qwen3.5 9B | openrouter | `qwen/qwen3.5-9b` | online | `{"max_tokens": M, "provider": {"order": ["deepinfra"], "quantizations": ["bf16"], "allow_fallbacks": false}}` |
| Qwen3.6 35B-A3B | openrouter | `qwen/qwen3.6-35b-a3b` | online | `{"max_tokens": M, "provider": {"order": ["deepinfra"], "quantizations": ["fp8"], "allow_fallbacks": false}}` |

For the two Qwen models, M was 8192 for en, bn and zh and 1024 for hi, es, pt and ru. Our own
run folders, in the same format, are in the `mind2web/` folder of [Abir66/multilingual-web-agent-runs](https://huggingface.co/datasets/Abir66/multilingual-web-agent-runs).
