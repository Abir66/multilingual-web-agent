# Mind2Web Translation Pipeline

The tool that built the translated Mind2Web data used in [`../multilingual-mind2web/`](../multilingual-mind2web/).
It takes 100 Mind2Web test tasks (790 steps) and translates them from English into Bengali (bn),
Hindi (hi), Spanish (es), Portuguese (pt), Chinese (zh) and Russian (ru) with an LLM.

It translates the visible text of each page, the text of six label attributes (`aria-label`,
`aria-description`, `aria-valuetext`, `placeholder`, `alt` and `title`), the task sentence and
the values the agent has to type or select. The HTML structure stays the same, so every element
keeps its id and the correct answers carry over to every language. The prompts are the ones that
made the released data.

## Setup

```bash
pip install -r requirements.txt     # Python 3.10+
cp .env.example .env
```

By default the pipeline calls `gemini-3.8-flash` on Vertex AI: set `GOOGLE_CLOUD_PROJECT` in
`.env` and log in with `gcloud auth application-default login`. To use OpenRouter instead, set
`LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY` and `LLM_MODEL` (an OpenRouter model id); Gemini
on OpenRouter also needs `LLM_REASONING=minimal`. `MAX_USD` caps the spend of each run (default
$1), and `.env.example` explains the other settings.

## Data

The input is the Mind2Web test data from Hugging Face (`osunlp/Mind2Web`). It ships as a
password-protected zip; unzip it to get a folder with `test_task/`, `test_website/` and
`test_domain/`. The 100 tasks we used are listed in `task_ids.tsv`. Instead of the raw data, you
can also start from the released English file `en.json` of our dataset.

The outputs contain Mind2Web test pages, so keep `work/` and `out/` out of public places and share
them only the way Mind2Web does, as a password-protected, gated download.

## Running

`python -m pipeline STEP` runs one step, and `python -m pipeline all --raw DIR` runs all six in order:

1. `tasks --raw DIR` copies the 100 tasks from the raw test splits into `work/en.json`
   (or `tasks --from-release en.json` starts from our English file).
2. `extract` collects each distinct text to translate once.
3. `glossary` asks the model for one fixed spelling of each name and month per language.
4. `translate` translates the texts, checks every answer and caches the good ones in
   `work/cache/`; a re-run only sends what is still missing.
5. `build` puts the translations back into the English pages and writes `out/{lang}.json`, in the
   same format as the released dataset. It also applies a few hand fixes to typed values from
   `fixes.json`.
6. `check` counts translated pages whose HTML differs from the English page outside the text.

Steps 3 and 4 call the model and cost money. `--langs bn,hi` limits the languages, `--limit N`
keeps the first N tasks, and `--work` and `--out` change the folders.

A small first try, one task into Bengali through OpenRouter, at most $0.50:

```bash
LLM_PROVIDER=openrouter LLM_MODEL=google/gemini-3.8-flash LLM_REASONING=minimal MAX_USD=0.50 \
  python -m pipeline all --from-release PATH/en.json --limit 1 --langs bn --work work-smoke --out out-smoke
```

A new run gives a new translation, so it will be close to the released data but not the same
word for word.
