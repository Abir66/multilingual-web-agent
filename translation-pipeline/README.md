# Translation pipeline (multilingual Mind2Web)

Rebuilds the translated Mind2Web pages: 100 test tasks, 790 steps, English into bn hi es pt zh ru.
It translates the visible text of each page, 6 label attributes (aria-label, aria-description,
aria-valuetext, placeholder, alt, title), the task sentence and the typed/selected values.
The HTML never changes, except that the parts of an inline phrase may swap places. The prompts
are byte-identical to the ones that made the released data.

## Setup
```bash
pip install -r requirements.txt            # Python 3.10+
cp .env.example .env                       # then fill it in (all keys are explained there)
gcloud auth application-default login      # Vertex AI (default): also set GOOGLE_CLOUD_PROJECT
```
For OpenRouter set `LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY`, `LLM_MODEL`, and for Gemini
there `LLM_REASONING=minimal` (it refuses "no thinking"). Raw data: the Mind2Web test splits
from Hugging Face `osunlp/Mind2Web` (a password zip; unzip it).

## Steps (`python -m pipeline STEP`, or `all` for every step)
1. `tasks --raw DIR` copies the 100 tasks in `task_ids.tsv` from the raw splits into `work/en.json`;
   `--from-release en.json` uses the released English file instead; `--limit N` keeps the first N.
2. `extract` lists each distinct text to translate once: `work/units.jsonl` (page texts) and
   `work/bundles.jsonl` (each task sentence with its typed values).
3. `glossary` asks the model for one spelling of each name and month per language: `work/glossary/` (paid).
4. `translate` sends the texts to the model, checks every answer and saves the good ones in
   `work/cache/{lang}.jsonl` (paid). A re-run only sends what is still missing.
5. `build` puts the translations into the English pages and writes `out/{lang}.json` (release format).
6. `check` counts translated pages whose HTML differs from the English page outside the text.

Smoke test (one task, Bangla, OpenRouter, at most $0.50; `PATH/en.json` = the released English file):
```bash
LLM_PROVIDER=openrouter LLM_MODEL=google/gemini-3.8-flash LLM_REASONING=minimal MAX_USD=0.50 \
  python -m pipeline all --from-release PATH/en.json --limit 1 --langs bn --work work-smoke --out out-smoke
```

## Limits
- `MAX_USD` is per run: it stops before a call that could pass the cap; a re-run starts again from $0.
- `tasks --raw` has not been tested end to end (the raw Mind2Web test zip was not on disk);
  `--from-release` was. The rewrite was checked against the old pipeline on all 790 pages × 6
  languages, but a re-run will not match the released text word for word (old glossary lost).
- Mind2Web test data must not be published in plain text: keep `work/` and `out/` out of git and share
  outputs only the way Mind2Web does (password zip, gated). For this reason `fixes.json` is base64;
  its 8 typed-value fixes are always applied by `build`.
- `task_ids.tsv` was picked once (seed `mind2web-multilingual-2026-09-14-v1`, balanced by domain
  and step count); the picker's input is lost, so this list is the source of truth.
