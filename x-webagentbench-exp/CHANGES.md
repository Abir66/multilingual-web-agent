# Changes against upstream X-WebAgentBench commit 15ad2ab

Each change is marked `# ours:` in the code. Upstream behaviour is the default when its flag is unset.

## Evaluation side (`Eval/`)
- `Eval/xwab_gen.py` (new): OpenRouter and Vertex AI callers (`openrouter_generator`, `vertex_generator`); temperature 0, seed 1; step cap `XWAB_STEP_CAP`; money guard `XWAB_MAX_USD`; retries, timeout, rate limit `XWAB_RPM`; step and usage logs.
- `Eval/main.py:main`: model names `xwab-or` and `xwab-vertex` replace the upstream model list; only the `direct` method is kept.
- `Eval/WebShopEnv.py:WEBSHOP_URL`: points to the local site (upstream has a placeholder).
- `Eval/WebShopEnv.py:webshop_text`: `XWAB_FIX_HASH=1` encodes `%`, `#`, `?` in option values (they broke the page URL).
- `Eval/WebShopEnv.py:webshopEnv.step`: `XWAB_TAG` makes the site session id unique per process (session id fix).
- `Eval/WebShop_prompt.py:get_base_prompt`: `XWAB_PROMPT_LINE=1` adds "Write your search text in the language of the page." (page-language prompt).
- `Eval/WebShop_test.py:test_direct`: rewritten: history reset (fresh history for every episode; upstream reused the old one after an error), one saved line per episode, task ids from `XWAB_TASK_IDS`, end reasons `capped` / `api_fail`.
- `Eval/WebShop_test.py:test_direct_lenient`: relaxed rules (`XWAB_LENIENT=1`): invalid action gives a note (`XWAB_INVALID_NOTE`) and the same page.
- `Eval/WebShop_test.py:test_direct_resume`: resume (`XWAB_RESUME_FILE`): replays logged replies, checks each page matches, then continues live under the relaxed rules.

## Site side (`web_agent_site/`)
- `web_agent_site/engine/engine.py:generate_product_prices`: `XWAB_DET=1` gives each product a fixed price (same in all languages and restarts).
- `web_agent_site/engine/goal.py:get_human_goals`: `XWAB_DET=1` gives each goal a fixed price cap.
- `web_agent_site/engine/goal.py:map_options_to_english` (new) and `get_reward`: `XWAB_FIXED=1` also scores the options on the English buttons (`reward_fixed`).
- `web_agent_site/app_multi.py:done`: passes the English product to `get_reward`; `XWAB_FIXED_LOG` writes one line per purchase.
- `web_agent_site/app_multi.py:__main__`: only 5 languages (en, zh, es, ru, hi) are loaded.

## Added files
`run.py` (starts a run; also builds the resume input), `paper_runs.sh`, `start_site.sh`, `build_index.sh` (5-language version of upstream `reset_index.sh`), `tasks/`, `.env.example`, `requirements.txt` (upstream list without unused packages).

## Dropped
Unused model callers (`Eval/model.py`, `os_model.py`), other methods (`translate_en`, `self-translate_en`, `clp_en`), `re_eval.py`, `split_paragraph.py`, `web_agent_site/attributes/`, `search_engine/lucene_searcher.py`, `user_session_logs/`, the extra environment yml files, `data/`.

## Release fixes (after review)
- `Eval/WebShop_test.py`: episodes that ended `api_fail` count as not finished, so a re-run retries them (3 loaders). `run.py`: stops before the run if the key / project / token is missing; the session tag drops non-letters of the model name.
