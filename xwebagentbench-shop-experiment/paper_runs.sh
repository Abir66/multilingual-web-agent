#!/bin/bash
# Every run of the paper, one command each. Run the whole file (bash paper_runs.sh) or copy single commands.
# Before you start: the shop site must be running (bash start_site.sh) and .env must hold your keys (see README).
# Every command runs all 5 languages (English, Hindi, Chinese, Russian, Spanish), 47 shopping requests each.
# Results go to runs/<model>/<experiment>/<language>/. A finished request is skipped if you start again.
# The runs use a fixed random seed and temperature 0, at most 40 model calls per request.
# Part 2 (resumed runs) needs the Part 1 runs of the same model first.
OUT=runs
cd "$(dirname "$0")"

# ================= Part 1: benchmark rules =================
# Benchmark rules: a wrong action (a bad click, a bad search, an invalid command) ends the request with score 0.
# Plain prompt: the prompt is the one from the original benchmark.

# Gemini, called on Google Vertex AI, thinking switched off.
python run.py --api vertex --model gemini-3.8-flash --langs en hi zh ru es --out $OUT

# DeepSeek, called on OpenRouter, hosted by DeepInfra, thinking off.
python run.py --model deepseek/deepseek-v4.1-flash-1017 --host deepinfra/fp8 --reasoning off --langs en hi zh ru es --out $OUT

# Qwen, called on OpenRouter, hosted by DeepInfra, model's own thinking default.
python run.py --model qwen/qwen3.6-35b-a3b --host deepinfra/fp8 --langs en hi zh ru es --out $OUT

# GPT-6 Luna, called on OpenRouter, hosted by OpenAI, as little thinking as possible, 17 calls per minute (the host allows 20),
# option characters % # ? encoded.
python run.py --model openai/gpt-6-luna --host openai --reasoning minimal --calls-per-minute 17 --fix-option-encoding on --langs en hi zh ru es --out $OUT

# ================= Part 1b: benchmark rules + page-language prompt =================
# Page-language prompt: one extra sentence tells the model to write its search text in the language of the page.

python run.py --api vertex --model gemini-3.8-flash --prompt page-language --langs en hi zh ru es --out $OUT

python run.py --model deepseek/deepseek-v4.1-flash-1017 --host deepinfra/fp8 --reasoning off --prompt page-language --langs en hi zh ru es --out $OUT

python run.py --model qwen/qwen3.6-35b-a3b --host deepinfra/fp8 --prompt page-language --langs en hi zh ru es --out $OUT

# ================= Part 2: relaxed rules, resumed =================
# Relaxed rules: a wrong action is ignored and the agent keeps going.
# Resumed: only the requests that Part 1 ended early are redone. The agent first replays its earlier answers
# until it reaches the point where it was stopped, then continues with relaxed rules.
# (Gemini now goes through OpenRouter because Vertex was no longer available for us.)

python run.py --model google/gemini-3.8-flash --host google-vertex --reasoning minimal --assistant-role --rules relaxed --resume-from $OUT --langs en hi zh ru es --out $OUT

python run.py --model deepseek/deepseek-v4.1-flash-1017 --host deepinfra/fp8 --reasoning off --rules relaxed --resume-from $OUT --langs en hi zh ru es --out $OUT

python run.py --model openai/gpt-6-luna --host openai --reasoning minimal --calls-per-minute 17 --fix-option-encoding on --rules relaxed --resume-from $OUT --langs en hi zh ru es --out $OUT

# ================= Part 3: thinking on, relaxed rules =================
# Thinking on: the model may reason before it answers (longer answers allowed, so the reasoning is not cut off).
# All 47 requests are run again from the start.

python run.py --model deepseek/deepseek-v4.1-flash-1017 --host deepinfra/fp8 --reasoning on --max-tokens 8192 --rules relaxed --fix-option-encoding on --langs en hi zh ru es --out $OUT

python run.py --model google/gemini-3.8-flash --reasoning on --max-tokens 16384 --calls-per-minute 17 --rules relaxed --fix-option-encoding on --langs en hi zh ru es --out $OUT
