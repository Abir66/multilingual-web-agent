#!/bin/bash
# One episode run for one model, one language, one paper condition. Run it from any folder; the site (start_site.sh) must be up on port 3000.
# usage: bash run.sh <a|b|c|d> <model> <lang> <outdir> [max_usd] [n_tasks=47] [task_id_json_list]
#   a = benchmark rules, plain prompt        b = benchmark rules + search-language prompt line
#   c = relaxed rules, resumed (needs inputs/<model>.jsonl from build_inputs.py; models gem|ds|lu)
#   d = thinking on, relaxed rules
# env: FIX_HASH=0|1 sets the option-encoding fix (default = the paper setting: off for gem/ds/qw in a and b, on for lu, d and c-lu; see README)
# <model> = gem | ds | lu | qw (the pins we used, see README), or  or:<openrouter-model-id> (a, b, d),  or  vertex:<gemini-model> (a, b)
# Output: <outdir>/<model>/<plain|line|resume|think>/<lang>/{episodes,steps,usage_log}.jsonl. Finished episodes are skipped on a re-run.
C=$1; M=$2; L=$3; OUT=$4; MAXUSD=$5; N=${6:-47}; ONLY=$7
ROOT=$(cd "$(dirname "$0")" && pwd)
[ -f "$ROOT/.env" ] && { set -a; . "$ROOT/.env"; set +a; }
[ -n "$OUT" ] || { sed -n 2,8p "$0"; exit 1; }
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)

PROV=${XWAB_OR_PROVIDER:-}   # for or:<model>: optional provider pin, e.g. XWAB_OR_PROVIDER=deepinfra/fp8 bash run.sh ...
SFL=${XWAB_SITE_FIXED_LOG:-}  # condition c: override of the site's fixed log (read before the clean slate below)
# clean slate: the model and condition flags below are cleared, so a stray shell value does not leak into them (XWAB_TIMEOUT, XWAB_TOKEN_FILE, XWAB_STEP_CAP, XWAB_INVALID_NOTE are kept as your settings)
unset XWAB_LENIENT XWAB_PROMPT_LINE XWAB_FIX_HASH XWAB_OR_ASSIST_ROLE XWAB_RESUME_FILE XWAB_SITE_FIXED_LOG XWAB_MAX_TOKENS \
      XWAB_OR_REASONING XWAB_OR_PROVIDER XWAB_RPM XWAB_VX_THINKING OR_MODEL VX_MODEL XWAB_TASK_IDS

# ---- model pins (the exact settings of the paper runs) ----
BACKEND=xwab-or
case $C:$M in
  [ab]:gem) BACKEND=xwab-vertex; export VX_MODEL=gemini-3.8-flash ;;                       # Vertex AI, thinking budget 0
  c:gem) export OR_MODEL=google/gemini-3.8-flash XWAB_OR_PROVIDER=google-vertex XWAB_OR_REASONING='{"effort": "minimal"}' XWAB_OR_ASSIST_ROLE=1 ;;
  d:gem) export OR_MODEL=google/gemini-3.8-flash XWAB_OR_PROVIDER= XWAB_OR_REASONING='{"enabled": true}' XWAB_MAX_TOKENS=16384 XWAB_RPM=17 ;;
  [abc]:ds) export OR_MODEL=deepseek/deepseek-v4.1-flash-1017 XWAB_OR_PROVIDER=deepinfra/fp8 XWAB_OR_REASONING='{"enabled": false}' ;;
  d:ds) export OR_MODEL=deepseek/deepseek-v4.1-flash-1017 XWAB_OR_PROVIDER=deepinfra/fp8 XWAB_OR_REASONING='{"enabled": true}' XWAB_MAX_TOKENS=8192 ;;
  [abc]:lu) export OR_MODEL=openai/gpt-6-luna XWAB_OR_PROVIDER=openai XWAB_OR_REASONING='{"effort":"minimal"}' XWAB_RPM=17 ;;
  [ab]:qw) export OR_MODEL=qwen/qwen3.6-35b-a3b XWAB_OR_PROVIDER=deepinfra/fp8 ;;
  [abd]:or:*) export OR_MODEL=${M#or:} XWAB_OR_PROVIDER=$PROV
          export XWAB_OR_REASONING=$([ "$C" = d ] && echo '{"enabled": true}' || echo '{"enabled": false}')
          [ "$C" = d ] && export XWAB_MAX_TOKENS=16384 ;;
  [ab]:vertex:*) BACKEND=xwab-vertex; export VX_MODEL=${M#vertex:} ;;
  *) echo "model $M is not available for condition $C"; exit 1 ;;
esac

# ---- condition flags ----
case $C in
  a) DIR=plain ;;
  b) DIR=line;  export XWAB_PROMPT_LINE=1 ;;
  c) DIR=resume; export XWAB_RESUME_FILE=$ROOT/inputs/$M.jsonl XWAB_SITE_FIXED_LOG=${SFL:-$ROOT/fixed_log.jsonl} ;;
  d) DIR=think; export XWAB_LENIENT=1 ;;
  *) sed -n 2,8p "$0"; exit 1 ;;
esac
# percent / hash / question-mark encoding fix: default = the paper runs (off for gem/ds/qw in a and b; on for lu, d, and c-lu). FIX_HASH=0|1 overrides.
case $C:$M in [ab]:gem|[ab]:ds|[ab]:qw|c:gem|c:ds) FH=0 ;; *) FH=1 ;; esac
[ "${FIX_HASH:-$FH}" = 1 ] && export XWAB_FIX_HASH=1
# fail early (before any request is saved) when the key, project or token is missing
if [ $BACKEND = xwab-or ]; then
  [ -n "$OPENROUTER_API_KEY" ] || [ -s /dev/shm/or_key ] || { echo "OPENROUTER_API_KEY is not set (put it in .env)"; exit 2; }
else
  [ -n "$GOOGLE_CLOUD_PROJECT" ] || { echo "GOOGLE_CLOUD_PROJECT is not set (put it in .env)"; exit 2; }
  [ -s "${XWAB_TOKEN_FILE:-/dev/shm/gcp_token}" ] || gcloud auth application-default print-access-token >/dev/null 2>&1 || { echo "no Vertex token: run gcloud auth application-default login (or set XWAB_TOKEN_FILE)"; exit 2; }
fi
case $C in a|b) DEF=0.60 ;; c) DEF=1.0 ;; d) DEF=1.5 ;; esac
export XWAB_MAX_USD=${MAXUSD:-$DEF} XWAB_STEP_CAP=${XWAB_STEP_CAP:-40} XWAB_TAG=${M//[^A-Za-z0-9]/}$C   # tag = model name without '/' ':' etc. (they would break the site URLs); same as before for gem|ds|lu|qw

d=$OUT/$M/$DIR/$L; mkdir -p "$d"
export XWAB_USAGE_LOG=$d/usage_log.jsonl XWAB_STEP_LOG=$d/steps.jsonl XWAB_EPISODES=$d/episodes.jsonl
export XWAB_TASK_IDS=${ONLY:-$(python -c "import json;print(json.dumps(json.load(open('$ROOT/tasks/ids_$L.json'))[:$N]))")}
cd "$ROOT/Eval"
python main.py --model $BACKEND --method direct --language "$L" --test_n "$N" --root_log_path "$d/saved_log" >> "$d/stdout.log" 2>> "$d/stderr.log"
rc=$?; echo "exit=$rc" >> "$d/stdout.log"; exit $rc
