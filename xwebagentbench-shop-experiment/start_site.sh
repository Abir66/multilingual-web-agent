#!/bin/bash
# Start the shop site on port 3000 (conda env xwebagentbench; takes about 2 minutes and 4 GB RAM to load).
# ours: XWAB_DET=1 makes prices and price caps the same in every language and every restart;
#       XWAB_FIXED=1 + XWAB_FIXED_LOG score the options on the English buttons and log each purchase.
cd "$(dirname "$0")"
export XWAB_DET=1 XWAB_FIXED=1 XWAB_FIXED_LOG=${XWAB_FIXED_LOG:-$PWD/fixed_log.jsonl}
exec python -m web_agent_site.app_multi --log
