"""Command line: python -m pipeline {tasks,extract,glossary,translate,build,check,all} [options]."""
import argparse
import json
from pathlib import Path

from . import build, check, extract, glossary, llm, tasks, translate

LANGS = "bn,hi,es,pt,zh,ru"
HERE = Path(__file__).resolve().parent.parent


def from_release(path, limit):
    """English tasks from a released or old-format en file instead of the raw Mind2Web zip."""
    split_of = dict(tasks.read_task_ids())
    out = []
    for t in json.load(open(path, encoding="utf-8")):
        aid = t["annotation_id"].removeprefix("en_")
        if aid not in split_of:
            raise SystemExit(f"task {aid} in {path} is not in task_ids.tsv")
        out.append({**t, "annotation_id": aid, "split": split_of[aid], "actions": [
            {**a, "action_uid": a["action_uid"].removeprefix("en_"),
             "pos_candidates": a.get("pos_candidates", [])} for a in t["actions"]]})
    order = [a for a, _ in tasks.read_task_ids()]
    return sorted(out, key=lambda t: order.index(t["annotation_id"]))[:limit]


def main():
    ap = argparse.ArgumentParser(prog="pipeline", description=__doc__)
    ap.add_argument("step", choices=["tasks", "extract", "glossary", "translate", "build", "check", "all"])
    ap.add_argument("--langs", default=LANGS, help=f"comma list, default {LANGS}")
    ap.add_argument("--raw", help="folder with the unzipped raw Mind2Web test splits (step tasks)")
    ap.add_argument("--from-release", help="use this en.json instead of --raw (step tasks)")
    ap.add_argument("--limit", type=int, default=100, help="only the first N tasks (step tasks)")
    ap.add_argument("--work", default="work", help="working folder (default work/)")
    ap.add_argument("--out", default="out", help="output folder (default out/)")
    args = ap.parse_args()
    llm.load_dotenv(HERE / ".env")
    langs = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    work, out = Path(args.work), Path(args.out)
    steps = ["tasks", "extract", "glossary", "translate", "build", "check"] if args.step == "all" else [args.step]
    workers = int(llm.env("LLM_WORKERS", "8"))   # read now, so a bad value fails before any spend
    client = llm.Client() if {"glossary", "translate"} & set(steps) else None
    try:
        for step in steps:
            if step == "tasks" and args.from_release:
                work.mkdir(parents=True, exist_ok=True)
                with open(work / "en.json", "w", encoding="utf-8") as f:
                    json.dump(from_release(args.from_release, args.limit), f, ensure_ascii=False)
            elif step == "tasks":
                if not args.raw:
                    raise SystemExit("step tasks needs --raw DIR or --from-release FILE")
                tasks.run(args.raw, work)
                if args.limit < 100:
                    data = tasks.load(work)[:args.limit]
                    json.dump(data, open(work / "en.json", "w", encoding="utf-8"), ensure_ascii=False)
            elif step == "extract":
                extract.run(tasks.load(work), work)
            elif step in ("glossary", "translate"):
                units = [json.loads(x) for x in open(work / "units.jsonl", encoding="utf-8")]
                bundles = [json.loads(x) for x in open(work / "bundles.jsonl", encoding="utf-8")]
                if step == "glossary":
                    glossary.run(units, bundles, langs, client, work)
                else:
                    translate.run(units, bundles, langs, client, work, workers)
            elif step == "build":
                build.run(tasks.load(work), ["en"] + langs, work, out)
            elif step == "check":
                check.run(out, langs)
    except (llm.Fatal, llm.SpendCapReached) as exc:
        raise SystemExit(f"stopped: {exc}") from None
    finally:
        if client is not None:
            print(f"total spend ${client.spent:.4f} over {client.calls} calls ({client.provider}, {client.model})")
