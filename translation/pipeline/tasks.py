"""Pick the 100 English tasks out of the raw Mind2Web test splits and write work/en.json.

Input: the raw Mind2Web test data (Hugging Face `osunlp/Mind2Web`, shipped there as a
password-protected zip; unzip it yourself), a folder holding test_task/, test_website/ and
test_domain/ with JSON files of task lists. `task_ids.tsv` names the 100 tasks and their split.
Kept per step: action_uid, cleaned_html, operation, target (the top-level positive candidate,
or null) and pos_candidates (backend ids as strings). raw_html and neg_candidates are dropped.
"""
import json
from pathlib import Path

TASK_IDS = Path(__file__).resolve().parent.parent / "task_ids.tsv"
SPLITS = ("test_task", "test_website", "test_domain")


def read_task_ids(path=TASK_IDS):
    """[(annotation_id, split)] in release order."""
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#"):
            annotation_id, split = line.split("\t")
            rows.append((annotation_id, split))
    return rows


def _target(action):
    for cand in action.get("pos_candidates") or []:
        if cand.get("is_top_level_target"):
            return {"backend_node_id": str(cand["backend_node_id"]), "tag": cand["tag"],
                    "is_top_level_target": True}
    return None


def keep_fields(task, split):
    return {
        "annotation_id": task["annotation_id"], "website": task["website"],
        "domain": task["domain"], "subdomain": task.get("subdomain"), "split": split,
        "confirmed_task": task["confirmed_task"], "action_reprs": task["action_reprs"],
        "actions": [{"action_uid": a["action_uid"], "cleaned_html": a["cleaned_html"],
                     "operation": a["operation"], "target": _target(a),
                     "pos_candidates": [str(c["backend_node_id"]) for c in a.get("pos_candidates") or []]}
                    for a in task["actions"]],
    }


def run(raw_dir, work):
    wanted = read_task_ids()
    split_of = dict(wanted)
    found = {}
    for split in SPLITS:
        files = sorted((Path(raw_dir) / split).glob("*.json"))
        if not files:
            raise SystemExit(f"no JSON files in {Path(raw_dir) / split}")
        for path in files:
            for task in json.load(open(path, encoding="utf-8")):
                if split_of.get(task["annotation_id"]) == split:
                    found[task["annotation_id"]] = keep_fields(task, split)
    missing = [a for a, _ in wanted if a not in found]
    if missing:
        raise SystemExit(f"{len(missing)} task ids not found in {raw_dir}, e.g. {missing[0]}")
    tasks = [found[a] for a, _ in wanted]
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "en.json", "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False)
    print(f"tasks: {len(tasks)} tasks, {sum(len(t['actions']) for t in tasks)} steps -> {work / 'en.json'}")


def load(work):
    return json.load(open(work / "en.json", encoding="utf-8"))
