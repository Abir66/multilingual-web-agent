"""Load a dataset file (`{lang}.json`, a list of tasks) into a flat list of steps.

Task:   annotation_id, website, domain, subdomain, split, confirmed_task,
        action_reprs (history lines of steps 0..n-2), actions
Action: action_uid, cleaned_html, operation {op, value, original_op},
        target (may be null), pos_candidates (gold backend_node_id strings; empty = no answer)

One step = one (task, action) pair, answered on that action's page. The history shown to the
model is the gold history of the earlier steps (teacher forcing).
"""
import json


def _step(task, k, action, reprs, confirmed_task):
    gold = {str(i) for i in action.get("pos_candidates") or []}
    target = action.get("target") or {}
    if target.get("backend_node_id") is not None:
        gold.add(str(target["backend_node_id"]))
    op = action.get("operation") or {}
    return {
        "annotation_id": task["annotation_id"],
        "action_uid": action["action_uid"],
        "step_index": k,
        "n_steps_in_task": len(task["actions"]),
        "confirmed_task": confirmed_task,
        "previous_actions": list(reprs[:k]),
        "last_action": reprs[k - 1] if k > 0 else "",
        "cleaned_html": action["cleaned_html"],
        "gt_element_ids": sorted(gold),
        "gt_op": op.get("op"),
        "gt_value": op.get("value") or "",
    }


def _flatten(tasks, task_sentences=None):
    steps = []
    for i, task in enumerate(tasks):
        sentence = task["confirmed_task"] if task_sentences is None else task_sentences[i]
        for k, action in enumerate(task["actions"]):
            steps.append(_step(task, k, action, task["action_reprs"], sentence))
    return steps


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_steps(path):
    """Dataset file -> list of step dicts."""
    return _flatten(_load(path))


def load_mixed(task_file, page_file):
    """Task sentence from `task_file`; page, history, gold answers and ids from `page_file`.

    Both files must list the same tasks in the same order. The operation (so gt_value) is the
    page language's.
    """
    task_src, page_src = _load(task_file), _load(page_file)
    assert len(task_src) == len(page_src)
    for tt, pt in zip(task_src, page_src):
        assert tt["annotation_id"] == pt["annotation_id"]
        assert [a["action_uid"] for a in tt["actions"]] == [a["action_uid"] for a in pt["actions"]]
    return _flatten(page_src, [t["confirmed_task"] for t in task_src])
