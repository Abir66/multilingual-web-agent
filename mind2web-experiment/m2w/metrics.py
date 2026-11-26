"""Scoring for the offline Mind2Web agent (Deng et al. 2023 metrics, paper convention).

A step is scored on three things: the element, the operation text ("OP value"), and the typed
value. Steps with no recorded answer, skipped steps and steps with no prediction count as 0 and
stay in the denominator (the 790 steps of the 100 tasks).

  element_acc      predicted element id is one of the gold ids
  op_f1            F1 of the word sets of "OP value" (prediction vs gold), the paper's operation F1
  step_acc         strict, the Mind2Web standard: element right AND op_f1 == 1
  step_acc_loose   element right AND operation equal AND typed words equal after NFKC + case-folding
  task_success     every step of the task is strictly right (tasks with a no-answer step cannot succeed)

Each is also reported per operation (CLICK, TYPE, SELECT).
"""
import collections
import unicodedata

OPS = ("CLICK", "TYPE", "SELECT")


def _words(s, fold=False):
    s = unicodedata.normalize("NFKC" if fold else "NFC", str(s))
    return set((s.casefold() if fold else s).split())


def f1(pred, gold):
    """Word-set F1; 1.0 if both are empty, 0.0 if exactly one is."""
    pred, gold = _words(pred), _words(gold)
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def score_step(step, pred):
    """Score one step. `pred` = parse() dict, or None for a skipped / missing step."""
    gold_ids = set(step["gt_element_ids"])
    zero = {"op": step["gt_op"], "element": 0, "f1": 0.0, "strict": 0, "loose": 0}
    if not gold_ids or not pred:
        return zero
    element = int(pred.get("element") in gold_ids)
    op, value = pred.get("action") or "", pred.get("value") or ""
    f = f1(f"{op} {value}".strip(), f"{step['gt_op']} {step['gt_value']}".strip())
    same_value = _words(value, fold=True) == _words(step["gt_value"], fold=True)
    return {"op": step["gt_op"], "element": element, "f1": f,
            "strict": int(element and f == 1.0),
            "loose": int(element and op == step["gt_op"] and same_value)}


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _summary(rows):
    return {"n_steps": len(rows),
            "element_acc": _mean([r["element"] for r in rows]),
            "op_f1": _mean([r["f1"] for r in rows]),
            "step_acc": _mean([r["strict"] for r in rows]),
            "step_acc_loose": _mean([r["loose"] for r in rows])}


def aggregate(scored):
    """`scored` = list of (annotation_id, score_step result), one per step of the dataset."""
    rows = [s for _, s in scored]
    tasks = collections.defaultdict(list)
    for aid, s in scored:
        tasks[aid].append(s["strict"])
    out = _summary(rows)
    out["task_success"] = _mean([int(all(v)) for v in tasks.values()])
    out["n_tasks"] = len(tasks)
    out["by_op"] = {op: _summary([r for r in rows if r["op"] == op]) for op in OPS}
    return out
