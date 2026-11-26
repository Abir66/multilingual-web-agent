"""Parse the model's raw reply into a prediction dict.

`parse_status` says how it went: ok, empty (no text), no_json, bad_json (JSON-shaped but does
not decode, or not an object) or missing_fields (no element id or no recognised action).
"""
import json
import re

ACTIONS = ("CLICK", "TYPE", "SELECT")

# JSON schema of the reply, in the Gemini (upper-case type) dialect. `thoughts` comes first so
# the model reasons before it commits to an element.
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "thoughts": {"type": "STRING",
                     "description": "reasoning: what the task needs next and why this element"},
        "tag": {"type": "STRING", "description": "tag name of the chosen element"},
        "element": {"type": "STRING",
                    "description": "the i attribute value of the chosen element"},
        "action": {"type": "STRING", "enum": ["CLICK", "TYPE", "SELECT"]},
        "value": {"type": "STRING",
                  "description": "text to type or option to select; 'None' for CLICK"},
        "merged_action": {"type": "STRING"},
        "summary": {"type": "STRING", "description": "past-tense summary of the action"},
    },
    "required": ["thoughts", "element", "action", "value"],
}


def openrouter_schema():
    """The same schema in standard JSON-schema form (lower-case types, no extra properties)."""
    def conv(o):
        if isinstance(o, dict):
            return {k: (v.lower() if k == "type" and isinstance(v, str) else conv(v))
                    for k, v in o.items()}
        return o
    schema = conv(RESPONSE_SCHEMA)
    schema["additionalProperties"] = False
    return schema


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_OBJ = re.compile(r"\{.*\}", re.DOTALL)
_ID = re.compile(r"\d+")


def _extract_json_text(text):
    m = _FENCE.search(text)
    if m and _OBJ.search(m.group(1)):
        return _OBJ.search(m.group(1)).group(0)
    m = _OBJ.search(text)
    return m.group(0) if m else None


def _normalise_action(raw):
    if not raw:
        return ""
    up = str(raw).strip().upper()
    for a in ACTIONS:
        if a in up:
            return a
    return ""


def _normalise_value(raw, action):
    """CLICK has no value; "None"/"null"/"n/a"/empty mean no value."""
    if raw is None:
        return ""
    v = str(raw).strip()
    if v.lower() in ("none", "null", "n/a", "") or action == "CLICK":
        return ""
    return v


def _normalise_element(raw):
    """First run of digits in the model's id (handles `i="104"`, `#104`, `104 (input)`)."""
    if raw is None:
        return ""
    m = _ID.search(str(raw))
    return m.group(0) if m else ""


def parse(text, label_map=None):
    """Raw model text -> prediction dict (never raises).

    With `label_map` ({shown id: backend_node_id}, from observation.render) the element is
    converted to the backend id; an id missing from the map (an invented id) becomes "?<id>" so
    it never equals a gold id. Without it the element is the id exactly as the model wrote it.
    """
    pred = {
        "raw_response": text,
        "parse_status": "ok",
        "thoughts": "", "tag": "", "element": "", "action": "", "value": "",
        "merged_action": "", "summary": "",
    }
    if not text or not text.strip():
        pred["parse_status"] = "empty"
        return pred

    blob = _extract_json_text(text)
    if blob is None:
        pred["parse_status"] = "no_json"
        return pred
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        try:  # single quotes / trailing comma
            data = json.loads(re.sub(r",\s*([}\]])", r"\1", blob.replace("'", '"')))
        except json.JSONDecodeError:
            pred["parse_status"] = "bad_json"
            return pred
    if not isinstance(data, dict):
        pred["parse_status"] = "bad_json"
        return pred

    for key in ("thoughts", "tag", "merged_action", "summary"):
        if data.get(key) is not None:
            pred[key] = str(data[key])
    pred["element_raw"] = data.get("element")
    pred["action_raw"] = data.get("action")
    pred["value_raw"] = data.get("value")
    label = _normalise_element(data.get("element"))
    if label_map is None:
        pred["element"] = label
    else:
        pred["element_label"] = label
        pred["element"] = label_map.get(label, "?" + label if label else "")
    pred["action"] = _normalise_action(data.get("action"))
    pred["value"] = _normalise_value(data.get("value"), pred["action"])
    if not pred["element"] or not pred["action"]:
        pred["parse_status"] = "missing_fields"
    return pred
