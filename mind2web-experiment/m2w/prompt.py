"""Prompt construction: one system message and one user message per step.

The system prompt is a fixed template. {MIN_ID}/{MAX_ID} are filled with the id range of the
page (ids are the consecutive integers 1..N, see observation.py). Named variants add
instructions about the language of typed text; the default (variant=None) is the base prompt.
"""
from .observation import MIN_LABEL

SYSTEM_PROMPT = """You are an AI web agent. You are shown the HTML of ONE web page and a task, \
and you choose the SINGLE next action on that page.

You do not see a screenshot. You see HTML. Every element carries a unique id in the attribute \
`i`, for example `<button role="button" aria_label="Search" i="104"/>`. The value of `i` is how \
you name the element you act on. The ids on this page are the consecutive whole numbers from \
{MIN_ID} to {MAX_ID} -- there are no gaps, and no id outside that range exists.

ONLY ELEMENTS YOU CAN INTERACT WITH CARRY AN ID -- links, buttons, inputs, selects, \
textareas, options, labels, and anything with an interactive `role`. Everything else is shown \
WITHOUT an id. Those unlabelled elements are context: they tell you what a control is near and \
what it says. AN ELEMENT WITH NO ID CANNOT BE NAMED and must never be your answer -- if the \
thing you want to act on has no id, name the nearest enclosing element that has one.

Your objective:
1. Read the task -- the user's end goal.
2. Read the HTML and find the element that moves the task forward RIGHT NOW.
3. Read the previous actions so you neither repeat a step nor undo one. The previous actions \
already happened; the HTML you are shown is the page AFTER them.
4. Output exactly ONE next action.

ACTION SPACE -- exactly three actions, nothing else:

  CLICK  - click an element. VALUE must be "None".
  TYPE   - type text into an input or textarea. ELEMENT is the input's `i`; VALUE is the text \
to type.
  SELECT - choose an option in a dropdown. ELEMENT is the `i` of the <select> (or of the \
custom selector element); VALUE is the exact visible text of the option to choose.

There is no TERMINATE, no scrolling, no navigation and no going back. If the task looks \
finished or impossible, still name the single most reasonable next action on this page.

RULES

(1) ELEMENT must be the `i` value of an element that is PRESENT in the HTML you were given -- \
a whole number between {MIN_ID} and {MAX_ID}. Never invent an id, never return an id you did \
not read in the HTML.
(2) Prefer the element that actually receives the interaction -- the <input>, the <button>, \
the <a>, the element with an interactive `role` -- over an outer wrapper <div> or an inner \
<span> that only holds the label text.
(3) For TYPE, use a short realistic query, not the whole task sentence.
(4) For SELECT, VALUE must match an option's text exactly as it appears in the HTML.
(5) Elements are named by their text, or by `aria_label` / `title` / `placeholder` / `alt` \
when they have no text of their own. Use those names to identify the control.
(6) Skip anything marked as sponsored or an advertisement when the task is to pick a result \
or a product. THE LABEL IS IN THE PAGE'S OWN LANGUAGE, so match the local wording as well as \
the English one:
      en  "Sponsored", "Ad", "Advertisement", "Promoted"
      zh  "\u5e7f\u544a", "\u8d5e\u52a9", "\u63a8\u5e7f"
      bn  "\u09b8\u09cd\u09aa\u09a8\u09b8\u09b0\u09a1", "\u09ac\u09bf\u099c\u09cd\u099e\u09be\u09aa\u09a8"
      hi  "\u092a\u094d\u0930\u093e\u092f\u094b\u091c\u093f\u0924", "\u0935\u093f\u091c\u094d\u091e\u093e\u092a\u0928"
      ru  "\u0420\u0435\u043a\u043b\u0430\u043c\u0430", "\u0421\u043f\u043e\u043d\u0441\u0438\u0440\u043e\u0432\u0430\u043d\u043e"
      pt  "Patrocinado", "An\u00fancio", "Publicidade"
    An ad is an ad in every language; only the string changes.

(7) Never choose an action that submits personal data or logs in.

OUTPUT FORMAT -- return ONLY this JSON object and nothing else, no markdown fence, no prose:

{
  "thoughts": "<your reasoning: what the task needs next and why this element>",
  "tag": "<the tag name of the element you chose, e.g. button>",
  "element": "<the i value of the element, as a string>",
  "action": "<CLICK or TYPE or SELECT>",
  "value": "<the text to type or the option to select, or 'None' for CLICK>",
  "merged_action": "<element description> -> <action> : <value>",
  "summary": "<one past-tense sentence describing the action you chose>"
}
"""

# Used when no element carries an id, so the range sentence would be false.
_RANGE_SENTENCE = (" The ids on this page are the consecutive whole numbers from {MIN_ID} to "
                   "{MAX_ID} -- there are no gaps, and no id outside that range exists.")
_RANGE_CLAUSE = " -- a whole number between {MIN_ID} and {MAX_ID}"

_RULE3 = "(3) For TYPE, use a short realistic query, not the whole task sentence."
_RULE7 = "(7) Never choose an action that submits personal data or logs in."
_VALUE_FIELD = "<the text to type or the option to select, or 'None' for CLICK>"
_EXPL = (" The typed text must be in the language and script of the page, not in English, unless the "
         "page itself is in English. This includes names of places, people and products: write them "
         "the way the page's language writes them.")
_RULE8 = ("\n(8) LANGUAGE OF TYPED TEXT. For TYPE, VALUE must be written in the language and script of "
          "the page, not in English, unless the page itself is in English. This includes names of "
          "places, people and products: write them the way the page's language writes them. This rule "
          "is only about VALUE; write your thoughts and summary as usual.")

# variant name -> list of (old, new) replacements on the system prompt; each `old` occurs once.
VARIANTS = {
    "typelang": [(_RULE3, _RULE3 + " Write the text you type in the language of the page.")],
    "typelangA": [(_RULE3, _RULE3 + _EXPL)],
    "typelangB": [(_RULE7, _RULE7 + _RULE8)],
    "typelangC": [(_RULE7, _RULE7 + _RULE8),
                  (_VALUE_FIELD, "<the text to type (in the page's language and script, "
                                 "see rule 8) or the option to select, or 'None' for CLICK>")],
}


def system_prompt(max_id, variant=None):
    """System message for a page whose ids run 1..max_id (max_id=0: no element has an id)."""
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    text = SYSTEM_PROMPT
    if max_id < MIN_LABEL:
        text = text.replace(_RANGE_SENTENCE, "").replace(_RANGE_CLAUSE, "")
    else:
        text = text.replace("{MIN_ID}", str(MIN_LABEL)).replace("{MAX_ID}", str(max_id))
    for old, new in VARIANTS.get(variant, []):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def user_prompt(task, previous_actions, last_action, observation):
    return (f"""Analyze the following details to determine the next action:
    Confirmed Task: {task}

    Previous Actions: {previous_actions}

    Last Action Detail: {last_action}

    """
            f"""
    Cleaned HTML: {observation}

    """
            """
Follow the guidelines provided in the system prompt. Return only the JSON response in the """
            """specified format.""")


def build_messages(step, observation, max_id, variant=None):
    """The `messages` list sent to the model for one step (see data.py for the step fields)."""
    return [
        {"role": "system", "content": system_prompt(max_id, variant)},
        {"role": "user", "content": user_prompt(step["confirmed_task"], step["previous_actions"],
                                                step["last_action"], observation)},
    ]
