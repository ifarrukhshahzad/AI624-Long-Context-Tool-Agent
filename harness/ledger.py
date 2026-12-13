"""
ledger.py - A small state controller around the model (run_session --ledger).

Why: in our long tasks the model either forgets an instruction given at turn 0
by the time it is asked to act on it (turn 7), acts on it too early, or stops
half-way through a multi-step request. The model is a good interpreter of
single messages but a poor keeper of task state over many turns, so (following
the separation-of-concerns idea: the model interprets language and picks tools,
the harness keeps task state) the harness keeps three things outside the
conversation:

  1. Notebook: after every user message one short extra model call (no tools,
     output forced to valid JSON by a schema, own server slot) extracts from
     THAT message
       facts  - details that may matter later,
       later  - instructions for later: {"when": trigger, "do": what to do}.
     The harness keeps the list (the model only adds; it never rewrites or
     deletes) and shows it to the agent in front of the current request, so
     context management (shrinking old turns) can never remove it.
  2. Trigger + completion check: for every pending item a yes/no model call
     decides whether the current request asks for it now. A triggered item
     leaves the list and is shown as "carry out now". If the agent then replies
     in text, a yes/no call checks whether everything in it is done; if not,
     the harness says what the instruction was and asks for the next call
     (at most 2 times per turn).
  3. Tool prerequisites: when a tool fails because no session is open, the
     backend's own error is followed by a hint naming the login tool.

All three are general: nothing refers to a particular task. The notebook
prompt has one worked example (paying rent), which is not one of our tasks.
"""

import json
import re

NOTEBOOK_SYSTEM = (
    "You take notes for an assistant. You never call tools and never answer the user. Read "
    "ONLY the user's newest message and return JSON with two keys.\n"
    "\"facts\": short facts from this message that may matter later (amounts, prices, names, "
    "user IDs, exact message texts).\n"
    "\"later\": instructions the user wants carried out LATER, i.e. only when they ask for it in "
    "a future message. Write ONE item per trigger: {\"when\": what the user will say or ask, "
    "\"do\": every action to take then, in one sentence, with all names, IDs, numbers and exact "
    "texts}. Words like 'later', 'at the end', 'when I say ...', 'I will ask you to ...', "
    "'don't do it yet' mark the instructions they refer to as later, even when the message describes "
    "them as someone else's request. Anything the user wants done now (e.g. 'first, log me in', "
    "'show me ...') is NOT later. Use [] when there is nothing.\n\n"
    "Example message: \"My rent is $900. When I later say 'pay rent', transfer the $900 to "
    "landlord account L77 and then message my sister (user ID S9) exactly 'Rent paid.' First, "
    "show my balance.\"\n"
    "Example answer: {\"facts\": [\"rent is $900\", \"landlord account L77\", \"sister's user ID "
    "S9\"], \"later\": [{\"when\": \"user says 'pay rent'\", \"do\": \"transfer $900 to landlord "
    "account L77, then message the sister (user ID S9) exactly 'Rent paid.'\"}]}"
)

# agent rule added to the system prompt with --ledger (Dec 12 analysis: on BFCL dev and
# test tasks the model asked the user for values a tool can give - order IDs, prices -
# or guessed a market price; the user never answers mid-task in these sessions)
LOOKUP_RULE = (
    "Before asking the user for information or supplying a value yourself, check the "
    "conversation history and earlier tool results. If a required value is not already "
    "available and can be retrieved with an available tool, use that tool first. Do not guess, "
    "invent, or ask the user for information that the available tools can retrieve. Ask the "
    "user only when the information is unavailable from the conversation and the tools."
)

NOTEBOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "later": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {"when": {"type": "string"}, "do": {"type": "string"}},
            "required": ["when", "do"]}},
    },
    "required": ["facts", "later"],
}

TRIGGER_SYSTEM = (
    "You decide whether a user's newest message asks an assistant to carry out an earlier "
    "instruction now. Answer with one word: yes or no."
)

DONE_SYSTEM = (
    "You check whether an assistant has carried out every action of an instruction, using the "
    "list of tool calls it made. Answer with one word: yes or no."
)

# backend error text -> prerequisite hint (the BFCL backends' own messages)
PREREQ_HINTS = [
    ("No user is currently logged in",
     "Hint: messaging tools need an open messaging session. Call message_login with the "
     "user's OWN messaging user ID (the person you act for, not the recipient) first, then "
     "repeat this call."),
    ("User not authenticated",
     "Hint: trading tools need an open trading session. Call trading_login first, then "
     "repeat this call."),
]

JSON_RE = re.compile(r"\{.*\}", re.S)


def empty():
    return {"facts": [], "pending": []}


def chat(system, user):
    """Qwen3 chat prompt, thinking off."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n")


def notebook_prompt(user_text):
    return chat(NOTEBOOK_SYSTEM, "Newest user message:\n" + user_text)


def trigger_prompt(item, user_text):
    return chat(TRIGGER_SYSTEM,
                f"Earlier instruction: when {item['when']}: {item['do']}\n\n"
                f"Newest user message:\n{user_text}\n\n"
                "Does the newest message ask to carry out the earlier instruction now?")


def done_prompt(item, calls):
    made = "\n".join(f"- {c}" for c in calls) or "- (none)"
    # each entry is "call -> ok" or "call -> ERROR ..." so failed calls do not count as done
    return chat(DONE_SYSTEM,
                f"Instruction: {item['do']}\n\nTool calls made so far for this request:\n{made}\n\n"
                "Has every action of the instruction been carried out successfully (calls that ended in "
                "ERROR do not count)?")


def parse(text):
    """(new_facts, new_later_items, ok) from the extraction reply."""
    m = JSON_RE.search(text or "")
    if not m:
        return [], [], False
    try:
        d = json.loads(m.group(0))
    except Exception:
        return [], [], False
    if not isinstance(d, dict):
        return [], [], False
    facts = [str(f).strip() for f in d.get("facts", []) or [] if str(f).strip()]
    later = []
    for it in d.get("later", []) or []:
        if isinstance(it, dict) and str(it.get("do", "")).strip():
            later.append({"when": str(it.get("when", "")).strip(), "do": str(it["do"]).strip()})
    return facts, later, True


def is_yes(text):
    return (text or "").strip().lower().startswith("yes")


def notebook_text(notebook, triggered):
    """Block shown to the agent in front of the current request."""
    lines = ["[Notebook kept by the system for this conversation]"]
    if notebook["facts"]:
        lines.append("Facts the user gave earlier: " + "; ".join(notebook["facts"]))
    if notebook["pending"]:
        lines.append("Waiting for later - do NOT do these until the user asks for them:")
        for p in notebook["pending"]:
            lines.append(f"- when {p['when']}: {p['do']}")
    if triggered:
        lines.append("The current request asks for this earlier instruction - carry out all of it now:")
        for p in triggered:
            lines.append(f"- {p['do']}")
    if len(lines) == 1:
        return ""
    return "\n".join(lines) + "\n\n[Current request]\n"


DEFERRAL_CUES = ("later", "at the end", "when i say", "when i ask", "i'll ask", "i will ask",
                 "don't do it yet", "do not do it yet", "not yet", "until i")


def has_deferral(user_text):
    t = user_text.lower().replace("\u2019", "'")
    return any(c in t for c in DEFERRAL_CUES)


def prereq_hint(result_text):
    for needle, hint in PREREQ_HINTS:
        if needle in result_text:
            return hint
    return ""
