"""
context.py - Context management: keep a long session inside the 16k context.

Measured problem (progress review 2): with every tool output cut to 2,048
tokens, three of our five long tasks still grew past 16,384 tokens, mostly
because (1) old tool outputs stay in full long after they were used and
(2) the model writes long free-text replies (up to the 512-token limit).

What this module does (run_session.py --ctx):
  1. Short-reply rule added to the system prompt (SHORT_REPLY_RULE).
  2. Shrinking used turns: when a new user turn starts, the tool outputs of
     the previous turn are cut to their first OLD_TOOL tokens and the model's
     free text in that turn to OLD_REPLY tokens. Tool calls are kept exactly.
     User messages are never touched (the early details live there).
     Only the previous turn changes, and only once, so prompt caching still
     reuses everything before it.
  3. Budget guard: if the prompt would still not fit (context minus the reply
     budget), older turns are shrunk further, step by step, and as a last
     resort earlier tool outputs of the current turn too.

Token counts come from the same tokenizer as the model: llama-server's
/tokenize and /detokenize in the harness, the Hugging Face tokenizer when
building LoRA training data, or about 3 characters per token without either.
"""

import json
import re
import urllib.request

SHORT_REPLY_RULE = (
    "When you answer the user in text, use one short sentence. Never repeat, "
    "list or summarize tool outputs; the user can see them."
)

CALL_RE = re.compile(r"<tool_call>\s*.*?\s*</tool_call>", re.S)

# (tool tokens, reply tokens) for older turns, tried in order by the budget guard
GUARD_LEVELS = [(128, 32), (64, 16), (0, 0)]


class ServerTokens:
    """Exact tokens through llama-server."""

    def __init__(self, url):
        self.url = url.rstrip("/")

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())

    def ids(self, text):
        return self._post("/tokenize", {"content": text})["tokens"]

    def text(self, ids):
        return self._post("/detokenize", {"tokens": ids})["content"]


class HFTokens:
    """Exact tokens through a Hugging Face tokenizer (tokenizers.Tokenizer or
    transformers tokenizer)."""

    def __init__(self, tok):
        self.tok = tok

    def ids(self, text):
        try:
            enc = self.tok.encode(text, add_special_tokens=False)   # tokenizers / transformers
        except TypeError:
            enc = self.tok.encode(text)
        return enc.ids if hasattr(enc, "ids") else list(enc)

    def text(self, ids):
        return self.tok.decode(ids)


class CharTokens:
    """No tokenizer: about 3 characters per token (oracle runs without a server)."""

    def ids(self, text):
        return list(range((len(text) + 2) // 3))

    def text(self, ids):
        raise NotImplementedError


def count(ops, text):
    return len(ops.ids(text))


def head(ops, text, n):
    """First n tokens of text, or the text itself if it is already short.
    Returns (text, total_tokens)."""
    if isinstance(ops, CharTokens):
        total = (len(text) + 2) // 3
        return (text if total <= n else text[:n * 3]), total
    ids = ops.ids(text)
    if len(ids) <= n:
        return text, len(ids)
    return (ops.text(ids[:n]) if n > 0 else ""), len(ids)


def shrink_tool(ops, content, n):
    if n <= 0:
        return "[older tool output removed]"
    kept, total = head(ops, content, n)
    if kept == content:
        return content
    return kept + f" ...[older tool output shortened, {total} tokens total]"


def shrink_reply(ops, content, n):
    """Keep every <tool_call> block exactly; cut the free text around them."""
    calls = CALL_RE.findall(content)
    prose = CALL_RE.sub("", content).strip()
    if not prose:
        return content
    if n <= 0:
        short = ""
    else:
        kept, total = head(ops, prose, n)
        short = prose if kept == prose else kept + " ...[reply shortened]"
    return "\n".join([p for p in [short] + calls if p])


def compact_turn(messages, turn, ops, tool_n, reply_n):
    """Shrink one finished turn (tool outputs and the model's free text).
    A message is only ever shrunk to a smaller level than it has now."""
    changed = False
    for m in messages:
        if m.get("turn") != turn or m["role"] == "user":
            continue
        level = m.get("level")
        if level is not None and level <= tool_n:
            continue
        if m["role"] == "tool":
            new = shrink_tool(ops, m["content"], tool_n)
        else:
            new = shrink_reply(ops, m["content"], reply_n)
        if new != m["content"]:
            m["content"] = new
            changed = True
        m["level"] = tool_n
    return changed


def fit_budget(messages, current_turn, ops, render_fn, budget):
    """Render the prompt; if it is over budget, shrink older turns step by step,
    then earlier tool outputs of the current turn. Returns (prompt, tokens, level)."""
    prompt = render_fn(messages)
    n = count(ops, prompt)
    if n <= budget:
        return prompt, n, None
    for tool_n, reply_n in GUARD_LEVELS:
        for t in range(current_turn):
            compact_turn(messages, t, ops, tool_n, reply_n)
        prompt = render_fn(messages)
        n = count(ops, prompt)
        if n <= budget:
            return prompt, n, f"older turns at {tool_n}"
    # last resort: earlier tool outputs of the current turn (keep the newest one)
    current_tools = [m for m in messages if m.get("turn") == current_turn and m["role"] == "tool"]
    for cut in (512, 256, 64):
        for m in current_tools[:-1]:
            m["content"] = shrink_tool(ops, m["content"], cut)
        prompt = render_fn(messages)
        n = count(ops, prompt)
        if n <= budget:
            return prompt, n, f"current turn at {cut}"
    return prompt, n, "over budget"
