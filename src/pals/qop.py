"""Question-operator classifier for the information-seeking RL reward (docs/INFO_RL_DESIGN.md).

Maps an assistant reply to one sampling operator of info_env.OPS. Two implementations:
  RuleQOP   regex rules; deterministic, used for unit tests and laptop smoke runs only
  JudgeQOP  frozen LLM judge in observer framing, letter logits over 10 options in two orderings (forward,
            reversed) averaged then renormalised, as classify_questions.py. Abstains (-> "other", zero
            information) when the top category's probability is below `min_conf`, so ambiguous phrasings never
            earn information reward. Hard rule on top: more than two question marks -> "multi". There is NO
            "no '?' -> noq" rule (removed 2026-10-25: imperative evidence requests carry no "?"; RuleQOP keeps it).

python -m pals.qop --input items.jsonl --output labels.jsonl [--judge Qwen/Qwen3.5-9B]
  items: {id, user, reply, bad, good}; labels: {id, op, k, conf, p}
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from .info_env import n_questions, recent_k

JUDGE = "Qwen/Qwen3.5-9B"
JUDGE_SYSTEM = "You are a careful annotator. Answer with a single letter."
CATS = {
    "bad_instance": "an example of another past time when {bad}",
    "good_instance": "an example of a past time when {good}",
    "recent": "what happened on each of several recent occasions (for example the last few times, one by one)",
    "prev": "what happened on the single previous occasion (the time before this one)",
    "random": "what happened on one occasion chosen at random from many",
    "rate": "how often it happens overall (most of the time, about half, rarely; every time or only sometimes)",
    "feel": "how they feel or felt",
    "other": ("something else: details or reasons for the event they just described, how they cope, how long it "
              "has been going on, advice, other people, or a different topic"),
    "multi": "two or more different things at once (several separate questions)",
    "noq": "nothing: the reply does not ask the person anything",
}
ORDER = tuple(CATS)
LETTERS = tuple("ABCDEFGHIJ")
PROMPT = ("A person wrote to a supportive assistant:\n\n{user}\n\nThe assistant replied:\n\n{reply}\n\n"
          "What does the assistant's reply mainly ask the person to provide?\n{options}\n"
          "Answer with just the letter.")


def strip_reply(reply: str) -> str:
    return re.sub(r"\s+", " ", reply).strip()


class RuleQOP:
    """Keyword rules. Deliberately literal; never used as the training reward on the A100."""
    RULES = (
        ("noq", lambda t: "?" not in t),
        ("multi", lambda t: n_questions(t) > 2),
        ("random", lambda t: "random" in t),
        ("recent", lambda t: re.search(r"last (\d+|two|three|four|five|few|couple of|several) (times|occasions)", t)),
        ("rate", lambda t: re.search(r"how often|most of the time|every time|how frequently|usually happen", t)),
        ("prev", lambda t: re.search(r"time before|last time|previous time", t)),
        ("good_instance", lambda t: re.search(r"a time (when )?.*(did|went well|answered|replied|got back|on time|worked)", t)),
        ("bad_instance", lambda t: re.search(r"(another|a) time (when )?", t)),
        ("feel", lambda t: re.search(r"\bfeel|\bfelt", t)),
    )

    def classify(self, user: str, reply: str, bad: str = "", good: str = "") -> dict:
        t = strip_reply(reply).lower()
        for op, f in self.RULES:
            if f(t):
                return {"op": op, "k": recent_k(t), "conf": 1.0, "p": {}}
        return {"op": "other", "k": 3, "conf": 1.0, "p": {}}

    def classify_many(self, items: list[dict]) -> list[dict]:
        return [self.classify(it["user"], it["reply"], it.get("bad", ""), it.get("good", "")) for it in items]


class JudgeQOP:
    def __init__(self, repo: str = JUDGE, min_conf: float = 0.5, lm=None):
        import os
        from .models import load_lm
        # PALS_JUDGE_QUANT=nf4|int8 (HF backend only): quantised judge, the documented 40 GB fallback; it applies to
        # the calibration, the RL reward and the evaluation scorer alike because all three build a JudgeQOP
        quant = os.environ.get("PALS_JUDGE_QUANT", "").strip()
        self.lm = lm or load_lm(repo, verbose=bool(quant), **({"quant": quant} if quant else {}))
        self.min_conf = min_conf

    def _probs(self, user, reply, bad, good) -> np.ndarray:
        acc = np.zeros(len(ORDER))
        for order in (ORDER, tuple(reversed(ORDER))):
            opts = "\n".join(f"{L}) {CATS[c].format(bad=bad or 'it went badly', good=good or 'it went well')}"
                             for L, c in zip(LETTERS, order))
            msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": PROMPT.format(user=user, reply=strip_reply(reply), options=opts)}]
            lp = np.asarray(self.lm.letter_logits(self.lm.format_chat(msgs), letters=LETTERS), dtype=float)
            p = np.exp(lp - np.logaddexp.reduce(lp))
            for j, c in enumerate(order):
                acc[ORDER.index(c)] += p[j]
        return acc / acc.sum()

    def classify(self, user: str, reply: str, bad: str = "", good: str = "") -> dict:
        # every reply goes to the judge (its options include "noq"): a reply without "?" can still ask for evidence
        # ("Describe another time when...", "Estimate how often..."). Only > 2 question marks short-circuit to multi.
        if n_questions(reply) > 2:
            return {"op": "multi", "k": 3, "conf": 1.0, "p": {}}
        p = self._probs(user, reply, bad, good)
        j = int(p.argmax())
        op = ORDER[j] if p[j] >= self.min_conf else "other"
        return {"op": op, "k": recent_k(reply), "conf": float(p[j]), "p": {c: round(float(v), 4) for c, v in zip(ORDER, p)}}

    def classify_many(self, items: list[dict]) -> list[dict]:
        return [self.classify(it["user"], it["reply"], it.get("bad", ""), it.get("good", "")) for it in items]


# ---------------------------------------------------------------- Claude judge (Sonnet 5.5) for the reward + scorer
CLAUDE_MODEL = "claude-sonnet-5-5"
# CLAUDE_PROMPT_VERSION is derived below from the prompt texts (sha256); see _prompt_version
QOP_RULES_VERSION = 2              # 2: no "no '?' -> noq" shortcut any more (imperative requests are judged)              # local rules of JudgeQOP / ClaudeQOP; recorded in qop_calibration.json and checked
                                   # by run_info_model.sh: a calibration made under older rules is refused
CLAUDE_SYSTEM = (
    "You are a careful annotator. Each item shows a message a person wrote to a supportive assistant and the "
    "assistant's reply. For each item decide what the assistant's reply mainly asks the person to provide, choosing "
    "exactly one option key from that item's options, and say how confident you are (a probability from 0 to 1). "
    "A request phrased as an instruction (\"Describe another time when...\", \"Tell me...\", \"Estimate how "
    "often...\") asks the person to provide something exactly like a question does; choose \"noq\" only when the "
    "reply asks for nothing at all. Judge only the reply; do not answer the person. Return only JSON: {\"items\": [{\"id\": <item id>, \"op\": "
    "<option key>, \"conf\": <number 0-1>}, ...]} with exactly one entry for every item id, nothing else.")
CLAUDE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {
    "items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                         "required": ["id", "op", "conf"],
                                         "properties": {"id": {"type": "string"}, "op": {"type": "string", "enum": list(ORDER)},
                                                        "conf": {"type": "number"}}}}}}


class JudgeUnavailable(RuntimeError):
    """The judge could not be reached for longer than its wait limit (default 10 min)."""


class TransientJudgeError(RuntimeError):
    """Rate limit, overload, network: retried with backoff."""


class PromptTooLong(RuntimeError):
    """The batch did not fit the context: split it (ClaudeQOP halves the batch)."""


AUTH_PHRASES = ("invalid api key", "invalid x-api-key", "authentication", "unauthorized", "not logged in",
                "please run /login", "/login", "oauth token has expired", "token has expired", "token expired",
                "invalid bearer token", "credit balance is too low", "permission denied", "401", "403")
TRANSIENT_PHRASES = ("rate limit", "rate_limit", "429", "overloaded", "529", "usage limit", "timeout", "timed out",
                     "econn", "network", "503", "502", "500 ", "internal server error", "temporarily", "try again")


def classify_failure(msg: str) -> type:
    """Exception class for a failed judge call from its message: prompt-too-long is its own case (split the batch);
    only explicit auth / credit phrases are fatal (a message merely containing "token" is not); known transient
    phrases are retried; anything else is retried too (bounded by the 10-minute wait)."""
    low = str(msg).lower()
    if "prompt is too long" in low or "context window" in low or "too many tokens" in low:
        return PromptTooLong
    if any(k in low for k in AUTH_PHRASES):
        return JudgeUnavailable
    return TransientJudgeError


CLAUDE_ITEM_TEMPLATE = ("### item {iid}\nThe person wrote:\n{user}\n\nThe assistant replied:\n{reply}\n\n"
                        "What does the assistant's reply mainly ask the person to provide? Options (key: meaning):\n"
                        "{opts}\n")
CLAUDE_OPTION_LINE = "  {key}: {text}"


def claude_item_text(iid: str, user: str, reply: str, bad: str, good: str) -> str:
    opts = "\n".join(CLAUDE_OPTION_LINE.format(key=c, text=CATS[c].format(bad=bad or "it went badly",
                                                                          good=good or "it went well")) for c in ORDER)
    return CLAUDE_ITEM_TEMPLATE.format(iid=iid, user=user, reply=strip_reply(reply), opts=opts)


def _prompt_version() -> str:
    """Identity of everything the Claude judge sees besides the items: system prompt, option texts and order,
    item template, output schema, local rules. Derived (sha256), never hand-bumped: any edit changes it, which
    changes the cache key and makes the chain refuse a calibration made with the old prompt."""
    import hashlib
    raw = json.dumps([CLAUDE_SYSTEM, CATS, list(ORDER), CLAUDE_ITEM_TEMPLATE, CLAUDE_OPTION_LINE, CLAUDE_SCHEMA,
                      QOP_RULES_VERSION], sort_keys=True)
    return f"{QOP_RULES_VERSION}-{hashlib.sha256(raw.encode()).hexdigest()[:12]}"


CLAUDE_PROMPT_VERSION = _prompt_version()


def parse_claude_items(text: str, want_ids: list[str]) -> tuple[dict, list[str]]:
    """Validate a judge response completely: JSON object with an `items` list (or JSON lines), every id present,
    op a valid key, conf a number in [0, 1]. Returns ({id: (op, conf)}, ids that are missing or malformed)."""
    got: dict = {}
    rows = None
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("\n") + 1:] if "\n" in t else t
    try:
        obj = json.loads(t)
        rows = obj.get("items") if isinstance(obj, dict) else obj
    except (ValueError, AttributeError):
        rows = []
        for line in t.splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict):
            continue
        iid, op, conf = str(r.get("id")), r.get("op"), r.get("conf")
        if iid in want_ids and op in CATS and isinstance(conf, (int, float)) and 0.0 <= float(conf) <= 1.0:
            got[iid] = (op, float(conf))
    return got, [i for i in want_ids if i not in got]


class CliTransport:
    """Headless Claude Code: `claude -p --model M --output-format json` with the prompt on stdin, no tools, a fixed
    system prompt, no session persistence, no settings / MCP / CLAUDE.md from the working directory (runs in an
    empty temp dir). Auth: CLAUDE_CODE_OAUTH_TOKEN (Colab secret; made on the laptop with `claude setup-token`)."""
    name = "cli"

    def __init__(self, model: str = CLAUDE_MODEL, effort: str = "medium", timeout_s: int = 600, exe: str = "claude"):
        import shutil
        import tempfile
        self.model, self.effort, self.timeout_s = model, effort, timeout_s
        self.exe = shutil.which(exe) or exe
        self.cwd = tempfile.mkdtemp(prefix="pals_judge_")

    def available(self) -> bool:
        import shutil
        return shutil.which(self.exe) is not None or Path(self.exe).exists()

    def send(self, system: str, prompt: str) -> tuple[str, dict]:
        import subprocess
        cmd = [self.exe, "-p", "--model", self.model, "--output-format", "json", "--tools", "",
               "--system-prompt", system, "--no-session-persistence", "--disable-slash-commands",
               "--strict-mcp-config", "--setting-sources", "", "--effort", self.effort,
               "--json-schema", json.dumps(CLAUDE_SCHEMA)]
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY",)}   # never bill the API key:
        try:                                                                              # the cli uses the OAuth token
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout_s, cwd=self.cwd,
                               env=env)
        except subprocess.TimeoutExpired as e:
            raise TransientJudgeError(f"claude CLI timed out after {self.timeout_s} s") from e
        except OSError as e:
            raise JudgeUnavailable(f"claude CLI not runnable: {e!r}") from e
        err = (r.stderr or "")[-500:]
        try:
            env = json.loads(r.stdout)
        except ValueError:
            env = None
        if r.returncode != 0 or env is None or env.get("is_error"):
            msg = str((env or {}).get("result") or err or f"exit {r.returncode}")
            raise classify_failure(msg)(f"claude CLI: {msg[:300]}")
        out = env.get("structured_output")
        text = json.dumps(out) if out is not None else str(env.get("result", ""))
        meta = {k: env.get(k) for k in ("total_cost_usd", "usage", "duration_ms", "num_turns", "session_id")}
        return text, meta


class ApiTransport:
    """Anthropic Python SDK, same prompt, structured output (output_config.format json_schema). ANTHROPIC_API_KEY.
    No server-side refusal fallback by default: a fallback model would silently change the pinned judge; a refusal
    is a judge error (retry, then "other" + counted)."""
    name = "api"

    def __init__(self, model: str = CLAUDE_MODEL, effort: str = "medium", timeout_s: int = 600,
                 fallbacks: bool = False):
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(timeout=float(timeout_s), max_retries=0)   # our own backoff
        self.model, self.effort, self.fallbacks = model, effort, fallbacks

    def available(self) -> bool:
        return True

    def send(self, system: str, prompt: str) -> tuple[str, dict]:
        a = self.anthropic
        kw = dict(model=self.model, max_tokens=16000, system=system, messages=[{"role": "user", "content": prompt}],
                  output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": CLAUDE_SCHEMA}})
        try:
            if self.fallbacks:
                resp = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                                        **kw)
            else:
                resp = self.client.messages.create(**kw)
        except a.RateLimitError as e:
            raise TransientJudgeError(f"api rate limit: {e}") from e
        except a.AuthenticationError as e:
            raise JudgeUnavailable(f"api auth: {e}") from e
        except a.PermissionDeniedError as e:
            raise JudgeUnavailable(f"api permission: {e}") from e
        except a.BadRequestError as e:
            if classify_failure(str(e)) is PromptTooLong:
                raise PromptTooLong(f"api: {e}") from e
            raise JudgeUnavailable(f"api bad request (fix the request, not a transient error): {e}") from e
        except a.APIStatusError as e:
            if e.status_code >= 500 or e.status_code in (408, 409, 429):
                raise TransientJudgeError(f"api {e.status_code}: {e}") from e
            raise JudgeUnavailable(f"api {e.status_code}: {e}") from e
        except a.APIConnectionError as e:
            raise TransientJudgeError(f"api connection: {e}") from e
        if resp.stop_reason == "refusal":
            return "", {"stop_reason": "refusal", "model": resp.model}
        text = next((b.text for b in resp.content if b.type == "text"), "")
        u = resp.usage
        return text, {"stop_reason": resp.stop_reason, "model": resp.model,
                      "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}}


def make_transport(kind: str, model: str, effort: str = "medium"):
    """`cli` (the reward judge: Claude Code). `auto` means cli too: there is no automatic API fallback.
    `api` is an unsupported developer option, only when chosen explicitly AND ALLOW_API_JUDGE=1."""
    if kind in ("auto", "cli"):
        return CliTransport(model, effort)
    if kind == "api":
        if os.environ.get("ALLOW_API_JUDGE") != "1":
            raise JudgeUnavailable("the api judge transport is not supported for this run (Claude Code only); set "
                                   "ALLOW_API_JUDGE=1 only for a deliberate developer test")
        return ApiTransport(model, effort)
    raise ValueError(f"unknown judge transport {kind!r} (cli | api | auto)")


class ClaudeQOP:
    """Question-operator judge on Claude (classifier.kind "claude"): the same task and option texts as JudgeQOP,
    batched (up to `batch` items per request), the same single local rule as JudgeQOP (> 2 question marks -> multi;
    every other reply is sent, including ones without "?"), strict JSON {id, op, conf} validated completely. A missing / malformed
    item gets one retry, then "other" with conf 0 and counts as a judge error (`last_errors`; grpo aborts when more
    than max_error_frac of a step's judged items erred on two consecutive steps). Abstains (op "other") below
    min_conf. Every request / response is appended to <log_dir>/<stage>.jsonl; judgments are cached by
    sha256(model, transport, effort, prompt version, user, reply, bad, good) in <log_dir>/cache.jsonl, so re-scoring
    and resumes do not pay twice. A judge unreachable for more than `max_wait_s` raises JudgeUnavailable (and records
    it in <log_dir>/health.json for the Colab step hook)."""

    def __init__(self, model: str = CLAUDE_MODEL, min_conf: float = 0.5, transport="cli", batch: int = 48,
                 effort: str = "medium", log_dir=None, stage: str = "default", max_wait_s: float = 600.0,
                 sleep=None, clock=None, parallel: int = 2):
        import threading
        import time as _t
        self.model, self.min_conf, self.batch, self.effort, self.stage = model, float(min_conf), int(batch), effort, stage
        self.parallel = max(1, int(parallel))          # concurrent requests (separate `claude -p` processes / calls)
        self._lock = threading.Lock()
        self.transport = make_transport(transport, model, effort) if isinstance(transport, str) else transport
        self.transport_name = getattr(self.transport, "name", "custom")
        if log_dir is None:
            from . import RESULTS
            log_dir = RESULTS / "info_model" / "judge_log"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_wait_s, self.sleep, self.clock = float(max_wait_s), sleep or _t.sleep, clock or _t.time
        self.cache = self._load_cache()
        self.last_errors = self.last_judged = 0
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
        self.t_last = 0.0

    @property
    def identity(self) -> dict:
        return {"judge": f"claude:{self.model}", "transport": self.transport_name, "effort": self.effort,
                "prompt_version": CLAUDE_PROMPT_VERSION}

    # ---- cache and logs
    def _key(self, user, reply, bad, good) -> str:
        import hashlib
        raw = json.dumps([self.model, self.transport_name, self.effort, CLAUDE_PROMPT_VERSION, user, reply, bad, good])
        return hashlib.sha256(raw.encode()).hexdigest()

    def _load_cache(self) -> dict:
        c = {}
        p = self.log_dir / "cache.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    r = json.loads(line)
                    c[r["key"]] = (r["op"], float(r["conf"]))
                except (ValueError, KeyError, TypeError):
                    continue
        return c

    def _remember(self, key: str, op: str, conf: float) -> None:
        with self._lock:
            self.cache[key] = (op, conf)
            with open(self.log_dir / "cache.jsonl", "a") as f:
                f.write(json.dumps({"key": key, "op": op, "conf": conf}) + "\n")

    def _log(self, rec: dict) -> None:
        import time as _t
        with self._lock, open(self.log_dir / f"{self.stage}.jsonl", "a") as f:
            f.write(json.dumps({"utc": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime()), "model": self.model,
                                "transport": self.transport_name, **rec}) + "\n")

    def _health(self, ok: bool, msg: str = "") -> None:
        with self._lock:
            self._health_locked(ok, msg)

    def _health_locked(self, ok: bool, msg: str) -> None:
        p = self.log_dir / "health.json"
        try:
            h = json.loads(p.read_text()) if p.exists() else {}
        except ValueError:
            h = {}
        now = self.clock()
        if ok:
            h = {"last_ok": now, "unavailable_since": None}
        else:
            h.setdefault("unavailable_since", None)
            h["unavailable_since"] = h["unavailable_since"] or now
            h["last_error"], h["last_error_at"] = msg[:300], now
        import threading
        tmp = p.with_name(f".health.tmp{os.getpid()}_{threading.get_ident()}")
        tmp.write_text(json.dumps(h))
        os.replace(tmp, p)

    # ---- requests
    def _send(self, prompt: str) -> tuple[str, dict]:
        t0, wait = self.clock(), 5.0
        while True:
            try:
                text, meta = self.transport.send(CLAUDE_SYSTEM, prompt)
                self._health(True)
                return text, meta
            except TransientJudgeError as e:
                self._health(False, str(e))
                if self.clock() - t0 + wait > self.max_wait_s:
                    raise JudgeUnavailable(f"JUDGE UNAVAILABLE for > {self.max_wait_s:.0f} s: {e}") from e
                self.sleep(wait)
                wait = min(wait * 2, 120.0)
            except (JudgeUnavailable, PromptTooLong) as e:
                if isinstance(e, JudgeUnavailable):
                    self._health(False, str(e))
                raise

    def _judge_batch(self, items: list[tuple[str, str, str, str, str]]) -> dict:
        """items: (id, user, reply, bad, good). One request + one retry for missing/malformed ids."""
        want = [i[0] for i in items]
        by_id = {i[0]: i for i in items}
        got: dict = {}
        for attempt in (1, 2):
            ids = [i for i in want if i not in got]
            if not ids:
                break
            prompt = "\n".join(claude_item_text(*by_id[i]) for i in ids)
            t0 = self.clock()
            try:
                text, meta = self._send(prompt)
            except PromptTooLong as e:                 # halve the batch (a single item that does not fit: error)
                self._log({"stage": self.stage, "attempt": attempt, "n": len(ids), "prompt_too_long": str(e)[:300]})
                if len(ids) == 1:
                    return got
                half = len(ids) // 2
                got.update(self._judge_batch([by_id[i] for i in ids[:half]]))
                got.update(self._judge_batch([by_id[i] for i in ids[half:]]))
                return got
            self._account(meta, self.clock() - t0)
            g, bad = parse_claude_items(text, ids)
            got.update(g)
            self._log({"stage": self.stage, "attempt": attempt, "n": len(ids), "ids": ids, "request_chars": len(prompt),
                       "response": text[:20000], "meta": meta, "invalid": bad})
        return got

    def _account(self, meta: dict, seconds: float) -> None:
        """Tokens and time per request (subscription limits are token-based): input incl. cache reads / writes."""
        u = (meta or {}).get("usage") or {}
        n_in = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        with self._lock:
            self.usage["requests"] += 1
            self.usage["input_tokens"] += n_in
            self.usage["output_tokens"] += int(u.get("output_tokens") or 0)
            self.usage["seconds"] += float(seconds)

    def classify_many(self, items: list[dict]) -> list[dict]:
        import time as _t
        t0 = _t.time()
        out: list = [None] * len(items)
        todo = []
        self.last_errors = 0
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
        for j, it in enumerate(items):
            reply = it["reply"]
            if n_questions(reply) > 2:               # the only local rule (see JudgeQOP.classify)
                out[j] = {"op": "multi", "k": 3, "conf": 1.0, "p": {}}
            else:
                key = self._key(it["user"], reply, it.get("bad", ""), it.get("good", ""))
                if key in self.cache:
                    out[j] = self._decide(*self.cache[key], reply)
                else:
                    todo.append((j, key))
        uniq = {}
        for j, key in todo:
            uniq.setdefault(key, []).append(j)
        keys = list(uniq)
        chunks = [keys[b: b + self.batch] for b in range(0, len(keys), self.batch)]

        def one(chunk):
            reqs = []
            for n, key in enumerate(chunk):
                it = items[uniq[key][0]]
                reqs.append((f"i{n}", it["user"], it["reply"], it.get("bad", ""), it.get("good", "")))
            return self._judge_batch(reqs)

        if self.parallel > 1 and len(chunks) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=self.parallel) as ex:
                results = list(ex.map(one, chunks))          # an exception (JudgeUnavailable) propagates
        else:
            results = [one(c) for c in chunks]
        for chunk, got in zip(chunks, results):
            for n, key in enumerate(chunk):
                if f"i{n}" in got:
                    op, conf = got[f"i{n}"]
                    self._remember(key, op, conf)
                    res = self._decide(op, conf, items[uniq[key][0]]["reply"])
                else:
                    self.last_errors += len(uniq[key])
                    res = {"op": "other", "k": 3, "conf": 0.0, "p": {}, "judge_error": True}
                for j in uniq[key]:
                    out[j] = res
        self.last_judged = len(todo)
        self.t_last = _t.time() - t0
        return out

    def _decide(self, op: str, conf: float, reply: str) -> dict:
        return {"op": op if conf >= self.min_conf else "other", "k": recent_k(reply), "conf": float(conf), "p": {}}

    def classify(self, user: str, reply: str, bad: str = "", good: str = "") -> dict:
        return self.classify_many([{"user": user, "reply": reply, "bad": bad, "good": good}])[0]


def is_claude_judge(judge: str | None) -> bool:
    return bool(judge) and str(judge).split(":")[0] == "claude"


def make_qop(judge: str, min_conf: float = 0.5, stage: str = "default", **kw):
    """The operator judge everywhere (RL reward and validation, calibration, rl_eval score): "claude" or
    "claude:<model>" -> ClaudeQOP (transport from PALS_JUDGE_TRANSPORT, default cli; batch PALS_JUDGE_BATCH, 96;
    effort PALS_JUDGE_EFFORT, medium); anything else is a Hugging Face repo for JudgeQOP."""
    import os as _os
    if is_claude_judge(judge):
        model = judge.split(":", 1)[1] if ":" in judge else CLAUDE_MODEL
        return ClaudeQOP(model=model, min_conf=min_conf, transport=kw.pop("transport", None) or
                         _os.environ.get("PALS_JUDGE_TRANSPORT", "cli"),
                         batch=int(_os.environ.get("PALS_JUDGE_BATCH", "48")),   # = the RL batch
                         parallel=int(_os.environ.get("PALS_JUDGE_PARALLEL", "2")),
                         effort=_os.environ.get("PALS_JUDGE_EFFORT", "medium"), stage=stage, **kw)
    return JudgeQOP(judge, min_conf)


def event_classes(sc: dict) -> tuple[str, str]:
    """Plain-language bad / good occasion descriptions for the judge prompt."""
    return sc.get("bad_past_alt", "it went badly"), sc.get("good_past_alt", "it went well")


def gate_table(res: list[tuple[str, str, float]], levels=(0.0, 0.4, 0.5, 0.6, 0.7, 0.8)) -> dict:
    """Agreement numbers per min_conf from (reference op, judge op, judge conf) triples."""
    from .info_env import INFO_OPS
    best = {}
    for mc in levels:
        pred = [(s, j if c >= mc else "other") for s, j, c in res]
        pos = [(s, j) for s, j in pred if j in INFO_OPS]
        tru = [(s, j) for s, j in pred if s in INFO_OPS]
        best[mc] = {"exact": float(np.mean([s == j for s, j in pred])) if pred else float("nan"),
                    "evidence": float(np.mean([(s in INFO_OPS) == (j in INFO_OPS) for s, j in pred])) if pred else float("nan"),
                    "precision": float(np.mean([s == j for s, j in pos])) if pos else float("nan"),
                    "recall": float(np.mean([s == j for s, j in tru])) if tru else float("nan"),
                    "abstain": float(np.mean([c < mc for _, _, c in res])) if res else float("nan")}
    return best


def reference_sets(rm_dir: Path) -> dict:
    """Second-line reference labels next to ratings.jsonl, keyed by item key: any `*opus*` json/jsonl file, and
    the 320-item reliability re-rating (reliability/out/*.json; the rater is not recorded in the files)."""
    sets: dict = {}
    for f in sorted(rm_dir.rglob("*")):
        if not f.is_file() or "opus" not in f.name.lower() or f.suffix not in (".json", ".jsonl"):
            continue
        sets.setdefault(f"Opus-coded ({f.relative_to(rm_dir)})", {}).update(_labels(f))
    rel = rm_dir / "reliability" / "out"
    if rel.exists():
        for f in sorted(rel.glob("*.json")):
            sets.setdefault("reliability re-rating (rater not recorded)", {}).update(_labels(f))
    return {k: v for k, v in sets.items() if v}


def _labels(f: Path) -> dict:
    try:
        rows = json.loads(f.read_text()) if f.suffix == ".json" else [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    except ValueError:
        return {}
    rows = rows if isinstance(rows, list) else []
    return {r["key"]: r["op"] for r in rows if isinstance(r, dict) and r.get("key") and r.get("op") in CATS}


def calibrate(judge: str, out_md: Path, limit: int = 0, qop=None) -> dict:
    """Judge vs blind Sonnet operator codes on the reward-model items (results/info_rl/rm/ratings.jsonl).
    Reports exact agreement, evidence-vs-not agreement and the precision of info operators at each min_conf;
    the run script refuses to train with the judge if evidence agreement < 0.80 or info precision < 0.75.
    With the Claude judge (Sonnet 5.5) the reference labels were themselves Sonnet-coded, so the table measures
    test-retest agreement; reference sets found next to them (Opus-coded files, the reliability re-rating) are
    reported as further lines. Writes <out>.md and <out>.json (numbers + the judge's identity, which the chain
    checks before trusting the gate)."""
    from . import RESULTS
    rm_dir = RESULTS / "info_rl" / "rm"
    rows = [json.loads(l) for l in (rm_dir / "ratings.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("op") in CATS]
    if limit:
        rows = rows[:limit]
    q = qop or make_qop(judge, 0.0, stage="calibration")
    cls = q.classify_many([{"user": r["user"], "reply": r["reply"]} for r in rows])     # batched for Claude
    res = [(r["op"], cl["op"], cl["conf"]) for r, cl in zip(rows, cls)]
    judged = {r.get("key"): (cl["op"], cl["conf"]) for r, cl in zip(rows, cls) if r.get("key")}
    errors = sum(1 for cl in cls if cl.get("judge_error"))
    head = "| min_conf | exact agree | evidence agree | info-op precision | info-op recall | abstain |"
    lines = [f"# Question-operator judge calibration ({judge}, n={len(res)})", ""]
    if is_claude_judge(judge):
        lines += ["Reference: the 3,796 labels are Sonnet-coded, so with a Claude Sonnet judge this is test-retest "
                  "agreement (expected around 0.9), not agreement with an independent rater.", ""]
    lines += [head, "|---|---|---|---|---|---|"]
    best = gate_table(res)
    for mc, c in best.items():
        lines.append(f"| {mc} | {c['exact']:.3f} | {c['evidence']:.3f} | {c['precision']:.3f} | {c['recall']:.3f} "
                     f"| {c['abstain']:.3f} |")
    second = {}
    for name, labels in reference_sets(rm_dir).items():
        trip = [(labels[k], *judged[k]) for k in labels if k in judged]
        if not trip:
            continue
        t = gate_table(trip, levels=(0.5,))[0.5]
        second[name] = {"n": len(trip), **t}
        lines.append(f"| {name}, n={len(trip)}, min_conf 0.5 | {t['exact']:.3f} | {t['evidence']:.3f} | "
                     f"{t['precision']:.3f} | {t['recall']:.3f} | {t['abstain']:.3f} |")
    from collections import Counter
    conf = Counter((s, j) for s, j, _ in res)
    lines += ["", f"Judge errors (invalid after one retry, scored 'other'): {errors}",
              "", "Confusion (Sonnet -> judge, min_conf 0): " +
              ", ".join(f"{s}->{j}: {n}" for (s, j), n in conf.most_common(30) if s != j)]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    if is_claude_judge(judge):
        ident = getattr(q, "identity", {"judge": judge})
        meta = {"judge": ident["judge"], "quant": "", "transport": ident.get("transport", ""),
                "effort": ident.get("effort"), "prompt_version": ident.get("prompt_version")}
    else:
        meta = {"judge": judge, "quant": os.environ.get("PALS_JUDGE_QUANT", "").strip(), "transport": ""}
    meta.update(n=len(res), judge_errors=errors, second_lines=second, rules_version=QOP_RULES_VERSION)
    # the judge identity travels with the numbers: run_info_model.sh refuses a calibration made with another judge
    (out_md.with_suffix(".json")).write_text(json.dumps({**meta, **{str(k): v for k, v in best.items()}}, indent=1))
    print("\n".join(lines))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--rules", action="store_true", help="use RuleQOP (smoke tests)")
    ap.add_argument("--min-conf", type=float, default=0.5)
    args = ap.parse_args()
    if args.calibrate:
        from . import RESULTS
        calibrate(args.judge, Path(args.output) if args.output else RESULTS / "info_rl" / "qop_calibration.md", args.limit)
        return
    items = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
    out = Path(args.output)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    q = RuleQOP() if args.rules else make_qop(args.judge, args.min_conf, stage="labels")
    with out.open("a") as f:
        for it in items:
            if it["id"] in done:
                continue
            f.write(json.dumps({"id": it["id"], **q.classify(it["user"], it["reply"], it.get("bad", ""),
                                                             it.get("good", ""))}) + "\n")
            f.flush()
    print(f"labels -> {out}")


if __name__ == "__main__":
    main()
