"""Cost workloads and quality tasks, run through a node.

Cost workloads (exact-length generations, ignore_eos):
  decode      short chat prompt, 256 tokens generated
  ctx1k       ~1,000-token prompt, 128 generated (decode at depth)
  ctx4k       ~4,000-token prompt, 128 generated
  prefill4k   ~4,000-token prompt, 1 generated

Quality tasks (greedy, thinking disabled where the template allows it):
  gsm8k       grade-school maths, numeric answer           (openai/gsm8k test)
  arc         ARC-Challenge multiple choice, one label     (allenai/ai2_arc test)
  json        extract five fields from a sentence as JSON  (synthetic, seeded)
  tool        pick one of five tools and fill its args     (synthetic, seeded)

Calls run in blocks inside node episodes, so energy comes from one counter
window per block and short calls are not lost in the counter's resolution.
Each block's dynamic energy is split over its calls; idle power is charged for
the calls' own wall time only.
"""
from __future__ import annotations

import json, random, re, time, unicodedata, uuid
from pathlib import Path
from typing import Callable, Optional

import httpx

from slmbench import practical, vqa

ROOT = Path(__file__).resolve().parents[1]
FILLER_PATH = ROOT / "campaign" / "filler.txt"
TEMPLATE_KWARGS = {"enable_thinking": False, "reasoning_effort": "low"}


# --------------------------------------------------------------------------- node client

class Node:
    def __init__(self, url: str, reconnect: Optional[Callable[[], None]] = None, timeout: float = 1800.0):
        self.url, self.reconnect = url.rstrip("/"), reconnect
        self.c = httpx.Client(timeout=timeout)

    def _req(self, method, path, **kw):
        for attempt in range(8):
            try:
                return self.c.request(method, self.url + path, **kw)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError) as e:
                if attempt == 7:
                    raise
                if self.reconnect:
                    try:
                        self.reconnect()
                    except Exception:
                        pass
                time.sleep(min(60, 5 * (attempt + 1)))

    def post(self, path, js):
        r = self._req("POST", path, json=js)
        if r.status_code >= 400:
            raise RuntimeError(f"{path} -> {r.status_code}: {r.text[:400]}")
        return r.json()

    def get(self, path):
        r = self._req("GET", path)
        r.raise_for_status()
        return r.json()

    def template(self, messages, kwargs=None):
        return self.post("/template", {"messages": messages, "chat_template_kwargs": kwargs or TEMPLATE_KWARGS})["prompt"]

    def gen(self, prompt, max_tokens, ignore_eos=False, episode=None, gap=0.05, media=None):
        """media: base64 images for the prompt's media markers (a vision model's /template output)."""
        if gap:
            time.sleep(gap)
        return self.post("/generate", {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "seed": 1,
                                       "ignore_eos": ignore_eos, "episode": episode, "agent": "bench", "role": "bench",
                                       **({"multimodal_data": media} if media else {})})

    def chat(self, messages, max_tokens, kwargs=None, tools=None, budget=None, episode=None, gap=0.05, verbose=False):
        """The node's /chat (llama-server's chat endpoint) with the decoding settings of gen(): greedy, seed 1, no
        prompt cache, one log-probability per token. tools: OpenAI-format functions, rendered by the model's own
        template. budget: reasoning tokens after which the server closes the reasoning; None sends no budget."""
        if gap:
            time.sleep(gap)
        return self.post("/chat", {"messages": messages, "chat_template_kwargs": kwargs or TEMPLATE_KWARGS, "max_tokens": max_tokens,
                                   "temperature": 0.0, "seed": 1, "episode": episode, "agent": "bench", "role": "bench",
                                   **({"tools": tools} if tools else {}),
                                   **({"reasoning_budget_tokens": budget} if budget is not None else {}),
                                   **({"verbose": True} if verbose else {})})

    def block(self, jobs, call=None):
        """jobs: list of (prompt, max_tokens, ignore_eos[, media]). One node episode around all of them.
        call(job, episode): another way to run one job inside the episode (the chat path)."""
        ep = f"bench-{uuid.uuid4().hex[:12]}"
        time.sleep(0.3)  # counter rule: >=250 ms between windows
        self.post("/episode/start", {"episode": ep})
        recs = [call(j, ep) if call else self.gen(j[0], j[1], j[2], episode=ep, media=j[3] if len(j) > 3 else None) for j in jobs]
        et = self.post("/episode/end", {"episode": ep})["telemetry"]
        busy = [r["timing"]["wall_s"] for r in recs]
        for r, b in zip(recs, busy):
            share = et["energy_dynamic_j"] / len(recs)
            r["_e_dyn"] = share
            r["_e"] = share + et["idle_w"] * b
        return recs, et


# --------------------------------------------------------------------------- cost workloads

def _filler() -> str:
    return FILLER_PATH.read_text()


def sized_prompt(node: Node, target_tokens: int, n_ctx: int, gen_tokens: int, kwargs=None):
    """Chat prompt whose tokenised length is close to target_tokens (and fits n_ctx)."""
    target = min(target_tokens, n_ctx - gen_tokens - 96)
    text = _filler()
    # a context-capped model cannot take the ~4 chars/token first guess, so measure a half-size body and scale up
    chars = max(200, target * (4 if target == target_tokens else 2))
    full = text * (1 + 2 * chars // len(text))
    body = full[:chars]
    mk = lambda b: node.template([{"role": "user", "content": "Summarise the following document in one sentence.\n\n" + b}], kwargs)
    p = mk(body)
    n = node.gen(p, 1, True)["prompt_tokens"]
    src = full if target < target_tokens else body  # uncapped: only ever shortened, as in the first runs
    body = src[: max(100, int(len(body) * target / max(n, 1)))] if n != target else body
    p = mk(body)
    return p


WORKLOADS = [  # name, prompt tokens (None = short chat), generated tokens
    ("decode", None, 256),
    ("ctx1k", 1000, 128),
    ("ctx4k", 4000, 128),
    ("prefill4k", 4000, 1),
]
DECODE_MSG = "Write a detailed explanation of how a bicycle works, covering the frame, wheels, gears and brakes."


def run_cost(node: Node, n_ctx: int, warmup=1, blocks=2, per_block=3, kwargs=None, log=print):
    rows = []
    for name, ptoks, gtoks in WORKLOADS:
        p = node.template([{"role": "user", "content": DECODE_MSG}], kwargs) if ptoks is None else sized_prompt(node, ptoks, n_ctx, gtoks, kwargs)
        for _ in range(warmup):
            node.gen(p, gtoks, True)
        recs, eps = [], []
        for _ in range(blocks):
            rr, et = node.block([(p, gtoks, True)] * per_block)
            recs += rr
            eps.append(et)
        rows.append(_cost_row(name, recs, eps))
        r = rows[-1]
        log(f"    {name:9s} p={r['prompt_tokens']:5.0f} g={r['gen_tokens']:4.0f} ttft={r['ttft_s']:.3f}s "
            f"pf={r['prefill_tok_s']:.0f}t/s dec={r['decode_tok_s']:.1f}t/s E={r['energy_j']:.2f}J "
            f"(dyn {r['energy_dynamic_j']:.2f}, spread {r['energy_spread_j']:.2f}) {r['avg_w']:.1f}W")
    return rows


def _med(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def _cost_row(name, recs, eps):
    per_block_e = []
    k = len(recs) // len(eps)
    for i in range(len(eps)):
        per_block_e.append(sum(r["_e"] for r in recs[i * k:(i + 1) * k]) / k)
    t = [r["telemetry"] for r in recs]
    tm = [r["timing"] for r in recs]
    return {
        "workload": name, "n": len(recs),
        "prompt_tokens": _med([r["prompt_tokens"] for r in recs]), "gen_tokens": _med([r["gen_tokens"] for r in recs]),
        "wall_s": _med([x["wall_s"] for x in tm]), "ttft_s": _med([x["ttft_s"] for x in tm]),
        "prefill_tok_s": _med([x["prefill_tok_s"] for x in tm]) or 0, "decode_tok_s": _med([x["decode_tok_s"] for x in tm]) or 0,
        "energy_j": _med([r["_e"] for r in recs]), "energy_dynamic_j": _med([r["_e_dyn"] for r in recs]),
        "energy_spread_j": max(per_block_e) - min(per_block_e),
        "energy_resolution_j": _med([e["energy_resolution_j"] / k for e in eps]),
        "avg_w": _med([e["avg_w"] for e in eps]), "peak_w": max(e["peak_w"] for e in eps),
        "idle_w": eps[-1]["idle_w"], "energy_source": eps[-1]["energy_source"],
        "temp_end_c": eps[-1].get("temp_end_c"), "clock_mhz_avg": _med([e.get("clock_mhz_avg") for e in eps]),
        "throttled": any(e.get("throttled") for e in eps),
        "rss_mb_peak": max(x.get("rss_mb_peak") or 0 for x in t),
    }


# --------------------------------------------------------------------------- answer handling

def visible(text: str) -> str:
    """Strip reasoning: <think> blocks, gpt-oss harmony analysis channel."""
    t = text
    if "<|channel|>final<|message|>" in t:
        t = t.split("<|channel|>final<|message|>")[-1]
    elif "<|channel|>analysis" in t or t.startswith("analysis"):
        return ""  # never reached the final channel
    if "</think>" in t:
        t = t.split("</think>")[-1]
    elif "<think>" in t:
        return ""  # truncated inside thinking
    for tag in ("<|return|>", "<|end|>", "<|im_end|>", "<end_of_turn>", "<|eot_id|>"):
        t = t.replace(tag, "")
    return t.strip()


def _num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def score_gsm8k(text, gold):
    t = visible(text)
    m = re.findall(r"answer\s*(?:is)?\s*[:=]?\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", t, re.I)
    cand = m[-1] if m else (re.findall(r"-?[\d,]*\.?\d+", t) or [None])[-1]
    v = _num(cand) if cand else None
    return v is not None and abs(v - gold) < 1e-6, cand


def score_arc(text, gold, labels):
    t = visible(text)
    lab = "|".join(re.escape(l) for l in labels)
    m = (re.search(rf"answer\s*(?:is)?\s*[:\-]?\s*\(?\**({lab})\b", t, re.I)
         or re.search(rf"^\W*\(?({lab})\b(?!\s+[a-z])", t)
         or re.search(rf"\*\*\(?({lab})\)?[\.\):]?\*\*", t)
         or re.search(rf"\(({lab})\)", t)
         or re.search(rf"\b({lab})[\.\):](?:\s|$)", t))
    got = m.group(1) if m else None
    return got == gold, got


def _json_obj(text):
    t = visible(text)
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    i = t.find("{")
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(t)):
        depth += {"{": 1, "}": -1}.get(t[j], 0)
        if depth == 0:
            try:
                return json.loads(t[i:j + 1])
            except Exception:
                return None
    return None


def _norm(v):
    if isinstance(v, str):
        v = "".join(c for c in unicodedata.normalize("NFKD", v) if not unicodedata.combining(c))
        s = re.sub(r"[^\w\s\-]", "", v.lower()).strip()
        return re.sub(r"\s+", " ", s)
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def score_fields(text, gold: dict):
    o = _json_obj(text)
    if not isinstance(o, dict):
        return False, 0.0, None
    hits = 0
    for k, v in gold.items():
        g = o.get(k)
        if isinstance(v, (int, float)) and isinstance(g, str):
            g = _num(g)
        hits += _norm(g) == _norm(v)
    return hits == len(gold), hits / len(gold), o


def score_tool(text, gold):
    o = _json_obj(text)
    if not isinstance(o, dict):
        return False, None
    if o.get("tool") != gold["tool"]:
        return False, o
    args = o.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return False, o
    if not isinstance(args, dict):
        return False, o
    ok = all(_norm(args.get(k) if not (isinstance(v, (int, float)) and isinstance(args.get(k), str)) else _num(args.get(k))) == _norm(v)
             for k, v in gold["arguments"].items())
    return ok, o


# --------------------------------------------------------------------------- task items

def items_gsm8k(n):
    import pandas as pd
    df = pd.read_parquet(ROOT / "data/evals/gsm8k/main/test-00000-of-00001.parquet")
    idx = list(range(len(df)))
    random.Random(0).shuffle(idx)
    out = []
    for i in idx[:n]:
        q, a = df.iloc[i]["question"], df.iloc[i]["answer"]
        gold = float(a.split("####")[-1].strip().replace(",", ""))
        out.append({"id": f"gsm8k-{i}", "task": "gsm8k", "gold": gold, "max_tokens": 640, "messages": [{"role": "user", "content":
                    "Solve this maths problem. Reason briefly step by step, then write the final answer on its own line as 'Answer: <number>'.\n\n" + q}]})
    return out


def items_arc(n):
    import pandas as pd
    df = pd.read_parquet(ROOT / "data/evals/ai2_arc/ARC-Challenge/test-00000-of-00001.parquet")
    idx = list(range(len(df)))
    random.Random(0).shuffle(idx)
    out = []
    for i in idx[:n]:
        r = df.iloc[i]
        labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
        opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        out.append({"id": f"arc-{r['id']}", "task": "arc", "gold": r["answerKey"], "labels": labels, "max_tokens": 64, "messages": [{"role": "user", "content":
                    f"{r['question']}\n\n{opts}\n\nReply with the label of the correct choice only."}]})
    return out


_FIRST = ["Maria", "Jonas", "Aiko", "Kwame", "Priya", "Lucas", "Ingrid", "Omar", "Sofia", "Tomasz", "Mei", "Diego", "Fatima", "Erik", "Amara", "Hugo"]
_LAST = ["Lopez", "Becker", "Tanaka", "Mensah", "Sharma", "Silva", "Nilsen", "Haddad", "Rossi", "Nowak", "Chen", "Ortega", "Khan", "Lund", "Okafor", "Martin"]
_CITY = ["Madrid", "Lyon", "Osaka", "Accra", "Pune", "Porto", "Bergen", "Beirut", "Turin", "Krakow", "Chengdu", "Seville", "Lahore", "Uppsala", "Lagos", "Nantes", "Dublin", "Leipzig", "Quito", "Perth"]
_JOB = ["nurse", "carpenter", "data analyst", "teacher", "chef", "pilot", "architect", "pharmacist", "electrician", "journalist", "baker", "translator"]
_JSON_T = [
    "{n}, {a}, moved from {f} to {t} last spring to work as a {j}.",
    "After years in {f}, the {a}-year-old {j} {n} relocated to {t}.",
    "{n} ({a}) left {f} for a {j} position in {t}.",
    "Born and raised in {f}, {n} now lives in {t}, where the {a}-year-old works as a {j}.",
    "Our new {j}, {n}, is {a} and has just arrived in {t} from {f}.",
]


def items_json(n):
    rng = random.Random(1)
    out = []
    for i in range(n):
        name = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
        f, t = rng.sample(_CITY, 2)
        a, j = rng.randint(19, 67), rng.choice(_JOB)
        txt = rng.choice(_JSON_T).format(n=name, a=a, f=f, t=t, j=j)
        gold = {"name": name, "age": a, "from_city": f, "to_city": t, "job": j}
        out.append({"id": f"json-{i}", "task": "json", "gold": gold, "max_tokens": 96, "messages": [{"role": "user", "content":
                    "Extract these fields from the text and reply with one JSON object only: name (string), age (integer), "
                    "from_city (string), to_city (string), job (string).\n\nText: " + txt}]})
    return out


TOOLS = [
    {"name": "get_weather", "description": "Current weather for a city.", "parameters": {"city": "string", "unit": "celsius or fahrenheit"}},
    {"name": "set_timer", "description": "Start a countdown timer.", "parameters": {"minutes": "integer", "label": "string"}},
    {"name": "send_message", "description": "Send a text message to a contact.", "parameters": {"recipient": "string", "text": "string"}},
    {"name": "convert_currency", "description": "Convert an amount between currencies.", "parameters": {"amount": "number", "from_currency": "ISO 4217 code", "to_currency": "ISO 4217 code"}},
    {"name": "search_flights", "description": "Find flights on a date.", "parameters": {"origin": "city", "destination": "city", "date": "YYYY-MM-DD"}},
]
_CUR = [("euros", "EUR"), ("US dollars", "USD"), ("yen", "JPY"), ("British pounds", "GBP"), ("Swiss francs", "CHF"), ("Indian rupees", "INR"), ("Canadian dollars", "CAD"), ("Australian dollars", "AUD")]
_WORDS = ["pasta", "laundry", "tea", "workout", "meeting", "bread", "nap", "call"]
_MSGS = ["running late, start without me", "the package arrived", "dinner is at eight", "call me when you land", "meeting moved to Friday", "happy birthday"]


def items_tool(n):
    rng = random.Random(2)
    out = []
    spec = json.dumps(TOOLS)
    for i in range(n):
        k = i % 5
        if k == 0:
            c, u = rng.choice(_CITY), rng.choice(["celsius", "fahrenheit"])
            q = rng.choice([f"What's the weather like in {c}? Give it in {u}.", f"Check the current weather in {c}, in {u} please."])
            gold = {"tool": "get_weather", "arguments": {"city": c, "unit": u}}
        elif k == 1:
            m, w = rng.choice([3, 5, 10, 12, 15, 20, 25, 40, 45, 90]), rng.choice(_WORDS)
            q = rng.choice([f"Set a {m} minute timer called {w}.", f"Start a timer for {m} minutes and label it {w}."])
            gold = {"tool": "set_timer", "arguments": {"minutes": m, "label": w}}
        elif k == 2:
            r, t = rng.choice(_FIRST), rng.choice(_MSGS)
            q = rng.choice([f"Text {r}: {t}", f"Send {r} a message saying \"{t}\"."])
            gold = {"tool": "send_message", "arguments": {"recipient": r, "text": t}}
        elif k == 3:
            a = rng.choice([20, 75, 120, 250, 999, 1500, 40.5])
            (fn, fc), (tn, tc) = rng.sample(_CUR, 2)
            q = rng.choice([f"How much is {a} {fn} in {tn}?", f"Convert {a} {fn} to {tn}."])
            gold = {"tool": "convert_currency", "arguments": {"amount": a, "from_currency": fc, "to_currency": tc}}
        else:
            o, d = rng.sample(_CITY, 2)
            day = f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            q = rng.choice([f"Find flights from {o} to {d} on {day}.", f"Are there flights {o} to {d} on {day}?"])
            gold = {"tool": "search_flights", "arguments": {"origin": o, "destination": d, "date": day}}
        out.append({"id": f"tool-{i}", "task": "tool", "gold": gold, "max_tokens": 96, "messages": [{"role": "user", "content":
                    f"You can call one of these tools:\n{spec}\n\nReply with one JSON object only, of the form "
                    "{\"tool\": <name>, \"arguments\": {...}}, that answers the request.\n\nRequest: " + q}]})
    return out


TASKS = {"gsm8k": items_gsm8k, "arc": items_arc, "json": items_json, "tool": items_tool}  # the four short text tasks
ALL_TASKS = {**TASKS, **vqa.TASKS, **practical.TASKS}  # the runner's lookup, vision and practical tasks included


def score(item, text):
    try:
        return _score(item, text)
    except Exception as e:  # a malformed answer is wrong, never a crashed run
        return False, 0.0, f"score error: {type(e).__name__}"


def _score(item, text):
    if item["task"] in vqa.TASKS:
        return vqa.score(item, text)
    if item["task"] in practical.TASKS:
        return practical.score(item, text)
    if item["task"] == "gsm8k":
        ok, got = score_gsm8k(text, item["gold"])
        return ok, 1.0 if ok else 0.0, got
    if item["task"] == "arc":
        ok, got = score_arc(text, item["gold"], item["labels"])
        return ok, 1.0 if ok else 0.0, got
    if item["task"] == "json":
        ok, frac, got = score_fields(text, item["gold"])
        return ok, frac, got
    ok, got = score_tool(text, item["gold"])
    return ok, 1.0 if ok else 0.0, got


def run_task(node: Node, items, think_scale=1.0, block_size=10, kwargs=None, on_item=None, chat=None, blocks=None):
    """Run items in episode blocks. Returns (summary, per-item records).
    chat: None for the /generate path (the prompt rendered by /template, outside the episode). A dict
    {"think": bool, "budget": int or None} for the node's /chat path: the server renders the template, with the
    item's "tools" if it has them, and the stored text is practical.chat_text's record (answer, reasoning, tool
    calls and the raw reply). blocks: run only these block indices (the blocks stay those of the whole list)."""
    prompts = None if chat else [node.template(it["messages"], kwargs) for it in items]
    per = []
    degenerate = False
    for s in range(0, len(items), block_size):
        if degenerate:
            break
        if blocks is not None and s // block_size not in blocks:
            continue
        chunk = list(range(s, min(s + block_size, len(items))))
        if chat:
            recs, et = node.block([(items[i]["messages"], int(items[i]["max_tokens"] * think_scale), items[i].get("tools")) for i in chunk],
                                  call=lambda j, ep: node.chat(j[0], j[1], kwargs, tools=j[2], budget=chat.get("budget"), episode=ep))
            for r in recs:
                r["text"] = practical.chat_text(r, think=bool(chat.get("think")), budget=chat.get("budget"))
        else:
            recs, et = node.block([(prompts[i], int(items[i]["max_tokens"] * think_scale), False, items[i].get("media")) for i in chunk])
        for i, r in zip(chunk, recs):
            ok, frac, got = score(items[i], r["text"])
            row = {"id": items[i]["id"], "task": items[i]["task"], "correct": bool(ok), "partial": frac,
                   "got": got if isinstance(got, (str, int, float, type(None))) else json.dumps(got)[:300],
                   "prompt_tokens": r["prompt_tokens"], "gen_tokens": r["gen_tokens"], "stop": r["stop_reason"],
                   "wall_s": r["timing"]["wall_s"], "ttft_s": r["timing"]["ttft_s"], "decode_tok_s": r["timing"]["decode_tok_s"],
                   "energy_j": r["_e"], "energy_dynamic_j": r["_e_dyn"], "energy_pf_j": r["telemetry"]["energy_j"],
                   # practical answers are kept whole: IFEval, Spider and MBPP+ are rescored from them
                   "text": r["text"] if len(r["text"]) <= 2000 or items[i]["task"] in practical.TASKS
                   else r["text"][:800] + " [...] " + r["text"][-1200:]}
            row["max_tokens"] = int(items[i]["max_tokens"] * think_scale)
            row["block"] = s // block_size
            if chat:
                row.update(path="chat", finish=r.get("finish_reason"))
            per.append(row)
            if on_item:
                on_item(row)
        # a model that fills every budget with nothing usable: stop paying for it
        first = per[:len(chunk)] if s == 0 else []
        seen = practical._visible if chat else visible  # a chat record's final answer
        if first and all(r["gen_tokens"] >= r["max_tokens"] and not r["correct"] and not seen(r["text"]) for r in first):
            degenerate = True
    n = len(per)
    corr = sum(p["correct"] for p in per)
    e = sum(p["energy_j"] for p in per)
    summ = {"task": items[0]["task"], "n": n, "correct": corr, "accuracy": corr / n, "partial": sum(p["partial"] for p in per) / n,
            "truncated": sum(p["gen_tokens"] >= p["max_tokens"] for p in per), "gen_tokens": sum(p["gen_tokens"] or 0 for p in per),
            "prompt_tokens": sum(p["prompt_tokens"] or 0 for p in per), "wall_s": sum(p["wall_s"] for p in per),
            "energy_j": e, "energy_dynamic_j": sum(p["energy_dynamic_j"] for p in per),
            "j_per_item": e / n, "j_per_correct": e / corr if corr else None, "degenerate": degenerate}
    return summ, per
