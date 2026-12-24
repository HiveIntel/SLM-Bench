"""Practical text tasks: function calling, instruction following, grounded QA, receipts, SQL and code.

  bfcl         call functions from a list, or none     (BFCL v4, gorilla, Apache-2.0)        BFCL's AST checker
  ifeval       follow verifiable format instructions   (google/IFEval, Apache-2.0)           Google's instruction checkers
  hotpot       answer from passages, or abstain        (HotpotQA distractor dev, CC BY-SA)   EM / F1; abstention when the answer was removed
  ocr_receipt  five price fields from receipt text     (CORD v2 test, CC BY 4.0)             the VQA receipt scorer: fields, digits only
  spider       one SQLite query for a question         (Spider 1.0 dev, CC BY-SA)            execution: same rows as the gold query
  mbpp         a Python function that passes tests     (MBPP+, evalplus, Apache-2.0)         MBPP+ tests pass in a bubblewrap sandbox

These are a second suite, next to bench.TASKS (arc, json, tool, gsm8k): models.json entries with
study "practical" (ids "<text id>-prac") run them instead. Prompts are longer (BFCL, HotpotQA and Spider carry
0.3-2k tokens of functions, passages or schema), so they measure the prefill cost the old four tasks never paid.

Function calling uses BFCL's prompt mode: the functions go in the system prompt as JSON and the model answers
with a JSON list of calls (BFCL's "ret_fmt=json" variant of its default prompt), the same for every model, with
no chat-template tools. Scoring runs where the runner runs (the Spark): Spider queries on read-only copies of
its databases, MBPP+ code in slmbench/sandbox.py.

Data under data/evals/<task>/, fetched at pinned revisions by `python -m slmbench.practical fetch` (CORD is the
vision track's file). Every task is a fixed shuffle, so a smaller run is a prefix of a larger one.
"""
from __future__ import annotations

import ast, collections, glob, json, random, re, sqlite3, string, sys, time
from contextlib import closing
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/evals"
ORDER = ["bfcl", "ifeval", "hotpot", "ocr_receipt", "spider", "mbpp"]

# --------------------------------------------------------------------------------------------- fetching

BFCL_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
BFCL_CATS = ["simple_python", "multiple", "parallel", "parallel_multiple",
             "live_simple", "live_multiple", "irrelevance", "live_irrelevance"]
HF = {  # task dir -> (dataset, revision, file)
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl"),
    "hotpot": ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab", "distractor/validation-00000-of-00001.parquet"),
    "spider": ("xlangai/spider", "0c350918f3f29ec754f1181c65cdce76cd6c133c", "spider/validation-00000-of-00001.parquet"),
    "mbpp": ("evalplus/mbppplus", "b2d74c91837c3f2a20c1299ae98133cbe7cfa077", "data/test-00000-of-00001-d5781c9c51e02795.parquet"),
}
SPIDER_ZIP = "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"
SPIDER_ZIP_BYTES = 205_800_266   # the official spider_data.zip; HF re-host HAL-9001/spider-databases has the same file


def fetch() -> None:
    """Download what is missing. Nothing fetched is executed; Spider's databases are only opened read-only."""
    import urllib.request, zipfile
    from huggingface_hub import hf_hub_download
    b = DATA / "bfcl"
    base = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{BFCL_COMMIT}/berkeley-function-call-leaderboard/bfcl_eval/data"
    for c in BFCL_CATS:
        for sub in ([""] if "irrelevance" in c else ["", "possible_answer/"]):
            f = b / sub / f"BFCL_v4_{c}.json"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(f"{base}/{sub}BFCL_v4_{c}.json", f)
    (b / "COMMIT").write_text(BFCL_COMMIT + "\n")
    for d, (repo, rev, f) in HF.items():
        if not (DATA / d / f).exists():
            hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=DATA / d)
    z = DATA / "spider/spider_data.zip"
    if not (DATA / "spider/spider_data/database").exists():
        if not z.exists():
            urllib.request.urlretrieve(SPIDER_ZIP, z)
        if z.stat().st_size != SPIDER_ZIP_BYTES:
            raise RuntimeError(f"{z}: {z.stat().st_size} bytes, expected {SPIDER_ZIP_BYTES}")
        dbs = set(_frame("spider").db_id)
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                p = n.split("/")
                if len(p) > 3 and p[1] == "database" and p[2] in dbs and not n.endswith("/"):
                    zf.extract(n, DATA / "spider")
    print("practical task data present under", DATA)


# ------------------------------------------------------------------------------------------------- items

def _frame(name: str):
    """Not cached: each runner on the Spark builds a task's items once per model, and HotpotQA's frame is large."""
    import pandas as pd
    f = sorted(glob.glob(str(DATA / name / "**" / "*.parquet"), recursive=True))
    if not f:
        raise FileNotFoundError(f"no parquet under {DATA / name} (python -m slmbench.practical fetch)")
    return pd.read_parquet(f[0])


def _order(n_rows: int, seed: int) -> list[int]:
    idx = list(range(n_rows))
    random.Random(seed).shuffle(idx)
    return idx


def _item(task, i, messages, gold, max_tokens, **extra):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    return {"id": f"{task}-{i}", "task": task, "gold": gold, "max_tokens": max_tokens, "messages": messages, **extra}


# --- bfcl: BFCL's default prompt-mode system prompt with its JSON return format
#     (constants/default_prompts.py: persona + task, tool_call_no_tag, multiturn_behavior, available_tools)
BFCL_SYSTEM = (
    "You are an expert in composing functions.You are given a question and a set of possible functions. Based on the "
    "question, you will need to make one or more function/tool calls to achieve the purpose. If none of the functions "
    "can be used, point it out. If the given question lacks the parameters required by the function, also point it out."
    "\n\nYou should only return the function calls in your response.\n\nIf you decide to invoke any of the function(s), "
    "you MUST put it in the format of ```json\n[{\"function\":\"func_name1\",\"parameters\":{\"param1\":\"value1\","
    "\"param2\":\"value2\"...}},{\"function\":\"func_name2\",\"parameters\":{\"param\":\"value\"}}]\n```.  You SHOULD NOT "
    "include any other text in the response.\n\nAt each turn, you should try your best to complete the tasks requested "
    "by the user within the current turn. Continue to output functions to call until you have fulfilled the user's "
    "request to the best of your ability. Once you have no more functions to call, the system will consider the current "
    "turn complete and proceed to the next turn or task.\n\nHere is a list of functions in json format that you can "
    "invoke.\n{functions}\n")


@lru_cache(maxsize=None)
def _bfcl(cat: str):
    rows = [json.loads(l) for l in (DATA / "bfcl" / f"BFCL_v4_{cat}.json").read_text().splitlines() if l.strip()]
    if "irrelevance" in cat:
        return rows, {}
    ans = {r["id"]: r["ground_truth"] for r in
           (json.loads(l) for l in (DATA / "bfcl/possible_answer" / f"BFCL_v4_{cat}.json").read_text().splitlines() if l.strip())}
    return rows, ans


def _bfcl_rows(n):
    """(category, row, possible answers): the eight categories in turn (item k is category k % 8), each in its own
    fixed shuffle."""
    pools = {c: _bfcl(c) for c in BFCL_CATS}
    orders = {c: _order(len(pools[c][0]), 31 + j) for j, c in enumerate(BFCL_CATS)}
    for k in range(n):
        c = BFCL_CATS[k % len(BFCL_CATS)]
        rows, ans = pools[c]
        if k // len(BFCL_CATS) >= len(rows):
            break
        r = rows[orders[c][k // len(BFCL_CATS)]]
        yield c, r, ans.get(r["id"])


def items_bfcl(n):
    """BFCL in prompt mode: the functions as JSON in the system prompt, a JSON list of calls as the answer."""
    out = []
    for c, r, answer in _bfcl_rows(n):
        sys_prompt = BFCL_SYSTEM.replace("{functions}", json.dumps(r["function"], indent=4))
        msgs = [dict(m) for m in r["question"][0]]
        if msgs and msgs[0]["role"] == "system":          # as BFCL does: its system prompt first, the item's after it
            msgs[0]["content"] = sys_prompt + "\n\n" + msgs[0]["content"]
        else:
            msgs.insert(0, {"role": "system", "content": sys_prompt})
        out.append(_item("bfcl", r["id"], msgs, {"category": c, "functions": r["function"], "answer": answer}, 320))
    return out


# --- bfcl_fc: the same questions with the functions as chat-template tools (BFCL's "FC" mode), answered through the
#     node's /chat: llama-server renders the tools in the model's own format and parses the calls it writes.
#     Types as bfcl_eval/model_handler/utils.py (GORILLA_TO_OPENAPI, _cast_to_openai_type): a type it does not know,
#     and a property without one, is a string.
_JSON_TYPE = {"integer": "integer", "number": "number", "float": "number", "string": "string", "boolean": "boolean",
              "bool": "boolean", "array": "array", "list": "array", "tuple": "array", "dict": "object", "object": "object",
              "any": "string", "byte": "integer", "short": "integer", "long": "integer", "double": "number", "char": "string"}


def json_schema(node, prop: bool = False):
    """A BFCL parameter description as JSON Schema, recursively: its Python type names (dict, tuple, float, any)
    become JSON Schema's, through properties, items and additionalProperties."""
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k == "type" and isinstance(v, str):
            out[k] = _JSON_TYPE.get(v, "string")
        elif k == "properties" and isinstance(v, dict):
            out[k] = {name: json_schema(sub, prop=True) for name, sub in v.items()}
        elif k in ("items", "additionalProperties") and isinstance(v, dict):
            out[k] = json_schema(v, prop=True)
        else:
            out[k] = v
    if prop and "type" not in out:
        out["type"] = "string"
    return out


def bfcl_tools(functions: list) -> tuple[list, dict]:
    """(OpenAI-format tools, {tool name: BFCL's function name}). Tool names may not hold dots, so BFCL writes them
    as underscores; the map takes a call back to the name the gold answer uses. Two functions of one item that
    would share a tool name are an error, not a guess."""
    names, tools = {}, []
    for f in functions:
        name = f["name"].replace(".", "_")
        if name in names:
            raise ValueError(f"tool name collision: {f['name']} and {names[name]} both become {name}")
        names[name] = f["name"]
        tools.append({"type": "function", "function": {"name": name, "description": f.get("description", ""),
                                                       "parameters": {**json_schema(f.get("parameters") or {}), "type": "object"}}})
    return tools, names


def items_bfcl_fc(n):
    """The questions of items_bfcl(n), in the same order, as tool-calling requests: the item's own messages (no
    prompt-mode system prompt) and its functions as tools. Ids are "bfclfc-<BFCL id>", apart from the strict
    task's, so one task's stored answers are never scored against the other's."""
    out = []
    for c, r, answer in _bfcl_rows(n):
        tools, names = bfcl_tools(r["function"])
        out.append(_item("bfclfc", r["id"], [dict(m) for m in r["question"][0]],
                         {"category": c, "functions": r["function"], "answer": answer, "names": names}, 320, tools=tools))
        out[-1]["task"] = "bfcl_fc"
    return out


@lru_cache(maxsize=None)
def _ifeval():
    return [json.loads(l) for l in (DATA / "ifeval/ifeval_input_data.jsonl").read_text().splitlines() if l.strip()]


def items_ifeval(n):
    rows = _ifeval()
    return [_item("ifeval", rows[i]["key"], rows[i]["prompt"],
                  {"instructions": rows[i]["instruction_id_list"], "kwargs": rows[i]["kwargs"], "prompt": rows[i]["prompt"]}, 1024)
            for i in _order(len(rows), 32)[:n]]


ABSTAIN = "NOT IN TEXT"


def _paragraphs(ctx) -> list[tuple[str, str]]:
    return [(t, "".join(s)) for t, s in zip(ctx["title"], ctx["sentences"])]


def items_hotpot(n):
    """Every second item is unanswerable: both supporting paragraphs are swapped for two paragraphs of another
    question, so there are still ten; the gold is then the abstention. A row whose answer still shows up in the
    remaining text is passed over (yes/no answers excepted)."""
    df = _frame("hotpot")
    donors = _order(len(df), 34)
    out, k = [], 0
    for i in _order(len(df), 33):
        if len(out) == n:
            break
        r = df.iloc[i]
        paras = _paragraphs(r.context)
        support = set(r.supporting_facts["title"])
        answerable = len(out) % 2 == 0
        if not answerable:
            keep = [p for p in paras if p[0] not in support]
            d = df.iloc[donors[k % len(donors)]]
            k += 1
            extra = [p for p in _paragraphs(d.context) if p[0] not in set(d.supporting_facts["title"])]
            paras = keep + extra[:len(paras) - len(keep)]
            ans = str(r.answer).strip()
            if ans.lower() not in ("yes", "no") and ans.lower() in " ".join(t + " " + s for t, s in paras).lower():
                continue
        random.Random(i).shuffle(paras)
        text = "\n\n".join(f"[{t}] {s}" for t, s in paras)
        prompt = (f"Answer the question using only the passages below. Reply with the answer only, as short as possible. "
                  f"If the passages do not contain the answer, reply exactly: {ABSTAIN}\n\n{text}\n\nQuestion: {r.question}")
        out.append(_item("hotpot", r.id, prompt, {"answer": str(r.answer) if answerable else None,
                                                 "answerable": answerable, "type": r.type}, 48))
    return out


def _cord_lines(gt: str) -> str:
    """CORD's annotated words as text lines: words grouped by row_id, rows by their top edge, words left to right."""
    rows = collections.defaultdict(list)
    for line in json.loads(gt)["valid_line"]:
        for w in line["words"]:
            q = w["quad"]
            rows[(line.get("group_id"), w["row_id"])].append((min(q["y1"], q["y2"]), q["x1"], w["text"]))
    ordered = sorted(rows.values(), key=lambda ws: min(y for y, _, _ in ws))
    return "\n".join(" ".join(t for _, _, t in sorted(ws, key=lambda w: w[1])) for ws in ordered)


def items_ocr_receipt(n):
    """The VQA receipt task's receipts and gold, given as text instead of the image."""
    from slmbench import vqa
    df = vqa._frame("cord", images=False)
    out = []
    for i in vqa._order(len(df), 13):
        gold = vqa._receipt_gold(df.ground_truth.iloc[i])
        if not gold:
            continue
        out.append(_item("ocr_receipt", i,
                         "Here is the text of a receipt, one printed line per line:\n\n" + _cord_lines(df.ground_truth.iloc[i]) +
                         "\n\nReply with one JSON object only, with these fields as printed on it: total_price, subtotal_price, "
                         "tax_price, cash_price, change_price. Use null for a field the receipt does not show.", gold, 128))
        if len(out) == n:
            break
    return out


def _db(db_id: str) -> Path:
    return DATA / "spider/spider_data/database" / db_id / f"{db_id}.sqlite"


@lru_cache(maxsize=None)
def _schema(db_id: str) -> str:
    with closing(_connect(db_id)) as c:
        rows = c.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL ORDER BY rowid").fetchall()
    return "\n\n".join(re.sub(r"[ \t]+\n", "\n", r[0].strip()) + ";" for r in rows)


def items_spider(n):
    df = _frame("spider")
    return [_item("spider", i, f"Here is the schema of a SQLite database:\n\n{_schema(df.db_id.iloc[i])}\n\n"
                  f"Write one SQLite query that answers this question: {df.question.iloc[i]}\nReply with the query only.",
                  {"db": df.db_id.iloc[i], "query": df["query"].iloc[i]}, 256)
            for i in _order(len(df), 35)[:n]]


def items_mbpp(n):
    from slmbench import sandbox
    sandbox.selftest()                       # a sandbox that doesn't work fails the run, never the answers
    df = _frame("mbpp")
    out = []
    for i in _order(len(df), 36)[:n]:
        r = df.iloc[i]
        out.append(_item("mbpp", int(r.task_id),
                         "Please provide a self-contained Python script that solves the following problem in a markdown "
                         f"code block:\n```\n\"\"\"\n{r.prompt}\n{r.test_list[0]}\n\"\"\"\n```",
                         {"test": r.test, "imports": list(r.test_imports)}, 512))
    return out


TASKS = {"bfcl_fc": items_bfcl_fc, "bfcl": items_bfcl, "ifeval": items_ifeval, "hotpot": items_hotpot, "ocr_receipt": items_ocr_receipt,
         "spider": items_spider, "mbpp": items_mbpp}
EXECUTED = {"spider", "mbpp"}           # scored by running something: kept from the run, rescored only on request


def golds(executed: bool = False) -> dict:
    """id -> item for every task whose data is here (the executed ones only when asked): rescoring stored answers."""
    out = {}
    for task, f in TASKS.items():
        if task in EXECUTED and not executed:
            continue
        try:
            out.update((it["id"], it) for it in f(100_000))
        except FileNotFoundError:
            pass
    return out


# ----------------------------------------------------------------------------------------------- scoring

def _visible(text: str) -> str:
    """The answer in a stored reply: bench.visible for a /generate text, final_answer for a chat record."""
    from slmbench.bench import visible
    rec = chat_record(text)
    return visible(text) if rec is None else (final_answer(rec) or "")


# --- chat records: what a reply through the node's /chat is stored as (bench.run_task, chat path)
CHAT_FMT = "chat1"
THINK_START = ("<think>", "<|channel>thought")   # Qwen and its kin; Gemma 4
THINK_END = ("</think>", "<channel|>")
HARMONY_FINAL = "<|channel|>final<|message|>"    # gpt-oss


def chat_text(r: dict, think: bool = False, budget=None) -> str:
    """One /chat reply as the text an answer row stores: a JSON object that starts with its format version.
    content, reasoning and tool_calls are the server's parse; raw is the reply as generated (reasoning and tags
    in place); think says whether thinking was switched on for the request."""
    return json.dumps({"fmt": CHAT_FMT, "think": bool(think), "budget": budget, "finish": r.get("finish_reason"),
                       "content": r.get("text") or "", "reasoning": r.get("reasoning") or "",
                       "tool_calls": r.get("tool_calls") or [], "raw": r.get("raw") or ""})


def chat_record(text):
    """The record of a chat_text string; None for any other text (a /generate reply), or a malformed one."""
    if not isinstance(text, str) or not text.startswith('{"fmt": "' + CHAT_FMT + '"'):
        return None
    try:
        rec = json.loads(text)
    except json.JSONDecodeError:
        return None
    return rec if isinstance(rec, dict) else None


def final_answer(rec: dict):
    """The final answer of a chat reply, or None when it has none. Read from the raw reply, as bench.visible reads
    a /generate text, so both paths are scored on the same thing:
      gpt-oss      the text of its final channel; None if the reply never reached it. The server's content can
                   join commentary to the final text, so it is not used.
      thinking on  the text after the reasoning's closing tag; None if reasoning was opened (in the prompt or by
                   the model) and never closed.
      otherwise    the reply, as bench.visible reads it.
    An empty answer is None too."""
    from slmbench.bench import visible
    raw, content = rec.get("raw") or "", rec.get("content") or ""
    if "<|channel|>" in raw or "<|start|>assistant" in raw:
        return (visible(raw) or None) if HARMONY_FINAL in raw else None
    if rec.get("think") and (rec.get("reasoning") or any(t in raw for t in THINK_START)):
        ends = [raw.rfind(t) + len(t) for t in THINK_END if t in raw]
        return (visible(raw[max(ends):]) or None) if ends else None
    return visible(raw if raw else content) or None


def _bfcl_decode(text: str):
    """BFCL's JSON decoding: the outermost [...] as a list of {"function", "parameters"}, as [{name: params}].
    A lone object counts as a list of one. None when nothing decodes."""
    t = _visible(text)
    m = re.search(r"\[.*\]", t, re.S)
    try:
        calls = json.loads(m.group(0)) if m else json.loads(re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M))
    except Exception:
        return None
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list):
        return None
    out = []
    for c in calls:
        if not isinstance(c, dict):
            return None
        name = c.get("function", c.get("name"))
        params = c.get("parameters", c.get("arguments", {}))
        if not isinstance(name, str) or not isinstance(params, dict):
            return None
        out.append({name: params})
    return out


_HARMONY_CALL = re.compile(r"to=functions\.([\w.\-]+)[^<]*(?:<\|constrain\|>\s*json\s*)?<\|message\|>(.*?)"
                           r"(?=<\|call\|>|<\|end\|>|<\|start\|>|$)", re.S)


def _python_calls(t: str):
    """BFCL's other prompt format, the one it defaults to: [f(a=1), mod.g(b="x")], keyword arguments with literal
    values, parsed as BFCL's ast decoder does; a bare call counts as a list of one. None when nothing parses."""
    m = re.search(r"\[.*\]", t, re.S)
    src = m.group(0) if m else t.strip()
    try:
        node = ast.parse(src if src.startswith("[") else f"[{src}]", mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.List) or not node.elts or not all(isinstance(c, ast.Call) for c in node.elts):
        return None
    out = []
    for c in node.elts:
        if c.args:
            return None
        try:
            out.append({ast.unparse(c.func): {k.arg: ast.literal_eval(k.value) for k in c.keywords}})
        except (ValueError, TypeError, SyntaxError):
            return None
    return out


def bfcl_decode_any(text: str):
    """The JSON the prompt asks for (_bfcl_decode), else a call in another standard syntax that names the function
    and its arguments: BFCL's Python-call format (the LFM2.5 models' habit), or gpt-oss's native tool call in its
    harmony commentary channel ("to=functions.<name> ... <|message|>{arguments}"). BFCL's prompt mode, which this
    task follows, counts these as decoding failures; this reading shows how much of a score is format."""
    calls = _bfcl_decode(text)
    if calls is not None:
        return calls
    hits = _HARMONY_CALL.findall(text)
    if hits:
        try:
            out = [{name: json.loads(args.strip())} for name, args in hits]
        except json.JSONDecodeError:
            return None
        return out if all(isinstance(v, dict) for c in out for v in c.values()) else None
    return _python_calls(_visible(text))


def score_bfcl(item, text, any_syntax: bool = False):
    """BFCL's AST check of the decoded calls. any_syntax: decoded with bfcl_decode_any instead of BFCL's JSON
    decoding (a side reading; the task's score is the strict one)."""
    from slmbench.practical_eval import bfcl_ast
    g = item["gold"]
    calls = bfcl_decode_any(text) if any_syntax else _bfcl_decode(text)
    if "irrelevance" in g["category"]:                 # right when no call decodes (BFCL: failure or [] both count)
        ok = not calls
        return ok, float(ok), json.dumps(calls)[:300] if calls else "no call"
    if not calls:
        return False, 0.0, None
    r = bfcl_ast.ast_checker(g["functions"], calls, g["answer"], g["category"])
    return bool(r["valid"]), float(bool(r["valid"])), json.dumps(calls)[:300]


def fc_calls(rec: dict, names: dict):
    """The server's tool_calls as BFCL's decoded form, [{function name: arguments}], with tool names mapped back
    to BFCL's. None when a call's arguments are not a JSON object."""
    out = []
    for tc in rec.get("tool_calls") or []:
        f = tc.get("function") or {}
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                return None
        if not isinstance(args, dict) or not isinstance(f.get("name"), str):
            return None
        out.append({names.get(f["name"], f["name"]): args})
    return out


def score_bfcl_fc(item, text):
    """BFCL's AST check of the calls the server parsed from a chat reply. As in the strict task, an irrelevance
    item is right when the reply holds no usable call, and any other item is wrong without one."""
    from slmbench.practical_eval import bfcl_ast
    g, rec = item["gold"], chat_record(text)
    if rec is None:
        return False, 0.0, None
    calls = fc_calls(rec, g["names"])
    if "irrelevance" in g["category"]:
        ok = not calls
        return ok, float(ok), json.dumps(calls)[:300] if calls else "no call"
    if not calls:
        return False, 0.0, None
    r = bfcl_ast.ast_checker(g["functions"], calls, g["answer"], g["category"])
    return bool(r["valid"]), float(bool(r["valid"])), json.dumps(calls)[:300]


def fc_unparsed(item, text) -> bool:
    """A chat reply with no parsed tool call whose text still holds a call in a standard syntax."""
    rec = chat_record(text)
    if rec is None or rec.get("tool_calls"):
        return False
    return bool(bfcl_decode_any(rec.get("raw") or rec.get("content") or ""))


def ifeval_check(gold: dict, response: str) -> tuple[list[bool], list[bool]]:
    """(strict, loose): per instruction, as evaluation_lib.test_instruction_following_strict / _loose."""
    from slmbench.practical_eval.ifeval import instructions_registry
    r = response.split("\n")
    first, last, both = "\n".join(r[1:]).strip(), "\n".join(r[:-1]).strip(), "\n".join(r[1:-1]).strip()
    variants = [response, response.replace("*", ""), first, last, both,
                first.replace("*", ""), last.replace("*", ""), both.replace("*", "")]
    strict, loose = [], []
    for iid, kw in zip(gold["instructions"], gold["kwargs"]):
        random.seed(0)                  # build_description fills a missing argument at random: the same one every run
        ins = instructions_registry.INSTRUCTION_DICT[iid](iid)
        ins.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        args = ins.get_instruction_args()
        if args and "prompt" in args:
            ins.build_description(prompt=gold["prompt"])
        strict.append(bool(response.strip() and ins.check_following(response)))
        loose.append(any(v.strip() and ins.check_following(v) for v in variants))
    return strict, loose


def score_ifeval(item, text):
    strict, loose = ifeval_check(item["gold"], _visible(text))
    n = len(strict)
    return all(strict), sum(strict) / n, f"strict {sum(strict)}/{n}, loose {sum(loose)}/{n}"


def _norm_answer(s: str) -> str:
    """SQuAD / HotpotQA answer normalisation: lower case, no punctuation, no articles, single spaces."""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred: str, gold: str) -> float:
    p, g = _norm_answer(pred), _norm_answer(gold)
    if (p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer")) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    common = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    if not common:
        return 0.0
    prec, rec = common / len(pt), common / len(gt)
    return 2 * prec * rec / (prec + rec)


def abstains(answer: str) -> bool:
    return bool(re.search(r"\bnot in (the )?(text|passages?)\b", answer, re.I))


def score_hotpot(item, text):
    from slmbench.vqa import _clean
    t = _clean(text)
    g = item["gold"]
    if not g["answerable"]:
        ok = abstains(t)
        return ok, float(ok), t[:120]
    if abstains(t):
        return False, 0.0, t[:120]
    return _norm_answer(t) == _norm_answer(g["answer"]), f1(t, g["answer"]), t[:120]


def score_ocr_receipt(item, text):
    from slmbench import vqa
    return vqa.score({**item, "task": "receipt"}, text)


SQL_TIMEOUT_S = 10
_READ_ONLY = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


def _connect(db_id: str) -> sqlite3.Connection:
    p = _db(db_id)
    if not p.exists():
        raise FileNotFoundError(f"{p} (python -m slmbench.practical fetch)")
    c = sqlite3.connect(f"file:{p}?mode=ro&immutable=1", uri=True, check_same_thread=False)
    c.text_factory = lambda b: b.decode(errors="replace")
    c.set_authorizer(lambda action, *a: sqlite3.SQLITE_OK if action in _READ_ONLY else sqlite3.SQLITE_DENY)
    return c


def run_sql(db_id: str, query: str, timeout_s: float = SQL_TIMEOUT_S):
    """Rows of a read-only query, or raise (any error, a write attempt, or more than timeout_s of work)."""
    with closing(_connect(db_id)) as c:
        t0 = time.monotonic()
        c.set_progress_handler(lambda: 1 if time.monotonic() - t0 > timeout_s else 0, 10_000)
        return c.execute(query).fetchall()


@lru_cache(maxsize=None)
def _gold_rows(db_id: str, query: str):
    return run_sql(db_id, query, timeout_s=60)


def extract_sql(text: str) -> str:
    t = _visible(text)
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", t, re.S | re.I)
    if m:
        t = m.group(1)
    m = re.search(r"\b(SELECT|WITH)\b.*", t, re.S | re.I)
    t = m.group(0) if m else t
    return t.split(";")[0].strip()


def same_rows(pred, gold, ordered: bool) -> bool:
    if ordered:
        return list(pred) == list(gold)
    return collections.Counter(map(tuple, pred)) == collections.Counter(map(tuple, gold))


def score_spider(item, text):
    g = item["gold"]
    q = extract_sql(text)
    if not q:
        return False, 0.0, None
    try:
        rows = run_sql(g["db"], q)
    except Exception as e:
        return False, 0.0, f"{q[:200]} -- {type(e).__name__}: {str(e)[:80]}"
    ok = same_rows(rows, _gold_rows(g["db"], g["query"]), "order by" in g["query"].lower())
    return ok, float(ok), q[:300]


def extract_code(text: str) -> str:
    t = _visible(text)
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", t, re.S | re.I)
    if blocks:
        return max(blocks, key=lambda b: ("def " in b, len(b)))     # the block that defines something, the longest
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)", t, re.S | re.I)   # an unclosed block (cut off at the budget)
    return m.group(1) if m else t


def sanitize_code(code: str) -> str:
    """The answer's imports, functions, classes and plain assignments, as EvalPlus's sanitizer keeps them: the
    model's own asserts, prints and example calls go, and a tail cut off at the token budget is dropped until the
    rest parses. Unchanged if nothing parses."""
    lines = code.split("\n")
    for k in range(len(lines), 0, -1):
        try:
            tree = ast.parse("\n".join(lines[:k]))
            break
        except SyntaxError:
            continue
    else:
        return code
    keep = []
    for n in tree.body:
        if isinstance(n, ast.Assign | ast.AnnAssign) and any(isinstance(x, ast.Call) for x in ast.walk(n)):
            continue                                  # an example call such as result = f(...)
        if isinstance(n, ast.Import | ast.ImportFrom | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Assign | ast.AnnAssign):
            start = min([d.lineno for d in getattr(n, "decorator_list", [])] + [n.lineno])
            keep.append("\n".join(lines[start - 1:n.end_lineno]))
    return "\n\n".join(keep)


def score_mbpp(item, text):
    from slmbench import sandbox
    g = item["gold"]
    code = sanitize_code(extract_code(text))
    if "def " not in code:
        return False, 0.0, "no function"
    prog = "\n".join(g["imports"]) + "\n" + code + "\n\n" + g["test"] + "\n"
    ok, status = sandbox.run_python(prog)
    return ok, float(ok), status


SCORERS = {"bfcl_fc": score_bfcl_fc, "bfcl": score_bfcl, "ifeval": score_ifeval, "hotpot": score_hotpot, "ocr_receipt": score_ocr_receipt,
           "spider": score_spider, "mbpp": score_mbpp}


def score(item: dict, text: str):
    """(correct, partial credit in [0, 1], what was read from the answer).
    A chat record (the /chat path) is scored on its final answer alone: a reply without one, such as reasoning
    that was never closed, is wrong on every task, BFCL's irrelevance items included. The tool-calling task
    reads the record's tool calls instead."""
    if item["task"] == "bfcl_fc":
        return score_bfcl_fc(item, text)
    rec = chat_record(text)
    if rec is not None:
        text = final_answer(rec)
        if text is None:
            return False, 0.0, None
    return SCORERS[item["task"]](item, text)


# ------------------------------------------------------------------------------------------------ checks

def _first(allowed: dict) -> dict:
    """One concrete call from BFCL's possible answers: the first allowed value of each argument (nested dicts
    hold allowed-value lists too); arguments whose first allowed value is "" (may be left out) are left out."""
    def pick(v):
        if isinstance(v, dict):
            return _first(v)
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            return [pick(x) for x in v]
        return v
    return {k: (pick(v[0]) if isinstance(v, list) else v) for k, v in allowed.items()
            if not (isinstance(v, list) and (not v or v[0] == ""))}


def check_golds() -> dict:
    """Score each task's reference answers where it has them: BFCL's first possible value for every argument,
    Spider's gold query, MBPP+'s reference code, CORD's gold fields. All should be right."""
    res = {}
    items = items_bfcl(10_000)
    bad = []
    for it in items:
        g = it["gold"]
        if g["answer"] is None:
            continue
        calls = [{"function": f, "parameters": _first(a)} for c in g["answer"] for f, a in c.items()]
        if not score_bfcl(it, json.dumps(calls))[0]:
            bad.append(it["id"])
    res["bfcl"] = (len(items) - sum(1 for it in items if it["gold"]["answer"] is None) - len(bad), bad[:10])
    items = items_spider(10_000)
    bad = [it["id"] for it in items if not score_spider(it, it["gold"]["query"])[0]]
    res["spider"] = (len(items) - len(bad), bad[:10])
    df = _frame("mbpp")
    items = items_mbpp(10_000)
    code = {f"mbpp-{int(t)}": c for t, c in zip(df.task_id, df.code)}
    bad = [(it["id"], s) for it in items for ok, _, s in [score_mbpp(it, f"```python\n{code[it['id']]}\n```")] if not ok]
    res["mbpp"] = (len(items) - len(bad), bad[:10])
    items = items_ocr_receipt(10_000)
    bad = [it["id"] for it in items if not score_ocr_receipt(it, json.dumps(it["gold"]))[0]]
    res["ocr_receipt"] = (len(items) - len(bad), bad[:10])
    return res


def rescore(answers: Path, tasks=EXECUTED) -> Path:
    """Re-run the executed scorers (spider, mbpp) over an answers.jsonl, after a scorer fix. The runner keeps
    appending to answers.jsonl, so the verdicts go to a sidecar, answers_rescored.jsonl next to it, which
    campaign/analyze.py applies over the stored ones."""
    g = {k: v for k, v in golds(executed=True).items() if v["task"] in tasks}
    out = answers.with_name("answers_rescored.jsonl")
    tmp = out.with_suffix(".tmp")
    n = 0
    with tmp.open("w") as f:
        for l in answers.read_text().splitlines():
            r = json.loads(l) if l.strip() else {}
            if r.get("id") in g and r.get("task") in tasks:
                ok, frac, got = score(g[r["id"]], r["text"])
                f.write(json.dumps({"device": r.get("device"), "model": r.get("model"), "id": r["id"], "task": r["task"],
                                    "correct": bool(ok), "partial": frac, "got": got}) + "\n")
                n += 1
    tmp.replace(out)
    print(f"{answers}: {n} answers rescored -> {out}")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        fetch()
    elif cmd == "check":
        for t, (n_ok, bad) in check_golds().items():
            print(f"{t:12s} {n_ok} reference answers right; wrong: {bad}")
    elif cmd == "rescore" and len(sys.argv) > 2:
        for a in sys.argv[2:]:
            rescore(Path(a))
    elif cmd == "show" and len(sys.argv) > 2:
        for it in TASKS[sys.argv[2]](int(sys.argv[3]) if len(sys.argv) > 3 else 2):
            print(json.dumps({k: v for k, v in it.items() if k != "gold"}, indent=1)[:4000], "\n")
    else:
        print("usage: python -m slmbench.practical fetch | check | rescore <answers.jsonl>... | show <task> [n]")
