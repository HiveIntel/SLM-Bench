"""Chat entries (the node's /chat path): tool-calling items and their scorer, chat records and the final-answer
check, run_task's chat path, the paired analysis, and the wall window of a run without cost workloads."""
import json, sys
from pathlib import Path

import pytest

from slmbench import bench, practical

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "campaign"))
import chat_analysis  # noqa: E402

FUNCS = [{"name": "math.hypot", "description": "Euclidean norm.", "parameters": {"type": "dict", "properties": {
    "x": {"type": "integer", "description": "x"}, "y": {"type": "float", "description": "y"}}, "required": ["x", "y"]}},
         {"name": "weather.get", "description": "Weather in a city.", "parameters": {"type": "dict", "properties": {
    "city": {"type": "string", "description": "city"}, "unit": {"type": "string", "description": "C or F"}}, "required": ["city"]}}]


def fc_item(cat, answer):
    tools, names = practical.bfcl_tools(FUNCS)
    return {"id": "bfclfc-x", "task": "bfcl_fc", "tools": tools,
            "gold": {"category": cat, "functions": FUNCS, "answer": answer, "names": names}}


def reply(content="", tool_calls=(), raw=None, reasoning="", finish="stop", think=False, budget=None):
    """A stored chat record, as bench.run_task writes it from a node /chat reply."""
    calls = [{"type": "function", "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}} for n, a in tool_calls]
    return practical.chat_text({"text": content, "reasoning": reasoning, "tool_calls": calls, "finish_reason": finish,
                                "raw": content if raw is None else raw}, think=think, budget=budget)


# ------------------------------------------------------------------------------------------- tools

def test_schema_conversion_is_recursive():
    s = practical.json_schema({"type": "dict", "properties": {
        "pts": {"type": "array", "items": {"type": "tuple", "items": {"type": "float"}}},
        "opts": {"type": "dict", "properties": {"any": {"type": "any"}, "n": {"type": "integer", "default": 1}, "untyped": {"description": "x"}}},
        "flag": {"type": "boolean"}, "odd": {"type": "HashMap"}}, "required": ["pts"]})
    assert s["type"] == "object" and s["required"] == ["pts"]
    assert s["properties"]["pts"] == {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}
    assert s["properties"]["opts"]["type"] == "object"
    assert s["properties"]["opts"]["properties"] == {"any": {"type": "string"}, "n": {"type": "integer", "default": 1},
                                                     "untyped": {"description": "x", "type": "string"}}
    assert s["properties"]["flag"] == {"type": "boolean"} and s["properties"]["odd"] == {"type": "string"}


def test_tool_names_map_back_and_collisions_are_errors():
    tools, names = practical.bfcl_tools(FUNCS)
    assert [t["function"]["name"] for t in tools] == ["math_hypot", "weather_get"]
    assert names == {"math_hypot": "math.hypot", "weather_get": "weather.get"}
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert tools[0]["function"]["parameters"]["properties"]["y"]["type"] == "number"
    assert FUNCS[0]["parameters"]["type"] == "dict"                      # the gold's description is left as BFCL has it
    with pytest.raises(ValueError):
        practical.bfcl_tools([{"name": "a.b", "parameters": {}}, {"name": "a_b", "parameters": {}}])


def test_fc_scores_single_parallel_and_irrelevance():
    simple = fc_item("simple_python", [{"math.hypot": {"x": [4], "y": [5.0]}}])
    assert practical.score(simple, reply(tool_calls=[("math_hypot", {"x": 4, "y": 5})]))[0]      # an int for a float, as BFCL allows
    assert not practical.score(simple, reply(tool_calls=[("math_hypot", {"x": 4, "y": 6})]))[0]
    assert not practical.score(simple, reply(tool_calls=[("math_hypot", '{"x": 4, ')]))[0]       # arguments that are not JSON
    assert not practical.score(simple, reply("math.hypot(x=4, y=5)"))[0]                          # a call in the text is no tool call
    assert practical.fc_unparsed(simple, reply("[math.hypot(x=4, y=5)]"))
    assert not practical.fc_unparsed(simple, reply("I cannot do that."))
    assert not practical.score(simple, '[{"function": "math.hypot", "parameters": {"x": 4, "y": 5}}]')[0]  # not a chat record
    par = fc_item("parallel", [{"weather.get": {"city": ["Oslo"], "unit": ["", "C"]}}, {"weather.get": {"city": ["Rome"], "unit": ["", "C"]}}])
    assert practical.score(par, reply(tool_calls=[("weather_get", {"city": "Rome"}), ("weather_get", {"city": "Oslo"})]))[0]
    assert not practical.score(par, reply(tool_calls=[("weather_get", {"city": "Rome"})]))[0]
    irr = fc_item("irrelevance", None)
    assert practical.score(irr, reply("None of the functions fits."))[0]
    assert not practical.score(irr, reply(tool_calls=[("weather_get", {"city": "Oslo"})]))[0]


def test_fc_items_are_the_strict_items_under_their_own_ids():
    try:
        strict, fc = practical.items_bfcl(24), practical.items_bfcl_fc(24)
    except FileNotFoundError:
        pytest.skip("no bfcl data (python -m slmbench.practical fetch)")
    assert [i["id"] for i in fc] == ["bfclfc-" + i["id"].split("-", 1)[1] for i in strict]
    assert all(i["task"] == "bfcl_fc" and i["tools"] and i["max_tokens"] == s["max_tokens"] for i, s in zip(fc, strict))
    assert all(f["gold"]["answer"] == s["gold"]["answer"] and f["gold"]["functions"] == s["gold"]["functions"] for f, s in zip(fc, strict))
    assert not any("list of functions in json format" in m["content"] for i in fc for m in i["messages"])  # no prompt-mode system prompt
    golds = practical.golds()
    assert golds[strict[0]["id"]]["task"] == "bfcl" and golds[fc[0]["id"]]["task"] == "bfcl_fc"


# ------------------------------------------------------------------------------------------- chat records

HOTPOT = {"id": "hotpot-a", "task": "hotpot", "gold": {"answer": "Oslo", "answerable": True, "type": "bridge"}}
IRR = {"id": "bfcl-i", "task": "bfcl", "gold": {"category": "irrelevance", "functions": FUNCS, "answer": None}}


def test_a_chat_record_is_scored_on_its_final_answer():
    assert practical.chat_record("Oslo") is None and practical.chat_record('{"fmt": "chat1", broken') is None
    assert practical.score(HOTPOT, reply("Oslo"))[0]                                              # thinking off: the reply itself
    # thinking on, reasoning opened in the prompt: the raw reply starts inside it
    done = reply("Oslo", reasoning="Bergen? No.", raw="Bergen? No.\n</think>\n\nOslo", think=True, budget=256)
    assert practical.final_answer(practical.chat_record(done)) == "Oslo" and practical.score(HOTPOT, done)[0]
    cut = reply("", reasoning="It could be Oslo", raw="It could be Oslo", finish="length", think=True, budget=256)
    assert practical.final_answer(practical.chat_record(cut)) is None
    assert practical.score(HOTPOT, cut) == (False, 0.0, None)                                     # a draft inside open reasoning earns nothing
    gemma = reply("Oslo", reasoning="hm", raw="<|channel>thought\nhm<channel|>Oslo", think=True, budget=64)
    assert practical.score(HOTPOT, gemma)[0]
    assert practical.score(HOTPOT, reply("", raw="<|channel>thought\nOslo, I think", finish="length", think=True)) == (False, 0.0, None)
    assert practical.score(HOTPOT, reply("", raw="hm\n</think>\n\n", reasoning="hm", think=True)) == (False, 0.0, None)  # closed, then nothing
    assert practical._visible(done) == "Oslo" and practical._visible("<think>x</think>Oslo") == "Oslo"


def test_no_final_answer_is_wrong_even_on_an_irrelevance_item():
    assert practical.score(IRR, "I cannot help with that.")[0]                                    # the strict task, /generate
    assert practical.score(IRR, reply("I cannot help with that.", think=True))[0]                 # answered without reasoning
    open_ = reply("", reasoning="Which function", raw="Which function", finish="length", think=True, budget=256)
    assert practical.score(IRR, open_) == (False, 0.0, None)


def test_gpt_oss_is_scored_on_its_final_channel_alone():
    raw = ("<|channel|>analysis<|message|>Bergen or Oslo?<|end|><|start|>assistant<|channel|>commentary<|message|>Checking the text."
           "<|end|><|start|>assistant<|channel|>final<|message|>Oslo<|return|>")
    both = reply("Checking the text.Oslo", reasoning="Bergen or Oslo?", raw=raw, think=True)       # the server joined commentary to it
    assert practical.final_answer(practical.chat_record(both)) == "Oslo" and practical.score(HOTPOT, both)[0]
    only = reply("Checking the text.", reasoning="Bergen or Oslo?", think=True, finish="length",
                 raw="<|channel|>analysis<|message|>Bergen or Oslo?<|end|><|start|>assistant<|channel|>commentary<|message|>Checking the text.")
    assert practical.score(HOTPOT, only) == (False, 0.0, None)


# ------------------------------------------------------------------------------------------- run_task

class ChatNode(bench.Node):
    """Counts calls per path; replies "Oslo" (with a closed reasoning when a budget is set)."""
    def __init__(self):
        self.calls, self.episodes = [], 0

    def template(self, messages, kwargs=None):
        return messages[-1]["content"]

    def post(self, path, js):
        if path == "/episode/start":
            self.episodes += 1
            return {}
        if path == "/episode/end":
            return {"telemetry": {"energy_dynamic_j": 10.0, "idle_w": 1.0}}
        self.calls.append((path, js))
        rec = {"prompt_tokens": 5, "gen_tokens": 3, "stop_reason": "eos", "telemetry": {"energy_j": 1.0},
               "timing": {"wall_s": 0.5, "ttft_s": 0.1, "decode_tok_s": 9.0}, "text": "Oslo"}
        if path == "/chat":
            think = js.get("reasoning_budget_tokens") is not None
            rec.update(finish_reason="stop", reasoning="hm" if think else "", tool_calls=[], raw="hm\n</think>\n\nOslo" if think else "Oslo")
        return rec


def items(n):
    return [{**HOTPOT, "id": f"hotpot-{i}", "max_tokens": 48, "messages": [{"role": "user", "content": "q"}]} for i in range(n)]


def test_run_task_chat_path_stores_a_record_and_keeps_the_blocks():
    node = ChatNode()
    summ, per = bench.run_task(node, items(25), kwargs={"enable_thinking": True}, chat={"think": True, "budget": 256})
    assert node.episodes == 3 and {p for p, _ in node.calls} == {"/chat"}
    js = node.calls[0][1]
    assert js["reasoning_budget_tokens"] == 256 and js["chat_template_kwargs"] == {"enable_thinking": True}
    assert js["temperature"] == 0.0 and js["seed"] == 1 and "tools" not in js
    assert summ["correct"] == 25 and [p["block"] for p in per] == [0] * 10 + [1] * 10 + [2] * 5
    rec = practical.chat_record(per[0]["text"])
    assert rec["think"] and rec["budget"] == 256 and rec["reasoning"] == "hm" and per[0]["path"] == "chat" and per[0]["finish"] == "stop"
    node = ChatNode()
    _, per = bench.run_task(node, items(25), chat={"think": False, "budget": None}, blocks=[1])   # one block of the same list
    assert [p["id"] for p in per] == [f"hotpot-{i}" for i in range(10, 20)] and "reasoning_budget_tokens" not in node.calls[0][1]
    node = ChatNode()
    _, per = bench.run_task(node, items(12))                                                       # the /generate path is as it was
    assert {p for p, _ in node.calls} == {"/generate"} and per[0]["text"] == "Oslo" and "path" not in per[0]


# ------------------------------------------------------------------------------------------- analysis

def rows(scores, energy, task="hotpot", block=10):
    return {f"{task}-{i}": {"id": f"{task}-{i}", "task": task, "partial": s, "correct": bool(s), "energy_j": energy, "block": i // block}
            for i, s in enumerate(scores)}


def test_paired_uses_shared_items_and_whole_blocks():
    a, b = rows([1] * 20, 30.0), rows([1] * 10 + [0] * 10, 10.0)
    p = chat_analysis.paired(a, b)
    assert p["n"] == 20 and p["dq"] == 0.5 and p["dq_lo"] <= 0.5 <= p["dq_hi"] and p["dq_lo"] > 0
    assert p["j_a"] == 30.0 and p["j_b"] == 10.0 and p["blocks"] == 2 and p["se_a"] == 0.0
    b.pop("hotpot-19")                                    # arm b lost one item: its block no longer counts for energy
    p = chat_analysis.paired(a, b)
    assert p["n"] == 19 and p["blocks"] == 1
    rec = {}
    chat_analysis._put(rec, "think_vs", chat_analysis.paired(a, rows([1] * 10 + [0] * 10, 10.0)), "base")
    assert rec["think_vs_base"] == "base" and rec["think_vs_j_ratio"] == 3.0 and rec["think_vs_dq_per_kj"] == pytest.approx(0.5 / 20 * 1000)
    rec = {}
    chat_analysis._put(rec, "think_vs", chat_analysis.paired(a, rows([0] * 20, 30.0)))
    assert rec["think_vs_dq"] == 1.0 and rec["think_vs_dq_per_kj"] is None            # no energy difference to divide by


def test_token_estimates_count_only_where_they_add_up():
    ans = {}
    for t in practical.ORDER:
        for i in range(4):
            ans[f"{t}-{i}"] = {"id": f"{t}-{i}", "task": t, "partial": 1.0, "correct": True, "energy_j": 5.0, "gen_tokens": 300,
                               "prompt_tokens": 100, "max_tokens": 400, "wall_s": 1.0, "block": 0,
                               "text": reply("x", reasoning="r", raw="r\n</think>\n\nx", think=True, budget=256)}
    tok = [{"id": i, "gen_tokens": 300, "raw_tokens": 299, "end_token": 1, "diff": 0, "reasoning_tokens": 255, "answer_tokens": 40,
            "answer_cap": 48, "answer_cut": None} for i in ans]
    tok[0] = {**tok[0], "raw_tokens": 280, "diff": 19, "reasoning_tokens": 10}        # does not add up: left out
    tok[1] = {**tok[1], "end_token": 0, "raw_tokens": 300, "reasoning_tokens": 100}   # cut off, no end token: adds up
    rec = {"think_budget": 256}
    chat_analysis.think_fields(rec, ans, tok)
    first = practical.ORDER[0]
    assert rec[f"think_recon_{first}"] == 0.75 and rec[f"think_saturated_{first}"] == pytest.approx(2 / 3)
    assert rec[f"think_rtok_item_{first}"] == pytest.approx((100 + 255 + 255) / 3)
    assert rec["think_quality"] == 1.0 and rec["think_valid"] == 1.0 and rec["think_j_per_item"] == 5.0
    assert "prac_quality" not in rec


def test_cut_answer_is_a_separate_score():
    ans = {"hotpot-0": {"id": "hotpot-0", "task": "hotpot", "partial": 1.0, "correct": True, "energy_j": 5.0, "gen_tokens": 90,
                        "prompt_tokens": 100, "max_tokens": 400, "wall_s": 1.0, "block": 0, "text": reply("Oslo", think=False)}}
    tok = [{"id": "hotpot-0", "gen_tokens": 90, "raw_tokens": 89, "end_token": 1, "diff": 0, "reasoning_tokens": 0, "answer_tokens": 80,
            "answer_cap": 48, "answer_cut": "Bergen"}]
    rec = {}
    chat_analysis._GOLD[False] = chat_analysis._GOLD[True] = {"hotpot-0": {**HOTPOT, "id": "hotpot-0"}}
    try:
        chat_analysis.think_fields(rec, ans, tok)
    finally:
        chat_analysis._GOLD.clear()
    assert rec["think_score_hotpot"] == 1.0 and rec["think_score_cut_hotpot"] == 0.0 and rec["think_long_answer_hotpot"] == 1.0


def test_tool_support_class_comes_from_the_probe_and_the_run():
    def row(i, calls):
        return {"id": f"bfclfc-x{i}", "task": "bfcl_fc", "partial": 1.0, "correct": True, "energy_j": 5.0, "gen_tokens": 20,
                "prompt_tokens": 100, "max_tokens": 320, "wall_s": 1.0, "block": 0,
                "text": reply(tool_calls=[("f", {"a": 1})] * calls) if calls else reply("no call")}
    caps = {"supports_tools": True, "supports_parallel_tool_calls": True}
    probe = {"caps": caps, "single": {"chat_format": "peg-native", "grammar_chars": 10, "tool_in_prompt": True, "calls": 1},
             "parallel": {"calls": 1}}
    chat_analysis._GOLD[False] = {}
    try:
        rec = {}
        chat_analysis.fc_fields(rec, {r["id"]: r for r in (row(0, 1), row(1, 2))}, [probe])
        assert rec["fc_class"] == "native" and rec["fc_parallel"] == "shown" and "fc_excluded" not in rec   # the run decides, not the probe
        rec = {}
        chat_analysis.fc_fields(rec, {r["id"]: r for r in (row(0, 1), row(1, 0))}, [probe])
        assert rec["fc_parallel"] == "single call only"
        rec = {}
        hidden = {**probe, "caps": {"supports_tools": False}, "single": {**probe["single"], "tool_in_prompt": False, "calls": 0}}
        chat_analysis.fc_fields(rec, {r["id"]: r for r in (row(0, 0), row(1, 0))}, [hidden])
        assert rec["fc_class"] == "tools not rendered" and rec["fc_excluded"] and rec["fc_parallel"] == "no calls"
    finally:
        chat_analysis._GOLD.clear()


# ------------------------------------------------------------------------------------------- wall windows


def test_paired_takes_a_stored_run_s_blocks_from_its_order():
    a = {f"bfclfc-{i}": {"id": f"bfclfc-{i}", "task": "bfcl_fc", "partial": 1.0, "correct": True, "energy_j": 4.0, "block": i // 10} for i in range(20)}
    b = {f"bfcl-{i}": {"id": f"bfcl-{i}", "task": "bfcl", "partial": 0.0, "correct": False, "energy_j": 2.0} for i in range(20)}  # no block field
    p = chat_analysis.paired(a, b, key=lambda i: "bfcl-" + i.split("-", 1)[1])
    assert p["n"] == 20 and p["dq"] == 1.0 and p["blocks"] == 2 and p["j_a"] == 4.0 and p["j_b"] == 2.0
