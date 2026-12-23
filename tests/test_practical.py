"""Practical text tasks (slmbench/practical.py): scorers, the code sandbox, and stable item lists."""
import json, shutil

import pytest

from slmbench import bench, practical, sandbox

FUNCS = [{"name": "math.hypot", "description": "Euclidean norm.", "parameters": {"type": "dict", "properties": {
    "x": {"type": "integer", "description": "x"}, "y": {"type": "integer", "description": "y"},
    "z": {"type": "integer", "description": "z, optional"}}, "required": ["x", "y"]}},
         {"name": "weather.get", "description": "Weather in a city.", "parameters": {"type": "dict", "properties": {
    "city": {"type": "string", "description": "city"}, "unit": {"type": "string", "description": "C or F"}}, "required": ["city"]}}]


def bfcl_item(cat, answer):
    return {"id": "bfcl-x", "task": "bfcl", "gold": {"category": cat, "functions": FUNCS, "answer": answer}}


def calls(*cs):
    return "```json\n" + json.dumps([{"function": f, "parameters": p} for f, p in cs]) + "\n```"


def test_bfcl_simple_multiple_and_parallel():
    simple = bfcl_item("simple_python", [{"math.hypot": {"x": [4], "y": [5], "z": ["", 0]}}])
    assert practical.score(simple, calls(("math.hypot", {"x": 4, "y": 5})))[0]
    assert practical.score(simple, calls(("math.hypot", {"x": 4, "y": 5, "z": 0})))[0]
    assert not practical.score(simple, calls(("math.hypot", {"x": 4, "y": 6})))[0]          # wrong value
    assert not practical.score(simple, calls(("math.hypot", {"x": 4})))[0]                  # missing required
    assert not practical.score(simple, calls(("math.hypot", {"x": 4, "y": 5, "w": 1})))[0]  # unexpected argument
    assert not practical.score(simple, "I would call math.hypot(4, 5)")[0]                   # nothing decodes
    multiple = bfcl_item("multiple", [{"weather.get": {"city": ["Berlin", "berlin"], "unit": ["", "C"]}}])
    assert practical.score(multiple, calls(("weather.get", {"city": "BERLIN"})))[0]         # strings: case and spaces ignored
    assert not practical.score(multiple, calls(("math.hypot", {"x": 1, "y": 2})))[0]
    parallel = bfcl_item("parallel", [{"weather.get": {"city": ["Berlin"], "unit": [""]}},
                                      {"weather.get": {"city": ["Paris"], "unit": [""]}}])
    assert practical.score(parallel, calls(("weather.get", {"city": "Paris"}), ("weather.get", {"city": "Berlin"})))[0]  # any order
    assert not practical.score(parallel, calls(("weather.get", {"city": "Paris"})))[0]                                 # one missing


def test_bfcl_irrelevance_is_right_when_no_call_decodes():
    item = bfcl_item("live_irrelevance", None)
    assert practical.score(item, "[]")[0]
    assert practical.score(item, "None of the functions can be used: the question lacks a city.")[0]
    assert not practical.score(item, calls(("weather.get", {"city": "Rome"})))[0]


def test_bfcl_decoding_takes_a_lone_object_and_name_arguments():
    assert practical._bfcl_decode('{"name": "weather.get", "arguments": {"city": "Rome"}}') == [{"weather.get": {"city": "Rome"}}]
    assert practical._bfcl_decode("<think>maybe [x]</think>\n[]") == []
    assert practical._bfcl_decode("no json here") is None


def ifeval_gold(ids, kwargs, prompt="Write something."):
    return {"id": "ifeval-x", "task": "ifeval", "gold": {"instructions": ids, "kwargs": kwargs, "prompt": prompt}}


def test_ifeval_strict_and_partial():
    item = ifeval_gold(["punctuation:no_comma", "change_case:english_lowercase"], [{}, {}])
    ok, frac, got = practical.score(item, "all lower case and no commas here.")
    assert ok and frac == 1.0 and got.startswith("strict 2/2")
    ok, frac, _ = practical.score(item, "Upper Case, with a comma.")
    assert not ok and frac == 0.0
    ok, frac, _ = practical.score(item, "lower case, but a comma.")
    assert not ok and frac == 0.5


def test_ifeval_letter_frequency_counts_punctuation_the_same_every_run():
    # IFEval item 1129 asks for 6 or more "!"; upstream checked a random letter instead
    kw = [{"let_relation": "at least", "letter": "!", "let_frequency": 6}]
    gold = ifeval_gold(["keywords:letter_frequency"], kw)["gold"]
    assert all(practical.ifeval_check(gold, "Wow! New! Cold! Sweet! Gentle! Now!")[0] for _ in range(20))
    assert not any(practical.ifeval_check(gold, "Wow! New! Cold!")[0][0] for _ in range(20))


def test_ifeval_loose_forgives_a_preamble_line():
    gold = ifeval_gold(["startend:end_checker"], [{"end_phrase": "Is there anything else?"}])["gold"]
    strict, loose = practical.ifeval_check(gold, "Some text. Is there anything else?\n(note)")
    assert strict == [False] and loose == [True]


def test_hotpot_f1_and_abstention():
    ans = {"id": "hotpot-a", "task": "hotpot", "gold": {"answer": "Lake Geneva", "answerable": True, "type": "bridge"}}
    una = {"id": "hotpot-b", "task": "hotpot", "gold": {"answer": None, "answerable": False, "type": "bridge"}}
    assert practical.score(ans, "Answer: Lake Geneva")[:2] == (True, 1.0)
    ok, f, _ = practical.score(ans, "the shore of Lake Geneva")
    assert not ok and 0.5 < f < 1.0
    assert practical.score(ans, "NOT IN TEXT")[:2] == (False, 0.0)      # abstaining when the answer is there
    assert practical.score(una, "NOT IN TEXT")[:2] == (True, 1.0)
    assert practical.score(una, "Not in the passages.")[0]
    assert not practical.score(una, "Lake Geneva")[0]                    # inventing an answer
    assert practical.f1("yes", "no") == 0.0


@pytest.fixture
def spider_db(tmp_path, monkeypatch):
    import sqlite3
    d = tmp_path / "spider/spider_data/database/shop"
    d.mkdir(parents=True)
    c = sqlite3.connect(d / "shop.sqlite")
    c.executescript("CREATE TABLE item (id INTEGER, name TEXT, price REAL);"
                    "INSERT INTO item VALUES (1, 'pen', 2.5), (2, 'ink', 9.0), (3, 'cap', 2.5);")
    c.commit()
    c.close()
    monkeypatch.setattr(practical, "DATA", tmp_path)
    practical._gold_rows.cache_clear()
    yield "shop"
    practical._gold_rows.cache_clear()


def test_spider_execution_match(spider_db):
    item = {"id": "spider-x", "task": "spider", "gold": {"db": spider_db, "query": "SELECT name FROM item WHERE price < 5"}}
    assert practical.score(item, "```sql\nSELECT name FROM item WHERE price <= 2.5;\n```")[0]      # other query, same rows
    assert practical.score(item, "SELECT name FROM item WHERE price < 5 ORDER BY name DESC")[0]   # order free without ORDER BY
    assert not practical.score(item, "SELECT name FROM item")[0]
    assert not practical.score(item, "SELECT nam FROM item")[0]                                    # an error is wrong
    ordered = {**item, "gold": {"db": spider_db, "query": "SELECT name FROM item ORDER BY price DESC, name"}}
    assert practical.score(ordered, "SELECT name FROM item ORDER BY price DESC, name")[0]
    assert not practical.score(ordered, "SELECT name FROM item ORDER BY name")[0]


def test_spider_is_read_only_and_time_limited(spider_db):
    with pytest.raises(Exception):
        practical.run_sql(spider_db, "DELETE FROM item")
    with pytest.raises(Exception):
        practical.run_sql(spider_db, "ATTACH DATABASE 'x.db' AS x")
    with pytest.raises(Exception):   # a runaway recursive query is interrupted
        practical.run_sql(spider_db, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n",
                          timeout_s=0.5)
    assert practical.run_sql(spider_db, "SELECT count(*) FROM item") == [(3,)]


needs_bwrap = pytest.mark.skipif(not shutil.which("bwrap"), reason="bubblewrap not installed")


@needs_bwrap
def test_sandbox_passes_fails_and_contains():
    assert sandbox.run_python("import numpy\nassert numpy.arange(3).sum() == 3\n") == (True, "pass")
    ok, st = sandbox.run_python("assert 1 == 2, 'nope'\n")
    assert not ok and st.startswith("fail: AssertionError")
    ok, _ = sandbox.run_python("import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=2)\n")
    assert not ok
    ok, _ = sandbox.run_python("open('/usr/evil', 'w')\n")
    assert not ok
    ok, _ = sandbox.run_python("import os\nassert not os.path.exists(os.path.expanduser('~/.ssh'))\n")
    assert ok                                     # the home directory is not there
    ok, st = sandbox.run_python("while True: pass\n", wall_s=3)
    assert not ok and st == "timeout"


@needs_bwrap
def test_mbpp_scoring_runs_code_with_the_tests():
    item = {"id": "mbpp-x", "task": "mbpp", "gold": {"imports": [], "test":
            "for a, b in [(1, 2), (3, 4)]:\n    assert add(a, b) == a + b\n"}}
    assert practical.score(item, "Here:\n```python\ndef add(a, b):\n    return a + b\n```")[0]
    assert not practical.score(item, "```python\ndef add(a, b):\n    return a - b\n```")[0]
    assert practical.score(item, "no code at all")[2] == "no function"


def test_ocr_receipt_uses_the_vqa_receipt_scorer():
    item = {"id": "ocr_receipt-1", "task": "ocr_receipt", "gold": {"total_price": "60.000", "tax_price": "5.455"}}
    ok, frac, _ = practical.score(item, '{"total_price": "60,000", "tax_price": "5.455", "cash_price": null}')
    assert ok and frac == 1.0
    assert practical.score(item, '{"total_price": "60.000"}')[1] == 0.5


def test_bench_routes_practical_tasks_and_keeps_their_text():
    item = {"id": "hotpot-a", "task": "hotpot", "gold": {"answer": "x", "answerable": False, "type": "bridge"}}
    assert bench.score(item, "NOT IN TEXT")[0]
    assert set(practical.ORDER) <= set(bench.ALL_TASKS) and not set(practical.ORDER) & set(bench.TASKS)


@pytest.mark.parametrize("task", practical.ORDER)
def test_items_are_a_stable_prefix(task):
    try:
        big = practical.TASKS[task](48)
    except FileNotFoundError:
        pytest.skip(f"no {task} data (python -m slmbench.practical fetch)")
    small = practical.TASKS[task](16)
    assert [i["id"] for i in small] == [i["id"] for i in big[:16]]
    assert len({i["id"] for i in big}) == len(big)
    assert all(i["task"] == task and i["max_tokens"] > 0 and i["messages"] for i in big)


def test_bfcl_items_cycle_the_categories():
    try:
        items = practical.items_bfcl(16)
    except FileNotFoundError:
        pytest.skip("no BFCL data")
    assert [i["gold"]["category"] for i in items[:8]] == practical.BFCL_CATS
    assert items[0]["messages"][0]["role"] == "system" and "json format" in items[0]["messages"][0]["content"]


def test_hotpot_alternates_answerable_items():
    try:
        items = practical.items_hotpot(10)
    except FileNotFoundError:
        pytest.skip("no HotpotQA data")
    assert [i["gold"]["answerable"] for i in items] == [True, False] * 5
    for i in items:
        if not i["gold"]["answerable"]:
            assert i["messages"][0]["content"].count("\n\n[") >= 8       # still about ten passages


def test_code_is_sanitised_like_evalplus():
    code = ("import math\n@staticmethod\ndef f(x):\n    return math.floor(x)\n\nprint(f(1))\nassert f(2) == 3\n"
            "result = f(3)\nK = 5\nassert f(3) == [1,")
    out = practical.sanitize_code(code)
    assert "def f(x)" in out and "@staticmethod" in out and "import math" in out and "K = 5" in out
    assert "assert" not in out and "print" not in out and "result" not in out
    assert practical.sanitize_code("def g(:\n") == "def g(:\n"           # nothing parses: unchanged


def test_bfcl_any_syntax_reads_python_calls_and_harmony_but_strict_does_not():
    simple = bfcl_item("simple_python", [{"math.hypot": {"x": [4], "y": [5], "z": ["", 0]}}])
    py = "[math.hypot(x=4, y=5)]"
    harmony = ("<|channel|>analysis<|message|>Need to call it.<|end|><|start|>assistant<|channel|>commentary "
               "to=functions.math.hypot <|constrain|>json<|message|>{\"x\":4,\"y\":5}")
    for text in (py, "math.hypot(x=4, y=5)", harmony):
        assert not practical.score(simple, text)[0]                              # the task's score: JSON only
        assert practical.score_bfcl(simple, text, any_syntax=True)[0]
    assert practical.score_bfcl(simple, calls(("math.hypot", {"x": 4, "y": 5})), any_syntax=True)[0]
    assert practical.bfcl_decode_any("[weather.get(city='Rome'), weather.get(city='Paris', unit=None)]") == [
        {"weather.get": {"city": "Rome"}}, {"weather.get": {"city": "Paris", "unit": None}}]
    assert practical.bfcl_decode_any("[math.hypot(4, 5)]") is None                 # positional: not BFCL's format
    assert practical.bfcl_decode_any("The answer is 5.") is None
    irr = bfcl_item("irrelevance", None)
    assert not practical.score_bfcl(irr, py, any_syntax=True)[0]                 # a call where none belongs

