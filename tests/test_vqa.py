"""VQA tasks: scoring, items, and how images reach the node."""
import json

import pytest

from slmbench import bench, vqa


def test_scores_read_the_visible_answer():
    s = vqa.score
    assert s({"task": "pope", "gold": "yes"}, "Yes, there is.")[0]
    assert not s({"task": "pope", "gold": "yes"}, "No.")[0]
    assert s({"task": "count", "gold": 4}, "four")[2] == 4 and s({"task": "count", "gold": 4}, "4 dogs")[0]
    assert s({"task": "mmstar", "gold": "B"}, "<think>A or B?</think>B. The cat")[0]
    assert s({"task": "mmstar", "gold": "B"}, "The answer is (B).")[0]
    assert s({"task": "mmstar", "gold": "B"}, "To find the area, multiply 3 by 4.\nThat gives 12, option A is 10.\n\nThe answer is B.")[0]
    assert s({"task": "mmstar", "gold": "C"}, "Option A fails here, option B too.\n\\boxed{C}")[0]
    assert s({"task": "mmstar", "gold": "D"}, "Checking each option in turn.\n**D**")[0]
    assert s({"task": "mmstar", "gold": "B"}, "To find the perimeter of a rectangle,")[2] is None   # cut off: no answer
    assert s({"task": "realworld", "gold": "C"}, "C")[0] and not s({"task": "realworld", "gold": "C"}, "A")[0]
    assert s({"task": "realworld", "gold": "3"}, "3 cars")[0]
    assert s({"task": "chartqa", "gold": ["14"]}, "14.5")[0] and not s({"task": "chartqa", "gold": ["14"]}, "15")[0]
    assert s({"task": "chartqa", "gold": ["Yes"]}, "yes")[0]
    ok, part, got = s({"task": "docvqa", "gold": ["$70,000"]}, "Answer: $70,000")
    assert ok and part == 1.0 and got == "$70,000"
    ok, part, _ = s({"task": "docvqa", "gold": ["pybv0228"]}, "pybvO228")
    assert not ok and 0.85 < part < 1.0                          # one OCR slip: partial credit only


def test_receipt_fields_compare_digits_only():
    gold = {"total_price": "60.000", "tax_price": "5,455"}
    ok, part, _ = vqa.score({"task": "receipt", "gold": gold}, '```json\n{"total_price": "60,000", "tax_price": "5.455"}\n```')
    assert ok and part == 1.0
    ok, part, _ = vqa.score({"task": "receipt", "gold": gold}, '{"total_price": "60000", "tax_price": null}')
    assert not ok and part == 0.5
    assert bench.score({"task": "receipt", "gold": gold}, "no json here")[:2] == (False, 0.0)


def test_anls_and_relaxed_accuracy():
    assert vqa.anls("0.28", ["0.28"]) == 1.0 and vqa.anls("totally different", ["0.28"]) == 0.0
    assert vqa.relaxed("95", "100") and not vqa.relaxed("94", "100") and vqa.relaxed("0", "0")


@pytest.mark.parametrize("task", vqa.ORDER)
def test_items_are_a_stable_prefix_with_the_image_sent_once(task):
    try:
        a, b = vqa.TASKS[task](3), vqa.TASKS[task](5)
    except FileNotFoundError:
        pytest.skip("dataset not downloaded")
    assert [x["id"] for x in a] == [x["id"] for x in b][:3]
    it = a[0]
    parts = it["messages"][0]["content"]
    assert parts[0]["image_url"]["url"] == vqa.PLACEHOLDER and parts[1]["type"] == "text"
    assert len(it["media"]) == 1 and len(it["media"][0]) > 1000 and it["task"] == task and it["max_tokens"] > 0
    import base64
    assert all(base64.b64decode(x["media"][0][:16])[:4] != b"RIFF" for x in b)   # llama.cpp cannot read WebP


class FakeNode(bench.Node):
    def __init__(self):
        super().__init__("http://fake")
        self.posts = []

    def post(self, path, js):
        self.posts.append((path, js))
        if path == "/template":
            return {"prompt": "<m> " + js["messages"][0]["content"][-1]["text"] if isinstance(js["messages"][0]["content"], list)
                    else js["messages"][0]["content"]}
        if path == "/generate":
            return {"text": "yes", "prompt_tokens": 300, "gen_tokens": 2, "stop_reason": "eos",
                    "timing": {"wall_s": 0.5, "ttft_s": 0.3, "decode_tok_s": 40.0}, "telemetry": {"energy_j": 1.0}}
        if path == "/episode/end":
            return {"telemetry": {"energy_dynamic_j": 10.0, "idle_w": 2.0}}
        return {"ok": True}


def test_images_ride_with_the_prompt_and_text_tasks_are_unchanged():
    node = FakeNode()
    items = [{"id": "p-1", "task": "pope", "gold": "yes", "max_tokens": 8, "media": ["QUJD"],
              "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": vqa.PLACEHOLDER}},
                                                        {"type": "text", "text": "Is there a cat? Answer yes or no."}]}]}]
    summ, per = bench.run_task(node, items, block_size=10)
    gens = [js for p, js in node.posts if p == "/generate"]
    assert gens[0]["multimodal_data"] == ["QUJD"] and summ["correct"] == 1 and per[0]["got"] == "yes"

    node = FakeNode()
    summ, per = bench.run_task(node, bench.items_tool(2), block_size=10)
    gens = [js for p, js in node.posts if p == "/generate"]
    assert len(gens) == 2 and all("multimodal_data" not in g for g in gens)
    assert set(gens[0]) == {"prompt", "max_tokens", "temperature", "seed", "ignore_eos", "episode", "agent", "role"}


def test_node_passes_images_to_the_completion_endpoint():
    node = pytest.importorskip("slmbench.node")
    assert node._backend_prompt(node.GenReq(prompt="hi")) == "hi"
    assert node._backend_prompt(node.GenReq(prompt="<m> hi", multimodal_data=["QUJD"])) == \
        {"prompt_string": "<m> hi", "multimodal_data": ["QUJD"]}


def test_text_task_list_stays_text_only():
    assert set(bench.TASKS) == {"gsm8k", "arc", "json", "tool"}
    assert set(bench.ALL_TASKS) == set(bench.TASKS) | set(vqa.ORDER) | set(bench.practical.TASKS)
    assert set(bench.practical.TASKS) == set(bench.practical.ORDER) | {"bfcl_fc"}  # the tool-calling task: chat entries only


def test_analysis_keeps_vision_runs_apart_from_text():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("analyze", Path(__file__).parents[1] / "campaign/analyze.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    assert list(an.VQA_HEAD) == vqa.ORDER
    ans = {}
    for t in vqa.ORDER:                     # one right, one wrong per task; docvqa and receipt get partial credit
        for k, (ok, part) in enumerate([(True, 1.0), (False, 0.5 if t in ("docvqa", "receipt") else 0.0)]):
            ans[f"{t}-{k}"] = {"task": t, "correct": ok, "partial": part, "energy_j": 10.0 * (k + 1), "prompt_tokens": 700,
                               "gen_tokens": 8 * k, "max_tokens": 8, "wall_s": 1.0}
    rec = {}
    an.vqa_tasks(rec, ans)
    assert rec["acc_docvqa"] == 0.5 and rec["score_docvqa"] == 0.75 and rec["score_pope"] == 0.5 and rec["trunc_count"] == 0.5
    assert rec["vqa_quality"] == pytest.approx((0.75 * 2 + 0.5 * 5) / 7) and rec["vqa_j_per_item"] == 15.0
    assert rec["ptok_item_count"] == 700 and "quality" not in rec
    del ans["count-1"], ans["count-0"]
    rec = {}
    an.vqa_tasks(rec, ans)                  # a task missing: per-task fields only, no suite score
    assert "score_pope" in rec and "vqa_quality" not in rec
