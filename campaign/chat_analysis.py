"""Summary fields for the chat entries (campaign/models.json tiers 51 and 52), called from campaign/analyze.py.

Entries of study "practical_fc" (ids "<id>-prac-fc") ran BFCL with the functions as chat-template tools, and entries of
study "practical_think" (ids "<id>-prac-t0", "-t256", "-t1024", gpt-oss "-low2" and "-medium", and the "-ab" path
control) ran the practical tasks through the node's /chat. Their records never carry `prac_quality`, so no table of
the practical wave reads them. Fields:

  fc_*      the tool-calling arm, and its paired comparison with the parent entry's strict BFCL answers on the same
            questions (ids "bfclfc-<x>" against "bfcl-<x>")
  think_*   the thinking arm. Each record's own scores, energy and token estimates, then a paired comparison with its
            baseline on the same device: a budget entry against its model's t0 entry, gpt-oss medium against low2
            (`think_base`), and t1024 also against t256 (`think_prev_*`). A t0 or low2 entry is also compared with the
            stored /generate run of its parent entry (`hist_*`): a historical agreement check, not a path measurement.
  ab_*      the path control: the same blocks through /chat and /generate in one sitting.

Quality is paired per item, with a bootstrap interval over items within each task. Energy is compared over the same
complete blocks (a block is one node energy episode), with the standard error across blocks. Task weights are equal
in both. Token counts of reasoning and answers are estimates (the runner's tokens.jsonl), used only where they add up
to the exact total; budget saturation is likewise an estimate, since the server does not report a forced closure.
"""
from __future__ import annotations

import json, math, random, statistics, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slmbench import practical  # noqa: E402

PRAC = practical.ORDER
FC_GROUPS = {"single": ("simple_python", "multiple", "live_simple", "live_multiple"),
             "parallel": ("parallel", "parallel_multiple"), "irrelevance": ("irrelevance", "live_irrelevance")}
TOKEN_TOL = 2        # |gen_tokens - raw_tokens - end_token| up to which a reply's token estimates are used
SATURATION_SLACK = 2  # reasoning tokens within this of the budget count as (estimated) saturation
BOOT = 2000


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def load_side(devices, name: str) -> dict:
    """(device, model) -> rows of logs/campaign/<device>/<name>, in file order."""
    out = defaultdict(list)
    for d in devices:
        for r in _jsonl(ROOT / "logs/campaign" / d / name):
            out[(d, r["model"])].append(r)
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


BLOCK = 10  # bench.run_task's block size: one node energy episode


def _block_of(rows: dict) -> dict:
    """id -> (task, block index). Rows from before the runner stored the block get it from their place in the
    task's run order, which is the order the answers were written in."""
    out, seen = {}, defaultdict(int)
    for i, a in rows.items():
        out[i] = (a["task"], a["block"] if "block" in a else seen[a["task"]] // BLOCK)
        seen[a["task"]] += 1
    return out


def paired(a_rows: dict, b_rows: dict, key=lambda i: i) -> dict:
    """Arm a against arm b (id -> answer row; key maps an a id to its b id) on the items both have.
      dq, dq_lo, dq_hi   mean over tasks of the mean per-item difference in partial credit, and its bootstrap 95%
                         interval (items resampled within each task)
      j_a, j_b           mean over tasks of J/item, over the blocks that are whole in both arms
      se_a, se_b         the standard error of those, from the spread of block J/item
    Energy needs the same blocks: an item's energy is its block's episode energy shared out equally."""
    ids = [i for i in a_rows if key(i) in b_rows]
    by_task = defaultdict(list)
    for i in ids:
        by_task[a_rows[i]["task"]].append(i)
    if not by_task:
        return {}
    d = {t: [a_rows[i]["partial"] - b_rows[key(i)]["partial"] for i in v] for t, v in by_task.items()}
    out = {"n": len(ids), "tasks": len(by_task), "dq": statistics.mean(statistics.mean(v) for v in d.values()),
           "q_a": statistics.mean(statistics.mean(a_rows[i]["partial"] for i in v) for v in by_task.values()),
           "q_b": statistics.mean(statistics.mean(b_rows[key(i)]["partial"] for i in v) for v in by_task.values())}
    rng = random.Random(0)
    boots = sorted(statistics.mean(statistics.mean(rng.choices(v, k=len(v))) for v in d.values()) for _ in range(BOOT))
    out["dq_lo"], out["dq_hi"] = boots[int(0.025 * BOOT)], boots[int(0.975 * BOOT) - 1]
    blk_a, blk_b = _block_of(a_rows), _block_of(b_rows)
    size_a, size_b = defaultdict(int), defaultdict(int)
    for v in blk_a.values():
        size_a[v] += 1
    for v in blk_b.values():
        size_b[v] += 1
    in_block = defaultdict(list)
    for i in ids:
        in_block[blk_a[i]].append(i)
    j = {"a": defaultdict(list), "b": defaultdict(list)}
    for (t, blk), members in in_block.items():  # a block counts when it is whole, and the same block, in both arms
        other = {blk_b[key(i)] for i in members}
        if len(members) == size_a[(t, blk)] and len(other) == 1 and size_b[next(iter(other))] == len(members):
            j["a"][t].append((sum(a_rows[i]["energy_j"] for i in members), len(members)))
            j["b"][t].append((sum(b_rows[key(i)]["energy_j"] for i in members), len(members)))
    if j["a"] and set(j["a"]) == set(by_task):
        for arm in ("a", "b"):
            per_task = [sum(e for e, _ in v) / sum(n for _, n in v) for v in j[arm].values()]
            out[f"j_{arm}"] = statistics.mean(per_task)
            # variance of a task's J/item from its blocks, then of the mean over tasks
            var = [statistics.variance([e / n for e, n in v]) / len(v) if len(v) > 1 else 0.0 for v in j[arm].values()]
            out[f"se_{arm}"] = math.sqrt(sum(var)) / len(var)
        out["blocks"] = sum(len(v) for v in j["a"].values())
    return out


def _put(rec, prefix, p, base_name=None):
    """A paired() result into record fields: the difference in quality and energy, and quality per extra kJ (left
    out when the energy difference is within twice its standard error)."""
    if not p:
        return
    if base_name:
        rec[f"{prefix}_base"] = base_name
    rec.update({f"{prefix}_n": p["n"], f"{prefix}_dq": p["dq"], f"{prefix}_dq_lo": p["dq_lo"], f"{prefix}_dq_hi": p["dq_hi"],
                f"{prefix}_q_base": p["q_b"]})
    if "j_a" in p:
        dj = p["j_a"] - p["j_b"]
        se = math.sqrt(p["se_a"] ** 2 + p["se_b"] ** 2)
        rec.update({f"{prefix}_j": p["j_a"], f"{prefix}_j_base": p["j_b"], f"{prefix}_j_ratio": p["j_a"] / p["j_b"] if p["j_b"] else None,
                    f"{prefix}_dj": dj, f"{prefix}_dj_se": se,
                    f"{prefix}_dq_per_kj": p["dq"] / dj * 1000 if abs(dj) > 2 * se and dj else None})


# ------------------------------------------------------------------------------------------- one record

def fc_fields(rec: dict, answers: dict, probes: list[dict]) -> None:
    items = [a for a in answers.values() if a["task"] == "bfcl_fc"]
    if not items:
        return
    gold = _gold()
    n = len(items)
    rec["fc_n"] = n
    rec["fc_score"] = sum(a["partial"] for a in items) / n
    rec["fc_j_item"] = sum(a["energy_j"] for a in items) / n
    rec["fc_ptok_item"] = sum(a["prompt_tokens"] or 0 for a in items) / n
    rec["fc_tok_item"] = sum(a["gen_tokens"] or 0 for a in items) / n
    rec["fc_trunc"] = sum((a["gen_tokens"] or 0) >= a["max_tokens"] for a in items) / n
    recs = [(a, practical.chat_record(a["text"]) or {}) for a in items]
    rec["fc_call_rate"] = sum(bool(r.get("tool_calls")) for _, r in recs) / n
    rec["fc_unparsed"] = sum(practical.fc_unparsed(gold[a["id"]], a["text"]) for a in items if a["id"] in gold) / n
    for g, cats in FC_GROUPS.items():
        sub = [a for a in items if a["id"] in gold and gold[a["id"]]["gold"]["category"] in cats]
        rec[f"fc_score_{g}"] = sum(a["partial"] for a in sub) / len(sub) if sub else None
    if probes:  # the last probe of the entry on this device
        p = probes[-1]
        s, par, caps = p.get("single") or {}, p.get("parallel") or {}, p.get("caps") or {}
        fmt = s.get("chat_format") or par.get("chat_format")
        rec["fc_chat_format"] = fmt
        rec["fc_grammar"] = bool(s.get("grammar_chars")) if s else None
        rec["fc_tool_in_prompt"] = s.get("tool_in_prompt")
        # native: the model's template renders the tools and the server has a parser for its call syntax
        rec["fc_class"] = ("unsupported" if p.get("excluded") else "tools not rendered" if s and s.get("tool_in_prompt") is False
                           else "content only" if fmt and "content" in fmt.lower()
                           else "generic fallback" if fmt and "generic" in fmt.lower() else "native" if caps.get("supports_tools") else "generic fallback")
        if rec["fc_class"] in ("unsupported", "tools not rendered"):
            # the model never saw the tool list: its replies say nothing about its tool calling
            rec["fc_excluded"] = p.get("excluded") or "the chat template does not render the tools"
        # parallel calls from the run itself, not from the one probe request
        multi = sum(len(r.get("tool_calls") or []) >= 2 for _, r in recs)
        rec["fc_multi_call_rate"] = multi / n
        rec["fc_parallel"] = ("shown" if multi else "single call only" if caps.get("supports_parallel_tool_calls") is False
                              or rec["fc_call_rate"] > 0 else "no calls")

def think_fields(rec: dict, answers: dict, tokens: list[dict]) -> None:
    budget = rec.get("think_budget")
    tok = {t["id"]: t for t in tokens}  # later rows win
    walls = []
    for task in PRAC:
        items = [a for a in answers.values() if a["task"] == task]
        if not items:
            continue
        n = len(items)
        rec[f"think_n_{task}"] = n
        rec[f"think_score_{task}"] = sum(a["partial"] for a in items) / n
        rec[f"think_acc_{task}"] = sum(a["correct"] for a in items) / n
        rec[f"think_j_item_{task}"] = sum(a["energy_j"] for a in items) / n
        rec[f"think_tok_item_{task}"] = sum(a["gen_tokens"] or 0 for a in items) / n
        rec[f"think_ptok_item_{task}"] = sum(a["prompt_tokens"] or 0 for a in items) / n
        rec[f"think_trunc_{task}"] = sum((a["gen_tokens"] or 0) >= a["max_tokens"] for a in items) / n
        rec[f"think_valid_{task}"] = sum(practical.final_answer(practical.chat_record(a["text"]) or {}) is not None for a in items) / n
        walls.append(sum(a["wall_s"] for a in items) / n)
        ts = [tok[a["id"]] for a in items if a["id"] in tok]
        ok = [t for t in ts if abs(t["diff"]) <= TOKEN_TOL]
        rec[f"think_recon_{task}"] = len(ok) / n
        if ok:
            rec[f"think_rtok_item_{task}"] = statistics.mean(t["reasoning_tokens"] for t in ok)
            rec[f"think_atok_item_{task}"] = statistics.mean(t["answer_tokens"] for t in ok)
            rec[f"think_long_answer_{task}"] = sum(t["answer_tokens"] > t["answer_cap"] for t in ok if t.get("answer_cap")) / len(ok)
            if budget:
                rec[f"think_saturated_{task}"] = sum(t["reasoning_tokens"] >= budget - SATURATION_SLACK for t in ok) / len(ok)
        # sensitivity: the answer cut to the task's normal answer budget (only answers longer than it change)
        cut = {t["id"]: t["answer_cut"] for t in ts if t.get("answer_cut")}
        if ts:
            gold = _gold(executed=bool(cut))
            score = []
            for a in items:
                if a["id"] in cut and a["id"] in gold:
                    score.append(practical.score(gold[a["id"]], cut[a["id"]])[1])
                else:
                    score.append(a["partial"])
            rec[f"think_score_cut_{task}"] = sum(score) / n
    done = [t for t in PRAC if f"think_score_{t}" in rec]
    if len(done) == len(PRAC):
        rec["think_quality"] = statistics.mean(rec[f"think_score_{t}"] for t in PRAC)
        rec["think_j_per_item"] = statistics.mean(rec[f"think_j_item_{t}"] for t in PRAC)
        rec["think_wall_per_item"] = statistics.mean(walls)
        rec["think_valid"] = statistics.mean(rec[f"think_valid_{t}"] for t in PRAC)
        rec["think_tok_item"] = statistics.mean(rec[f"think_tok_item_{t}"] for t in PRAC)
        for k in ("score_cut", "recon", "rtok_item", "atok_item", "saturated", "long_answer"):
            if all(f"think_{k}_{t}" in rec for t in PRAC):
                rec[f"think_{k}" if k != "score_cut" else "think_quality_cut"] = statistics.mean(rec[f"think_{k}_{t}"] for t in PRAC)


def ab_fields(rec: dict, rows: list[dict]) -> None:
    """The path control of one "-ab" entry: per task, the share of items with the same visible answer on both
    paths, and J/item on each, over the same blocks."""
    latest = {}
    for r in rows:  # a rerun replaces the earlier rows of its item and path
        latest[(r["path"], r["id"])] = r
    by = {p: {i: r for (pp, i), r in latest.items() if pp == p} for p in ("chat", "generate")}
    for task in sorted({r["task"] for r in latest.values()}):
        c = {i: r for i, r in by["chat"].items() if r["task"] == task}
        g = {i: r for i, r in by["generate"].items() if r["task"] == task}
        ids = [i for i in c if i in g]
        if not ids:
            continue
        rec[f"ab_n_{task}"] = len(ids)
        rec[f"ab_same_{task}"] = sum(practical._visible(c[i]["text"]) == practical._visible(g[i]["text"]) for i in ids) / len(ids)
        rec[f"ab_same_score_{task}"] = sum(c[i]["partial"] == g[i]["partial"] for i in ids) / len(ids)
        p = paired(c, g)
        if "j_a" in p:
            rec.update({f"ab_j_chat_{task}": p["j_a"], f"ab_j_generate_{task}": p["j_b"], f"ab_j_ratio_{task}": p["j_a"] / p["j_b"],
                        f"ab_j_se_{task}": math.sqrt(p["se_a"] ** 2 + p["se_b"] ** 2)})
        rec[f"ab_tok_ratio_{task}"] = (sum(c[i]["gen_tokens"] or 0 for i in ids) / max(1, sum(g[i]["gen_tokens"] or 0 for i in ids)))


_GOLD = {}


def _gold(executed: bool = False) -> dict:
    if executed not in _GOLD:
        _GOLD[executed] = practical.golds(executed=executed)
    return _GOLD[executed]


# ------------------------------------------------------------------------------------------- all records

def apply(recs: list[dict], ans: dict, devices) -> None:
    """Add the chat fields to the summary records (in place). ans: (device, model) -> id -> answer row."""
    chat = [r for r in recs if r.get("study") in ("practical_fc", "practical_think")]
    if not chat:
        return
    tokens, probes, ab = load_side(devices, "tokens.jsonl"), load_side(devices, "chat_probe.jsonl"), load_side(devices, "ab.jsonl")
    for rec in chat:
        key = (rec["device"], rec["model"])
        if rec["study"] == "practical_fc":
            fc_fields(rec, ans.get(key, {}), probes.get(key, []))
        elif key in ab:
            ab_fields(rec, ab[key])
        else:
            think_fields(rec, ans.get(key, {}), tokens.get(key, []))
        if probes.get(key) and probes[key][-1].get("budget"):
            rec["think_probe"] = {k: v for k, v in probes[key][-1]["budget"].items() if k != "raw_tail"}
    by = {(r["device"], r["model"]): r for r in recs}
    for rec in chat:
        dev, mid, parent = rec["device"], rec["model"], rec.get("parent")
        mine = ans.get((dev, mid), {})
        if not mine or not parent:
            continue
        stored = ans.get((dev, parent), {})
        if rec["study"] == "practical_fc":
            p = paired(mine, stored, key=lambda i: "bfcl-" + i.split("-", 1)[1])
            _put(rec, "fc_vs", p, parent)
            if p:
                ids = [i for i in mine if "bfcl-" + i.split("-", 1)[1] in stored]
                gold = _gold()
                rec["fc_strict_score"] = p["q_b"]
                anys = [practical.score_bfcl(gold[b], stored[b]["text"], any_syntax=True)[0]
                        for b in ("bfcl-" + i.split("-", 1)[1] for i in ids) if b in gold]
                rec["fc_strict_any_syntax"] = sum(anys) / len(anys) if anys else None
                for g, cats in FC_GROUPS.items():
                    sub = ["bfcl-" + i.split("-", 1)[1] for i in ids if i in gold and gold[i]["gold"]["category"] in cats]
                    rec[f"fc_strict_score_{g}"] = sum(stored[b]["partial"] for b in sub) / len(sub) if sub else None
            continue
        suffix = mid.rsplit("-", 1)[-1]
        if suffix in ("t0", "low2"):  # thinking off through /chat against the stored /generate run
            p = paired(mine, stored)
            _put(rec, "hist", p, parent)
            ids = [i for i in mine if i in stored]
            if ids:
                rec["hist_same_answer"] = sum(practical._visible(mine[i]["text"]) == practical._visible(stored[i]["text"]) for i in ids) / len(ids)
            continue
        base = parent + ("-low2" if suffix == "medium" else "-t0")
        _put(rec, "think_vs", paired(mine, ans.get((dev, base), {})), base)
        if suffix == "t1024" and (dev, parent + "-t256") in ans:
            _put(rec, "think_prev", paired(mine, ans[(dev, parent + "-t256")]), parent + "-t256")
        b = by.get((dev, base))
        if b and rec.get("think_quality") is not None and b.get("think_quality_cut") is not None and rec.get("think_quality_cut") is not None:
            rec["think_vs_dq_cut"] = rec["think_quality_cut"] - b["think_quality_cut"]
