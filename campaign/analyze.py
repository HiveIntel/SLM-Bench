"""Summarise the campaign: one record per (device, model), plus a cost-model check.

    python campaign/analyze.py                 # writes results/campaign/summary.{csv,json}, prints tables

Cost model (per device and model) is fitted on the four cost workloads only:
    E(P, G) = a*P + b*G + c*P*G       P = prompt tokens, G = generated tokens
and then used to predict the measured energy of each quality task from its
token counts. The prediction error says how far a token-count model can be
trusted.

Vision entries (study "vqa", run on the slmbench.vqa tasks) get their own fields: score_<task> is the task's
standard metric (ANLS for docvqa, share of fields for receipt, accuracy elsewhere), vqa_quality their mean,
vqa_j_per_item the mean energy per item, ptok_item_<task> the prompt tokens per item (mostly image tokens).
They get no `quality`, so every text table and ranking leaves them out.

Practical entries (study "practical", ids "<text id>-prac", on the slmbench.practical tasks) likewise: score_<task>
is the mean partial credit (BFCL, Spider and MBPP+ are right or wrong; IFEval the share of instructions followed;
HotpotQA F1, or the abstention where the answer was removed; receipt text the share of fields), prac_quality their
mean, prac_j_per_item the mean energy per item, text_quality the same model's four-task quality on that device.
BFCL, IFEval, HotpotQA and receipt text are rescored from the stored answers; Spider and MBPP+ keep the runner's
verdict unless `python -m slmbench.practical rescore` wrote answers_rescored.jsonl next to answers.jsonl.
"""
import csv, json, math, statistics, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slmbench.vqa import ORDER as VQA  # noqa: E402
from slmbench.practical import ORDER as PRAC  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat_analysis  # noqa: E402

CHAT_STUDIES = ("practical_fc", "practical_think")  # tiers 51 and 52: fc_*, think_* and ab_* fields, never prac_quality

OUT = ROOT / "results/campaign"
TASKS = ["arc", "json", "tool", "gsm8k"]
DEVICES = ("spark", "jetson", "igx", "orin-nx-lab", "agx-orin", "thor")
HYBRID = {"lfm2", "lfm2moe", "lfm3", "falcon-h1", "granitehybrid", "nemotron_h", "nemotron_h_moe", "qwen35", "qwen35moe", "inkling2_loop"}


def load():
    rows = []
    for d in DEVICES:
        p = ROOT / "logs/campaign" / d / "results.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


def answers(rescore=True):
    """(device, model) -> id -> answer row; later runs win. Rescored with the current scorers."""
    from slmbench import bench, practical, vqa
    gold = {}
    if rescore:
        for t, f in bench.TASKS.items():
            for it in f(2000 if t in ("gsm8k", "arc") else 200):
                gold[it["id"]] = it
        gold.update(vqa.golds())  # without images; tasks whose data is missing keep the runner's scores
        gold.update(practical.golds())  # not the executed ones (Spider, MBPP+): see the module docstring
    out = defaultdict(dict)
    for d in DEVICES:
        p = ROOT / "logs/campaign" / d / "answers.jsonl"
        if p.exists():
            fixed = {}
            q = p.with_name("answers_rescored.jsonl")
            if rescore and q.exists():
                fixed = {(x["model"], x["id"]): x for x in map(json.loads, q.read_text().splitlines()) if x}
            for l in p.read_text().splitlines():
                r = json.loads(l)
                if r["id"] in gold:
                    ok, frac, _ = bench.score(gold[r["id"]], r["text"])
                    r["correct"], r["partial"] = bool(ok), frac
                elif (r["model"], r["id"]) in fixed:
                    x = fixed[(r["model"], r["id"])]
                    r["correct"], r["partial"], r["got"] = x["correct"], x["partial"], x["got"]
                out[(d, r["model"])][r["id"]] = r
    return out


def lstsq3(X, y):
    """Least squares for 3 unknowns via normal equations (no numpy dependency)."""
    A = [[sum(x[i] * x[j] for x in X) for j in range(3)] for i in range(3)]
    b = [sum(x[i] * yy for x, yy in zip(X, y)) for i in range(3)]
    # Gaussian elimination
    M = [A[i] + [b[i]] for i in range(3)]
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        if abs(M[i][i]) < 1e-18:
            return None
        for r in range(3):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [a - f * c for a, c in zip(M[r], M[i])]
    return [M[i][3] / M[i][i] for i in range(3)]


def summarise():
    rows = load()
    ans = answers()
    recs = {}
    for r in rows:
        key = (r["device"], r["model"])
        rec = recs.setdefault(key, {"device": r["device"], "model": r["model"]})
        for k in ("repo", "arch", "params_b", "active_b", "size_gb", "created", "tier", "variant_of", "quant", "rep", "base_model", "study", "power_mode", "power_mode_seen", "gpu_max_freq_hz", "local", "parent", "chat", "think_budget"):
            if r.get(k) is not None:
                rec[k] = r[k]
        if r["kind"] == "meta":
            rec["status"] = r.get("status")
            for k in ("footprint_mb", "load_time_s", "idle_w", "think", "model_wall_s", "error", "n_ctx", "server_args"):
                if k in r:
                    rec[k] = r[k]
        elif r["kind"] == "cost":
            rec.setdefault("_cost", {})[r["workload"]] = r
        elif r["kind"] == "task":
            rec.setdefault("_task", {})[r["task"]] = r
    out = []
    for (dev, mid), rec in recs.items():
        c, t = rec.pop("_cost", {}), rec.pop("_task", {})
        rec["hybrid"] = rec.get("arch") in HYBRID
        if "decode" in c:
            d = c["decode"]
            rec["decode_tok_s"] = d["decode_tok_s"]
            rec["j_per_gen_token"] = d["energy_j"] / d["gen_tokens"]
            rec["avg_w_decode"] = d["avg_w"]
        if "prefill4k" in c:
            p = c["prefill4k"]
            rec["prefill_tok_s_4k"] = p["prefill_tok_s"]
            rec["mj_per_prompt_token"] = 1000 * p["energy_j"] / p["prompt_tokens"]
        if "ctx4k" in c and "decode" in c and c["decode"]["decode_tok_s"]:
            rec["decode_tok_s_4k"] = c["ctx4k"]["decode_tok_s"]
            rec["decode_slowdown_4k"] = c["ctx4k"]["decode_tok_s"] / c["decode"]["decode_tok_s"]
        if c:
            rec["energy_spread_max_j"] = max(x["energy_spread_j"] for x in c.values())
        # cost-model fit on workloads, checked on tasks
        if len(c) >= 3:
            X = [(w["prompt_tokens"], w["gen_tokens"], w["prompt_tokens"] * w["gen_tokens"]) for w in c.values()]
            y = [w["energy_j"] for w in c.values()]
            coef = lstsq3(X, y)
            if coef:
                rec["cm_a_mj_per_p"], rec["cm_b_j_per_g"], rec["cm_c_uj_per_pg"] = coef[0] * 1e3, coef[1], coef[2] * 1e6
                errs, verrs, perrs = [], [], []
                for task in TASKS + VQA + PRAC:  # on vision tasks: does an image token cost what a text token costs?
                    if task in t:
                        items = [a for a in ans.get((dev, mid), {}).values() if a["task"] == task]
                        if items:
                            pred = sum(coef[0] * (a["prompt_tokens"] or 0) + coef[1] * (a["gen_tokens"] or 0) + coef[2] * (a["prompt_tokens"] or 0) * (a["gen_tokens"] or 0) for a in items)
                            meas = sum(a["energy_j"] for a in items)
                            rec[f"cm_err_{task}"] = (pred - meas) / meas if meas else None
                            (errs if task in TASKS else verrs if task in VQA else perrs).append(abs(rec[f"cm_err_{task}"]))
                if errs:
                    rec["cm_abs_err_mean"] = statistics.mean(errs)
                if verrs:
                    rec["cm_abs_err_mean_vqa"] = statistics.mean(verrs)
                if perrs:
                    rec["cm_abs_err_mean_prac"] = statistics.mean(perrs)
        # task metrics from the (rescored) answers, falling back to the runner's task rows
        for task in TASKS:
            items = [a for a in ans.get((dev, mid), {}).values() if a["task"] == task]
            if items:
                corr = sum(a["correct"] for a in items)
                e = sum(a["energy_j"] for a in items)
                t[task] = {**t.get(task, {}), "n": len(items), "accuracy": corr / len(items), "j_per_item": e / len(items),
                           "j_per_correct": e / corr if corr else None, "gen_tokens": sum(a["gen_tokens"] or 0 for a in items),
                           "wall_s": sum(a["wall_s"] for a in items), "truncated": t.get(task, {}).get("truncated", 0)}
        accs = []
        for task in TASKS:
            if task in t:
                x = t[task]
                rec[f"acc_{task}"] = x["accuracy"]
                rec[f"n_{task}"] = x["n"]
                rec[f"j_item_{task}"] = x["j_per_item"]
                rec[f"j_correct_{task}"] = x["j_per_correct"]
                rec[f"tok_item_{task}"] = x["gen_tokens"] / x["n"]
                rec[f"trunc_{task}"] = x["truncated"]
                accs.append(x["accuracy"])
        # truncation from token counts (rows before 1 Dec 13:40 have no stop reason or max_tokens)
        base_max = {"gsm8k": 640, "arc": 16, "json": 96, "tool": 96}
        for task in TASKS:
            items = [a for a in ans.get((dev, mid), {}).values() if a["task"] == task]
            if items:
                def cap(a):
                    if a.get("max_tokens"):
                        return a["max_tokens"]
                    m = base_max[task]
                    return min(2048, max(1024, int(m * 3.2))) if rec.get("think") else m
                rec[f"trunc_{task}"] = sum((a["gen_tokens"] or 0) >= cap(a) for a in items) / len(items)
        if len(accs) == len(TASKS):
            rec["quality"] = statistics.mean(accs)
            rec["suite_j_per_item"] = statistics.mean(rec[f"j_item_{k}"] for k in TASKS)
            rec["suite_wall_per_item"] = statistics.mean(t[k]["wall_s"] / t[k]["n"] for k in TASKS)
            rec["quality_per_kj"] = rec["quality"] / rec["suite_j_per_item"] * 1000
        vqa_tasks(rec, ans.get((dev, mid), {}))
        if rec.get("study") not in CHAT_STUDIES:  # those ran through /chat: their fields are chat_analysis's
            practical_tasks(rec, ans.get((dev, mid), {}))
        out.append(rec)
    # practical runs next to the same model's four-task run on that device
    byid = {(r["device"], r["model"]): r for r in out}
    for rec in out:
        if rec.get("prac_quality") is not None and rec.get("variant_of"):
            base = byid.get((rec["device"], rec["variant_of"]), {})
            rec["text_quality"], rec["text_j_per_item"] = base.get("quality"), base.get("suite_j_per_item")
    chat_analysis.apply(out, ans, DEVICES)
    # edge vs Spark agreement on shared items
    for rec in out:
        if rec["device"] == "spark":
            continue
        sp, je = ans.get(("spark", rec["model"]), {}), ans.get((rec["device"], rec["model"]), {})
        shared = [i for i in je if i in sp]
        if shared:
            rec["agree_with_spark"] = sum(je[i]["correct"] == sp[i]["correct"] for i in shared) / len(shared)
            rec["same_text_as_spark"] = sum(je[i]["text"] == sp[i]["text"] for i in shared) / len(shared)
    return out


def vqa_tasks(rec, answers):
    """Vision-task fields from a run's answers; acc_<task> is the strict share fully right, score_<task> the standard metric."""
    walls = []
    for task in VQA:
        items = [a for a in answers.values() if a["task"] == task]
        if not items:
            continue
        n, corr, e = len(items), sum(a["correct"] for a in items), sum(a["energy_j"] for a in items)
        rec[f"acc_{task}"] = corr / n
        rec[f"score_{task}"] = statistics.mean(float(a["correct"]) if a.get("partial") is None else a["partial"] for a in items)
        rec[f"n_{task}"] = n
        rec[f"j_item_{task}"] = e / n
        rec[f"j_correct_{task}"] = e / corr if corr else None
        rec[f"tok_item_{task}"] = sum(a["gen_tokens"] or 0 for a in items) / n
        rec[f"ptok_item_{task}"] = sum(a["prompt_tokens"] or 0 for a in items) / n
        rec[f"trunc_{task}"] = sum(bool(a.get("max_tokens")) and (a["gen_tokens"] or 0) >= a["max_tokens"] for a in items) / n
        walls.append(sum(a["wall_s"] for a in items) / n)
    if len(walls) == len(VQA):
        rec["vqa_quality"] = statistics.mean(rec[f"score_{k}"] for k in VQA)
        rec["vqa_j_per_item"] = statistics.mean(rec[f"j_item_{k}"] for k in VQA)
        rec["vqa_wall_per_item"] = statistics.mean(walls)
        rec["vqa_quality_per_kj"] = rec["vqa_quality"] / rec["vqa_j_per_item"] * 1000


def practical_tasks(rec, answers):
    """Practical-task fields from a run's answers, as vqa_tasks; plus BFCL split into calls and no-call items,
    HotpotQA's abstention on items with and without the answer, and IFEval's loose prompt-level accuracy."""
    from slmbench import practical
    walls = []
    for task in PRAC:
        items = [a for a in answers.values() if a["task"] == task]
        if not items:
            continue
        n, corr, e = len(items), sum(a["correct"] for a in items), sum(a["energy_j"] for a in items)
        rec[f"acc_{task}"] = corr / n
        rec[f"score_{task}"] = statistics.mean(float(a["correct"]) if a.get("partial") is None else a["partial"] for a in items)
        rec[f"n_{task}"] = n
        rec[f"j_item_{task}"] = e / n
        rec[f"j_correct_{task}"] = e / corr if corr else None
        rec[f"tok_item_{task}"] = sum(a["gen_tokens"] or 0 for a in items) / n
        rec[f"ptok_item_{task}"] = sum(a["prompt_tokens"] or 0 for a in items) / n
        rec[f"trunc_{task}"] = sum(bool(a.get("max_tokens")) and (a["gen_tokens"] or 0) >= a["max_tokens"] for a in items) / n
        rec[f"wall_item_{task}"] = sum(a["wall_s"] for a in items) / n
        walls.append(rec[f"wall_item_{task}"])
        if task == "bfcl":
            none = [a for a in items if "irrelevance" in a["id"]]
            calls = [a for a in items if "irrelevance" not in a["id"]]
            rec["bfcl_calls"] = sum(a["correct"] for a in calls) / len(calls) if calls else None
            rec["bfcl_no_call"] = sum(a["correct"] for a in none) / len(none) if none else None
            g = _prac_gold()       # the same answers with any standard call syntax accepted (practical.bfcl_decode_any)
            anys = [practical.score_bfcl(g[a["id"]], a["text"], any_syntax=True)[0] for a in items if a["id"] in g]
            rec["bfcl_any_syntax"] = sum(anys) / len(anys) if anys else None
        if task == "hotpot":
            g = _prac_gold()
            ans_ = [a for a in items if g.get(a["id"], {}).get("gold", {}).get("answerable")]
            una = [a for a in items if a["id"] in g and not g[a["id"]]["gold"]["answerable"]]
            rec["hotpot_f1"] = statistics.mean(a["partial"] for a in ans_) if ans_ else None
            rec["hotpot_false_abstain"] = sum(practical.abstains(str(a.get("got") or "")) for a in ans_) / len(ans_) if ans_ else None
            rec["hotpot_abstain"] = sum(a["correct"] for a in una) / len(una) if una else None
        if task == "ifeval":
            g = _prac_gold()
            loose = [all(practical.ifeval_check(g[a["id"]]["gold"], practical._visible(a["text"]))[1]) for a in items if a["id"] in g]
            rec["ifeval_loose"] = sum(loose) / len(loose) if loose else None
    if len(walls) == len(PRAC):
        rec["prac_quality"] = statistics.mean(rec[f"score_{k}"] for k in PRAC)
        rec["prac_j_per_item"] = statistics.mean(rec[f"j_item_{k}"] for k in PRAC)
        rec["prac_wall_per_item"] = statistics.mean(walls)
        rec["prac_quality_per_kj"] = rec["prac_quality"] / rec["prac_j_per_item"] * 1000


_PG = None


def _prac_gold():
    global _PG
    if _PG is None:
        from slmbench import practical
        _PG = practical.golds()
    return _PG


def runs(rows):
    """(device, model) -> completed runs in order, each {"cost": {workload: row}, "meta": row}."""
    out, cur = defaultdict(list), {}
    for r in rows:
        key = (r["device"], r["model"])
        if r["kind"] == "cost":
            cur.setdefault(key, {})[r["workload"]] = r
        elif r["kind"] == "meta" and r.get("status") == "done":
            out[key].append({"cost": cur.pop(key, {}), "meta": r})
    return out


WL = ("decode", "ctx1k", "ctx4k", "prefill4k")


def repeat_check(rows, recs):
    """Run-to-run energy change per cost workload: models run twice on a device (requeues, -rep2 entries)."""
    rs, byid = runs(rows), {(r["device"], r["model"]): r for r in recs}
    pairs = []
    for (dev, mid), rl in rs.items():
        if len(rl) >= 2 and rl[0]["cost"] and rl[-1]["cost"]:
            a, b = rl[0], rl[-1]
            why = "requeue" + (", cache-ram 8 GiB -> 0" if "server_args" not in a["meta"] and "server_args" in b["meta"] else "")
            pairs.append((dev, mid, why, a["cost"], b["cost"], mid))
        src, _, n = mid.rpartition("-rep")
        if src and n.isdigit() and rl and (dev, src) in rs:
            pairs.append((dev, src, f"repeat (-rep{n})", rs[(dev, src)][-1]["cost"], rl[-1]["cost"], mid))
    out = []
    for dev, mid, why, a, b, rid in pairs:
        d = {w: (b[w]["energy_j"] - a[w]["energy_j"]) / a[w]["energy_j"] for w in WL if w in a and w in b and a[w]["energy_j"]}
        t = {w: (b[w]["decode_tok_s"] - a[w]["decode_tok_s"]) / a[w]["decode_tok_s"] for w in ("decode",) if w in a and w in b and a[w]["decode_tok_s"]}
        rec = byid.get((dev, rid), {})
        base = byid.get((dev, mid), {})
        out.append({"device": dev, "model": mid, "why": why, **{f"dE_{w}": v for w, v in d.items()}, "d_decode_tok_s": t.get("decode"),
                    "d_quality": (rec.get("quality") - base.get("quality")) if why.startswith("repeat") and rec.get("quality") is not None and base.get("quality") is not None else None})
    return out


def ladders(recs):
    """base model -> its quantisation variants (first-pass Q4_K_M entry included), per device."""
    out = defaultdict(list)
    for r in recs:
        if r.get("quality") is None or r.get("rep") or r.get("study") == "power":
            continue
        base = r.get("variant_of") or r["model"]
        out[(r["device"], base)].append(r)
    return {k: sorted(v, key=lambda r: r.get("size_gb") or 0) for k, v in out.items() if len(v) > 1}


def pareto(recs, x, y):
    """Points not dominated: lower x and higher y are better."""
    pts = sorted((r for r in recs if r.get(x) is not None and r.get(y) is not None), key=lambda r: (r[x], -r[y]))
    front, best = [], -1
    for r in pts:
        if r[y] > best:
            front.append(r)
            best = r[y]
    return front


VQA_HEAD = {"docvqa": "DocVQA ANLS", "chartqa": "ChartQA", "receipt": "Receipt fields", "realworld": "RealWorldQA",
            "pope": "POPE", "mmstar": "MMStar", "count": "Count"}


def main():
    recs = summarise()
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in recs for k in r})
    first = ["device", "model", "status", "arch", "params_b", "active_b", "size_gb", "created", "quality"]
    keys = first + [k for k in keys if k not in first]
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in sorted(recs, key=lambda r: (r["device"], -(r.get("quality") or 0))):
            w.writerow(r)
    json.dump(recs, open(OUT / "summary.json", "w"), indent=1)
    for dev in DEVICES:
        rs = [r for r in recs if r["device"] == dev and r.get("quality") is not None]
        if not rs:
            continue
        print(f"\n## {dev}: {len(rs)} models complete")
        print("| Model | Arch | Params B | Quality | ARC | JSON | Tool | GSM8K | Decode tok/s | J/token | J/item | Footprint GB | CM err |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(rs, key=lambda r: -r["quality"]):
            fp = (r.get("footprint_mb") or 0) / 1000  # Jetson: unified memory + page cache make this unreliable
            print(f"| {r['model']} | {r.get('arch')} | {r.get('params_b')} | {r['quality']:.2f} | {r['acc_arc']:.2f} | {r['acc_json']:.2f} | {r['acc_tool']:.2f} | {r['acc_gsm8k']:.2f} | "
                  f"{r.get('decode_tok_s', 0):.0f} | {r.get('j_per_gen_token', 0):.3f} | {r['suite_j_per_item']:.2f} | {fp:.1f} | {100 * (r.get('cm_abs_err_mean') or 0):.0f}% |")
        front = pareto([r for r in rs if r.get("study") != "power"], "suite_j_per_item", "quality")  # default power mode only
        print("\nPareto front (energy per item vs quality): " + ", ".join(f"{r['model']} ({r['suite_j_per_item']:.1f} J, {r['quality']:.2f})" for r in front))
    for dev in DEVICES:
        rs = [r for r in recs if r["device"] == dev and r.get("vqa_quality") is not None]
        if not rs:
            continue
        print(f"\n## {dev}: {len(rs)} vision models complete")
        print("| Model | Params B | VQA | " + " | ".join(VQA_HEAD[t] for t in VQA) + " | Prompt tok/item | J/item | CM err |")
        print("|---|---|---|" + "---|" * len(VQA) + "---|---|---|")
        for r in sorted(rs, key=lambda r: -r["vqa_quality"]):
            ptok = statistics.mean(r[f"ptok_item_{t}"] for t in VQA)
            print(f"| {r['model']} | {r.get('params_b')} | {r['vqa_quality']:.2f} | " + " | ".join(f"{r[f'score_{t}']:.2f}" for t in VQA)
                  + f" | {ptok:.0f} | {r['vqa_j_per_item']:.1f} | {100 * (r.get('cm_abs_err_mean_vqa') or 0):.0f}% |")
        front = pareto(rs, "vqa_j_per_item", "vqa_quality")
        print("\nPareto front (energy per item vs VQA score): " + ", ".join(f"{r['model']} ({r['vqa_j_per_item']:.1f} J, {r['vqa_quality']:.2f})" for r in front))
    lad = ladders(recs)
    if lad:
        print("\n## Quantisation ladders")
        print("| Device | Base model | Quant | GB | Quality | ARC | GSM8K | Decode tok/s | J/token | J/item |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for (dev, base), vs in sorted(lad.items()):
            for r in vs:
                q = r.get("quant") or "Q4_K_M"
                print(f"| {dev} | {base} | {q} | {r.get('size_gb')} | {r['quality']:.2f} | {r['acc_arc']:.2f} | {r['acc_gsm8k']:.2f} | "
                      f"{r.get('decode_tok_s', 0):.0f} | {r.get('j_per_gen_token', 0):.3f} | {r['suite_j_per_item']:.1f} |")
    rep = repeat_check(load(), recs)
    if rep:
        json.dump(rep, open(OUT / "repeats.json", "w"), indent=1)
        print("\n## Run-to-run energy change (second run vs first)")
        print("| Device | Model | Why | decode | ctx1k | ctx4k | prefill4k | decode tok/s | quality |")
        print("|---|---|---|---|---|---|---|---|---|")
        pc = lambda v: "-" if v is None else f"{100 * v:+.1f}%"
        for r in sorted(rep, key=lambda r: (r["device"], r["model"])):
            print(f"| {r['device']} | {r['model']} | {r['why']} | " + " | ".join(pc(r.get(f"dE_{w}")) for w in WL)
                  + f" | {pc(r.get('d_decode_tok_s'))} | {'-' if r['d_quality'] is None else format(r['d_quality'], '+.3f')} |")
    failed = [r for r in recs if r.get("status") in ("failed", "load_failed")]
    if failed:
        print("\nFailed: " + "; ".join(f"{r['device']}/{r['model']}: {str(r.get('error', ''))[:80]}" for r in failed))


if __name__ == "__main__":
    main()
