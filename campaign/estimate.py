"""Estimates before a run: what a campaign entry needs in memory, how fast it decodes and how long its run takes.

The memory and speed formulas are llmfit's (github.com/AlexsJones/llmfit, MIT, docs/how-it-works.md), with their
constants fitted to this campaign's own runs instead of llmfit's defaults:

  memory   weights + KV cache + overhead. The KV cache is exact from the GGUF header: per layer,
           (key_length + value_length) x head_count_kv x cells x 2 bytes (f16), where the cells are the per-slot
           context times the number of parallel slots. Hybrid models give head_count_kv per layer (0 on layers that
           are not attention), so those layers cost nothing. A sliding-window layer (Gemma 3, 3n and 4) keeps only
           its window plus one ubatch, as llama.cpp's llama-kv-cache-iswa.cpp sizes it, and Gemma's last layers
           share the cache of earlier ones.
  speed    decode is bound by memory bandwidth: tokens/s = K[board] / GB read per token. K is fitted per board from
           the campaign's dense models (llmfit: bandwidth x 0.55). A mixture-of-experts model reads its always-used
           weights plus the experts routed for the token: GB = size x (A + (1 - A) x active_b / params_b), A fitted.
  run time from the same entry's run on other boards, scaled by the usual ratio between the two boards; for an entry
           no board has run, from its estimated speed and what entries of its kind took on this board.

  .venv/bin/python campaign/estimate.py meta                 # read the GGUF headers the cache lacks (Hub, header only)
  .venv/bin/python campaign/estimate.py table --device igx   # the board's unrun entries: need, fit, speed, run time
  .venv/bin/python campaign/estimate.py table --device igx --only <id> ... [--free-mb 17800] [--slots 4]
  .venv/bin/python campaign/estimate.py check                # how the estimates do against the runs; slow runs

The runner (campaign.py) uses need_flat_mb for its memory guard, before the download as well as after it, and writes
need_est_mb next to it in each meta row. It never reads the Hub: an entry whose header is not cached has no estimate.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
META = HERE / "gguf_meta.json"
SUMMARY = ROOT / "results/edge/summary.json"      # the published runs
MAX_CTX = 8192                         # the campaign's context per slot (campaign.py)

# Published peak memory bandwidth, GB/s: only for the fallback where a board has too few runs to fit K, and to
# report K as llmfit's efficiency factor (K / bandwidth; llmfit's default is 0.55).
BANDWIDTH_GBPS = {"spark": 273.0, "thor": 273.0, "igx": 204.8, "agx-orin": 204.8, "jetson": 102.4, "orin-nx-lab": 102.4}
LLMFIT_EFFICIENCY = 0.55
MOE_FIXED = 0.13                       # A above, until fitted: the share of a sparse model's file read for every token
OVERHEAD_MB = 900.0                    # until fitted: llama-server's compute buffers and the CUDA context
OVERHEAD_VISION_MB = 1400.0            # the same with a vision projector's image encoder
MIN_RUNS = 8                           # fewer runs than this on a board: defaults instead of a fit
# Boards whose node sees the model's GPU memory as a drop in its own free memory. On the Orins the measured footprint
# is well below the model file's size, so it says nothing about the overhead.
FOOTPRINT_BOARDS = ("spark", "thor")


# ---------------------------------------------------------------- GGUF header
class _Reader:
    """Sequential reads from the start of a GGUF, local or on the Hub (HTTP range requests, growing as needed)."""
    FIRST, STEP, CAP = 256 << 10, 4 << 20, 64 << 20

    def __init__(self, src: str):
        self.src, self.buf, self.p = src, b"", 0

    def _more(self):
        a, n = len(self.buf), (self.STEP if self.buf else self.FIRST)
        if a >= self.CAP:
            raise ValueError("header longer than 64 MB")
        if self.src.startswith("http"):
            req = urllib.request.Request(self.src, headers={"Range": f"bytes={a}-{a + n - 1}", "User-Agent": "gguf-header"})
            got = urllib.request.urlopen(req, timeout=60).read()
        else:
            with open(self.src, "rb") as f:
                f.seek(a)
                got = f.read(n)
        if not got:
            raise EOFError("file ended inside the header")
        self.buf += got

    def rd(self, n: int) -> bytes:
        while self.p + n > len(self.buf):
            self._more()
        self.p += n
        return self.buf[self.p - n:self.p]

    def num(self, fmt: str):
        return struct.unpack("<" + fmt, self.rd(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.num("Q")
        if n > 1 << 24:
            raise ValueError("corrupt string length")
        return self.rd(n).decode("utf8", "replace")


_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_KEYS = ("block_count", "context_length", "embedding_length", "attention.head_count", "attention.head_count_kv",
         "attention.key_length", "attention.value_length", "attention.sliding_window",
         "attention.sliding_window_pattern", "attention.key_length_swa", "attention.value_length_swa",
         "attention.shared_kv_layers", "attention.recurrent_layers", "full_attention_interval", "nextn_predict_layers",
         "expert_count", "expert_used_count")
_SWA_PERIOD = {"gemma3": 6, "gemma3n": 5}   # llama.cpp's default pattern where the file has none: every n-th layer is full
# Hybrids whose file gives head_count_kv for every layer but keeps a KV cache on every n-th only (the rest are linear
# attention with a small fixed state): llama.cpp's default interval where the file has neither recurrent_layers nor
# full_attention_interval (src/models/qwen35.cpp and the others). Their MTP layers (nextn) are attention.
_ATTN_INTERVAL = {"qwen35": 4, "qwen35moe": 4, "qwen3next": 4}


def read_header(src: str) -> dict:
    """The architecture keys of a GGUF (a path or URL). Stops at the tokenizer, which llama.cpp writes after them."""
    r = _Reader(src)
    if r.rd(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    r.num("I")
    r.num("Q")
    n_kv, kv = r.num("Q"), {}
    if n_kv > 1 << 20:
        raise ValueError("corrupt key count")
    for _ in range(n_kv):
        key = r.string()
        if key.startswith("tokenizer.") and any(k.endswith(".block_count") for k in kv):
            break
        t = r.num("I")
        if t == 8:
            val = r.string()
        elif t == 9:
            et, n = r.num("I"), r.num("Q")
            if et == 8:
                for _ in range(n):
                    r.rd(r.num("Q"))
                val = None
            elif et in _SCALAR:
                raw = r.rd(struct.calcsize(_SCALAR[et]) * n)
                val = list(struct.unpack(f"<{n}{_SCALAR[et]}", raw)) if n <= 4096 else None
            else:
                raise ValueError(f"array of type {et}")
        elif t in _SCALAR:
            val = r.num(_SCALAR[t])
        else:
            raise ValueError(f"value type {t}")
        kv[key] = val
    arch = kv.get("general.architecture")
    out = {"arch": arch}
    for k in _KEYS:
        if kv.get(f"{arch}.{k}") is not None:
            out[k.replace("attention.", "")] = kv[f"{arch}.{k}"]
    return out


def _src(m: dict) -> tuple[str, str]:
    """(cache key, where to read) for an entry's first file."""
    if m.get("local"):
        return f"local:{m['local']}/{m['parts'][0]}", str(ROOT / m["local"] / m["parts"][0])
    return f"{m['repo']}/{m['parts'][0]}", f"https://huggingface.co/{m['repo']}/resolve/main/{m['parts'][0]}"


_cache = None


def cache() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(META.read_text()) if META.exists() else {}
    return _cache


def header(m: dict) -> dict | None:
    """The entry's cached header, or None. Never reads the Hub (the `meta` command fills the cache)."""
    h = cache().get(_src(m)[0])
    return h if h and "error" not in h else None


def fill_cache(models: list[dict], retry: bool = False) -> tuple[int, int]:
    """Read the headers the cache lacks. Returns (read, failed)."""
    c = cache()
    todo = {}
    for m in models:
        for e in (m, *([{**m, **m["draft"], "parts": [m["draft"]["file"]]}] if m.get("draft") else [])):
            k, src = _src(e)
            if k not in c or (retry and "error" in c[k]):
                todo[k] = src

    def one(item):
        k, src = item
        try:
            return k, read_header(src)
        except Exception as e:                      # gated repo, missing file, network
            return k, {"error": f"{type(e).__name__}: {e}"[:160]}

    with ThreadPoolExecutor(8) as pool:
        got = dict(pool.map(one, todo.items()))
    c.update(got)
    tmp = META.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(c.items())), indent=1) + "\n")
    tmp.replace(META)
    return len(got), sum("error" in v for v in got.values())


# ---------------------------------------------------------------- memory
def need_flat_mb(m: dict) -> float:
    """The runner's memory guard since campaign 1: every file the server loads, plus 8% and 900 MB (and 500 MB for
    a vision projector's image encoder buffer and larger ubatch)."""
    gb = m["size_gb"] + m.get("draft", {}).get("size_gb", 0) + m.get("mmproj", {}).get("size_gb", 0)
    return gb * 1000 * 1.08 + 900 + (500 if m.get("mmproj") else 0)


def kv_mb(h: dict, n_ctx: int, slots: int = 1, ubatch: int = 512) -> float | None:
    """KV cache for `slots` requests of `n_ctx` tokens each, f16, from a GGUF header."""
    layers, heads = h.get("block_count"), h.get("head_count")
    if not layers or not heads:
        return None
    per = lambda v, i: (v[i] if i < len(v) else 0) if isinstance(v, list) else v
    cells = n_ctx * slots
    n_swa, pattern = h.get("sliding_window"), h.get("sliding_window_pattern")
    if isinstance(pattern, int) or (pattern is None and h.get("arch") in _SWA_PERIOD):
        n = pattern if isinstance(pattern, int) else _SWA_PERIOD[h["arch"]]
        pattern = [n == 0 or i % n < n - 1 for i in range(layers)]
    if not n_swa or not isinstance(pattern, list):
        pattern = []                                   # no window, or one whose layers the file does not name
    cells_swa = min(cells, -(-(n_swa * slots + ubatch) // 256) * 256) if pattern else cells
    recurrent = h.get("recurrent_layers")
    interval = h.get("full_attention_interval") or _ATTN_INTERVAL.get(h.get("arch"))
    if not isinstance(recurrent, list) and interval:
        main = layers - (h.get("nextn_predict_layers") or 0)
        recurrent = [i < main and (i + 1) % interval != 0 for i in range(layers)]
    total = 0
    for i in range(layers - (h.get("shared_kv_layers") or 0)):
        n_head = per(heads, i)
        n_kv = per(h.get("head_count_kv", heads), i)
        if not n_kv or (isinstance(recurrent, list) and per(recurrent, i)):
            continue
        swa = bool(per(pattern, i)) if pattern else False
        key = (swa and h.get("key_length_swa")) or h.get("key_length") or (h["embedding_length"] // n_head if n_head else 0)
        val = (swa and h.get("value_length_swa")) or h.get("value_length") or key
        total += (key + val) * n_kv * (cells_swa if swa else cells)
    return total * 2 / 1e6


def weights_kv_mb(m: dict, n_ctx: int = MAX_CTX, slots: int = 1) -> float | None:
    """Every file the server loads plus its KV caches (the draft model has its own). None without a header."""
    h = header(m)
    ub = max(512, m.get("image_max_tokens", 1024)) if m.get("mmproj") else 512    # the runner's -ub for vision
    kv = kv_mb(h, n_ctx, slots, ub) if h else None
    if kv is None:
        return None
    gb = m["size_gb"] + m.get("mmproj", {}).get("size_gb", 0)
    if m.get("draft"):
        gb += m["draft"].get("size_gb", 0)
        hd = header({**m, **m["draft"], "parts": [m["draft"]["file"]]})
        kv += (kv_mb(hd, n_ctx, slots) or 0) if hd else 0
    return gb * 1000 + kv


def need_est_mb(m: dict, n_ctx: int = MAX_CTX, slots: int = 1, cal: dict | None = None) -> float | None:
    """Weights, the KV cache for `slots` requests at `n_ctx` each, and the fitted overhead. None without a header."""
    base = weights_kv_mb(m, n_ctx, slots)
    if base is None:
        return None
    cal = cal or calibration()
    return base + cal["overhead_vision_mb" if m.get("mmproj") else "overhead_mb"]


# ---------------------------------------------------------------- speed and run time
def speculative(m: dict) -> bool:
    """Entries that decode faster than their weights allow: a draft model or multi-token prediction heads."""
    return bool(m.get("draft")) or "mtp" in m["id"].lower() or "dflash" in m["id"].lower()


def kind(m: dict) -> str:
    """Entries of one kind run the same tasks and item counts, so their run times compare."""
    if m.get("mmproj"):
        return "vqa"
    if m.get("study") == "practical":
        return "practical"
    if m.get("study") == "practical_fc":   # BFCL only, through /chat, no cost workloads
        return "practical_fc"
    if m.get("study") == "practical_think":  # the practical tasks through /chat: by reasoning budget, effort or control
        return "think-" + m["id"].rsplit("-", 1)[-1]
    return m["id"].rsplit("-", 1)[-1] if m.get("study") == "sample" else "text"


def read_gb(m: dict, moe_fixed: float) -> float:
    """GB of weights read per generated token."""
    if m.get("active_b") and m.get("params_b") and m["active_b"] < m["params_b"]:
        return m["size_gb"] * (moe_fixed + (1 - moe_fixed) * m["active_b"] / m["params_b"])
    return m["size_gb"]


def _models() -> dict:
    return {m["id"]: m for m in json.loads((HERE / "models.json").read_text())}


_cal = None


def calibration(records: list[dict] | None = None, models: dict | None = None) -> dict:
    """Constants fitted from the campaign summary (read once), or from the records given: K per board, the MoE
    share A, the memory overhead, each run's speed and time with the usual ratios between boards, and seconds x
    tokens/s per kind of entry. Defaults where there are too few runs."""
    global _cal
    if records is not None:
        return _calibrate(records, models or _models())
    if _cal is None:
        _cal = _calibrate(json.loads(SUMMARY.read_text()) if SUMMARY.exists() else [], models or _models())
    return _cal


def _calibrate(records: list[dict], models: dict) -> dict:
    done = [(r, models[r["model"]]) for r in records
            if r.get("status") == "done" and r["model"] in models and not models[r["model"]].get("power_mode")]
    plain = [(r, m) for r, m in done if r.get("decode_tok_s") and not speculative(m) and m["size_gb"] >= 0.5]
    K = {}
    for d in sorted({r["device"] for r, _ in done} | set(BANDWIDTH_GBPS)):
        x = [r["decode_tok_s"] * m["size_gb"] for r, m in plain if r["device"] == d and not m.get("active_b")]
        K[d] = st.median(x) if len(x) >= MIN_RUNS else BANDWIDTH_GBPS.get(d, 100.0) * LLMFIT_EFFICIENCY
    # A: for each sparse run, the share of the file that explains its speed, given the board's K
    a = []
    for r, m in plain:
        f = (m.get("active_b") or 0) / m["params_b"] if m.get("params_b") else 0
        if 0 < f < 0.5:
            a.append((K[r["device"]] / r["decode_tok_s"] / m["size_gb"] - f) / (1 - f))
    moe_fixed = min(max(st.median(a), 0.0), 1.0) if len(a) >= MIN_RUNS else MOE_FIXED
    # overhead: what a run took beyond weights and KV, where the node sees the GPU's memory in its own free memory
    over = {False: [], True: []}
    for r, m in done:
        if r["device"] in FOOTPRINT_BOARDS and r.get("footprint_mb") and m["size_gb"] >= 1:
            base = weights_kv_mb(m, r.get("n_ctx") or MAX_CTX)
            if base is not None:
                over[bool(m.get("mmproj"))].append(r["footprint_mb"] - base)
    med = lambda x, default: st.median(x) if len(x) >= MIN_RUNS else default
    cal = {"K": K, "moe_fixed": moe_fixed, "overhead_mb": med(over[False], OVERHEAD_MB),
           "overhead_vision_mb": med(over[True], OVERHEAD_VISION_MB)}
    # run time: wall seconds per (device, model), the ratio between boards over the entries both ran, and
    # seconds x estimated tokens/s per kind for entries nobody ran
    wall = {(r["device"], r["model"]): r["model_wall_s"] for r, m in done if r.get("model_wall_s")}
    tps = {(r["device"], r["model"]): r["decode_tok_s"] for r, m in done if r.get("decode_tok_s")}
    devs = sorted({d for d, _ in wall})

    def ratios(v):                                  # board d over board o, over the entries both ran
        out = {}
        for d in devs:
            for o in devs:
                x = [v[d, i] / v[o, i] for (dd, i) in v if dd == d and (o, i) in v] if o != d else []
                if len(x) >= MIN_RUNS:
                    out[f"{d}/{o}"] = st.median(x)
        return out
    ratio = ratios(wall)
    cal.update(tps=tps, ratio_tps=ratios(tps))
    work = {}
    for (d, i), w in wall.items():
        work.setdefault(f"{d}/{kind(models[i])}", []).append(w * K[d] / read_gb(models[i], moe_fixed))
    cal.update(wall=wall, ratio=ratio, work={k: st.median(v) for k, v in work.items() if len(v) >= MIN_RUNS})
    return cal


def bandwidth_tps(m: dict, device: str, cal: dict | None = None) -> float | None:
    """Decode tokens/s from the board's K alone, without speculative decoding (a draft or MTP heads run faster).
    Small models fall short of it: below about 1 GB the per-token work that is not reading weights shows."""
    cal = cal or calibration()
    return cal["K"][device] / read_gb(m, cal["moe_fixed"]) if device in cal["K"] else None


def _from_others(values: dict, ratio: dict, mid: str, device: str) -> tuple[float | None, int]:
    x = [values[o, i] * ratio[f"{device}/{o}"] for (o, i) in values
         if i == mid and o != device and f"{device}/{o}" in ratio]
    return (st.median(x), len(x)) if x else (None, 0)


def est_decode_tps(m: dict, device: str, cal: dict | None = None) -> tuple[float | None, str]:
    """(tokens/s, basis): from the entry's own speed on other boards where it ran, else from bandwidth."""
    cal = cal or calibration()
    v, n = _from_others(cal["tps"], cal["ratio_tps"], m["id"], device)
    if v:
        return v, f"{n} board{'s' * (n > 1)}"
    return bandwidth_tps(m, device, cal), "bandwidth"


def est_wall_s(m: dict, device: str, cal: dict | None = None) -> tuple[float | None, str]:
    """(seconds, basis) for the entry's whole run on the board, download included as on the boards it ran on."""
    cal = cal or calibration()
    v, n = _from_others(cal["wall"], cal["ratio"], m["id"], device)
    if v:
        return v, f"{n} board{'s' * (n > 1)}"
    w, tps = cal["work"].get(f"{device}/{kind(m)}"), bandwidth_tps(m, device, cal)
    return (w / tps, "bandwidth") if w and tps else (None, "-")


# ---------------------------------------------------------------- CLI
def _table(a):
    models, cal = _models(), calibration()
    state_p = ROOT / "logs/campaign" / a.device / "state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    ids = a.only or [i for i, m in models.items() if a.device in m.get("devices", []) and state.get(i, {}).get("status") != "done"]
    nan = float("nan")
    print(f"{'entry':46s} {'guard GB':>8s} {'est GB':>7s} {'fits':>5s} {'tok/s':>7s} {'run min':>8s}  basis (speed, time)")
    total, unknown, plus = 0.0, 0, False
    for i in ids:
        m = models[i]
        flat, est = need_flat_mb(m), need_est_mb(m, slots=a.slots, cal=cal)
        fits = "" if a.free_mb is None else ("yes" if flat <= a.free_mb else "no")
        (tps, b1), (w, b2) = est_decode_tps(m, a.device, cal), est_wall_s(m, a.device, cal)
        mark = "+" if b1 == "bandwidth" and speculative(m) else " "
        plus |= mark == "+"
        if fits != "no":
            total += w or 0
            unknown += w is None
        print(f"{i[:46]:46s} {flat / 1000:8.1f} {est / 1000 if est else nan:7.1f} {fits:>5s} "
              f"{tps or nan:6.1f}{mark} {w / 60 if w else nan:8.0f}  {b1}, {b2}")
    print(f"{len(ids)} entries, about {total / 3600:.1f} h" + (" for the ones that fit" if a.free_mb is not None else "")
          + (f", without {unknown} that have no estimate" if unknown else "")
          + ("; '+': speculative decoding, faster than shown" if plus else "")
          + (f"; est GB is for {a.slots} slots, the guard for one" if a.slots > 1 else ""))


def _check(a):
    models, cal = _models(), calibration()
    records = [r for r in json.loads(SUMMARY.read_text())
               if r.get("status") == "done" and r["model"] in models and not models[r["model"]].get("power_mode")]
    err = lambda x: f"x{math.exp(st.median(abs(math.log(e / v)) for e, v in x)):.2f}" if x else "-"
    print(f"MoE share A = {cal['moe_fixed']:.2f}; memory overhead {cal['overhead_mb']:.0f} MB, "
          f"{cal['overhead_vision_mb']:.0f} MB with a vision projector")
    print("median error of each estimate, as a factor (x1.20: 20% off either way)")
    print(f"{'board':11s} {'K GB/s':>7s} {'factor':>7s} {'runs':>5s} | speed: {'boards':>7s} {'K':>6s} {'llmfit':>7s} | "
          f"time: {'boards':>7s} {'K':>6s} | memory MB off: {'est':>5s} {'guard':>6s}")
    slow = []
    for d in sorted(cal["K"]):
        sp, bw, lf, tm, tb, me, mf = [], [], [], [], [], [], []
        for r in records:
            if r["device"] != d:
                continue
            m = models[r["model"]]
            if r.get("decode_tok_s"):
                e, basis = est_decode_tps(m, d, cal)
                if basis != "bandwidth":
                    sp.append((e, r["decode_tok_s"]))
                    if r["decode_tok_s"] < a.slow * e:
                        slow.append((r["decode_tok_s"] / e, d, r["model"], r["decode_tok_s"], e, basis))
                if not speculative(m) and m["size_gb"] >= 0.5:
                    bw.append((bandwidth_tps(m, d, cal), r["decode_tok_s"]))
                    lf.append((BANDWIDTH_GBPS[d] * LLMFIT_EFFICIENCY / m["size_gb"], r["decode_tok_s"]))
            if r.get("model_wall_s"):
                w, basis = est_wall_s(m, d, cal)
                (tb if basis == "bandwidth" else tm).append((w, r["model_wall_s"])) if w else None
                wk, tps = cal["work"].get(f"{d}/{kind(m)}"), bandwidth_tps(m, d, cal)
                if basis != "bandwidth" and wk and tps and not speculative(m):
                    tb.append((wk / tps, r["model_wall_s"]))
            if d in FOOTPRINT_BOARDS and r.get("footprint_mb") and m["size_gb"] >= 1:
                est = need_est_mb(m, r.get("n_ctx") or MAX_CTX, cal=cal)
                if est:
                    me.append(abs(r["footprint_mb"] - est))
                    mf.append(abs(r["footprint_mb"] - need_flat_mb(m)))
        mem = f"{st.median(me):5.0f} {st.median(mf):6.0f}" if me else f"{'-':>5s} {'-':>6s}"
        print(f"{d:11s} {cal['K'][d]:7.1f} {cal['K'][d] / BANDWIDTH_GBPS[d]:7.2f} {len(bw):5d} |        {err(sp):>7s} {err(bw):>6s} "
              f"{err(lf):>7s} |       {err(tm):>7s} {err(tb):>6s} |                {mem}")
    print(f"\nruns decoding below {a.slow:.0%} of what the same entry's speed on other boards predicts:")
    for ratio, d, i, v, e, basis in sorted(slow):
        print(f"  {d:11s} {i[:50]:50s} {v:7.1f} tok/s, expected {e:7.1f} ({ratio:.0%}; {basis})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("meta", help="read the GGUF headers the cache lacks")
    p.add_argument("--retry", action="store_true", help="also the ones that failed before")
    p.add_argument("--all", action="store_true", help="read every header again (after adding a key to read)")
    p = sub.add_parser("table", help="need, fit, speed and run time of a board's entries")
    p.add_argument("--device", required=True)
    p.add_argument("--only", nargs="+", help="these entries instead of the board's unrun ones")
    p.add_argument("--free-mb", type=float, help="free memory on the board, for the fit column (the runner's guard)")
    p.add_argument("--slots", type=int, default=1, help="parallel requests, each with the campaign's context")
    p = sub.add_parser("check", help="estimates against the campaign's runs")
    p.add_argument("--slow", type=float, default=0.7, help="list runs below this share of their expected speed")
    a = ap.parse_args(argv)
    if a.cmd == "meta":
        if a.all:
            cache().clear()
        n, bad = fill_cache(list(_models().values()), a.retry)
        print(f"{n} headers read, {bad} failed; {len(cache())} in {META.relative_to(ROOT)}")
    else:
        {"table": _table, "check": _check}[a.cmd](a)


if __name__ == "__main__":
    main()
