"""Visual question answering tasks for vision models (llama.cpp with --mmproj), scored without a judge.

  docvqa       questions about scanned documents     (DocVQA val, lmms-lab/DocVQA)       ANLS; exact match counts as correct
  chartqa      questions about charts                (ChartQA test, HuggingFaceM4)       relaxed accuracy: numbers within 5%
  receipt      five price fields from a receipt      (CORD v2 test, naver-clova-ix)       fields matched, digits only
  realworld    real-world scenes, short answers      (RealWorldQA, xai-org)              exact match or option letter
  pope         "is there an X in the image?"         (POPE adversarial, lmms-lab)         yes / no
  mmstar       questions that need the image         (MMStar, Lin-Chen)                   option letter
  count        how many objects                      (CountBenchQA, vikhyatk)             exact number

Data: one parquet file per task under data/evals/<dir>/ (fetched with hf_hub_download; nothing in them is
executed). `golds()` reads them without the image column, to rescore stored answers. llama.cpp reads PNG and
JPEG but not WebP (all of RealWorldQA, 3 CountBench images): those rows are sent as PNG copies in
data/evals/<dir>/png/<row>.png, made once with Pillow (a lossless re-encode of the decoded pixels):
    python campaign/fetch_data.py                          # downloads the data and makes the copies

Items are a fixed shuffle of each file, so a smaller run is a prefix of a larger one and every
device answers the same items. The image goes to the node once: `messages` holds a 1x1 placeholder image
part, which the node's /template turns into llama-server's media marker, and `media` holds the real image
in base64, sent with the rendered prompt to /completion as multimodal_data.
"""
from __future__ import annotations

import base64, glob, json, random, re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/evals"
ORDER = ["docvqa", "chartqa", "receipt", "realworld", "pope", "mmstar", "count"]
SHORT = "Reply with the answer only, as short as possible."


@lru_cache(maxsize=None)
def _frame(name: str, images: bool = True):
    import pandas as pd
    f = sorted(glob.glob(str(DATA / name / "**" / "*.parquet"), recursive=True))
    if not f:
        raise FileNotFoundError(f"no parquet under {DATA / name}")
    if images:
        df = pd.read_parquet(f[0])
        webp = [i for i in range(len(df)) if _is_webp(_raw(df.image.iloc[i]))]
        df.attrs["png"] = {i: DATA / name / "png" / f"{i}.png" for i in webp}
        missing = [str(q) for q in df.attrs["png"].values() if not q.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} WebP images of {name} have no PNG copy, e.g. {missing[0]} (see the module docstring)")
        return df
    import pyarrow.parquet as pq
    return pd.read_parquet(f[0], columns=[c for c in pq.read_schema(f[0]).names if c != "image"])


def _order(n_rows: int, seed: int) -> list[int]:
    idx = list(range(n_rows))
    random.Random(seed).shuffle(idx)
    return idx


def _raw(v) -> bytes:
    return v["bytes"] if isinstance(v, dict) else bytes(v)


def _is_webp(b: bytes) -> bool:
    return b[:4] == b"RIFF" and b[8:12] == b"WEBP"


def _img(df, i) -> bytes:
    """Row i's image bytes, a PNG copy for WebP rows; empty when the frame was read without images (scoring only)."""
    if "image" not in df.columns:
        return b""
    png = df.attrs.get("png", {}).get(i)
    return png.read_bytes() if png else _raw(df.image.iloc[i])


PLACEHOLDER = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="


def _item(task: str, i, image: bytes, text: str, gold, max_tokens: int, **extra) -> dict:
    msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": PLACEHOLDER}}, {"type": "text", "text": text}]}]
    media = [base64.b64encode(image).decode()] if image else []
    return {"id": f"{task}-{i}", "task": task, "gold": gold, "max_tokens": max_tokens, "messages": msg, "media": media, **extra}


# ------------------------------------------------------------------------------------------------- items

def items_docvqa(n, images=True):
    df = _frame("docvqa", images)
    return [_item("docvqa", df.questionId.iloc[i], _img(df, i),
                  f"Answer the question from the document. {SHORT}\n\nQuestion: {df.question.iloc[i]}",
                  [str(a) for a in df.answers.iloc[i]], 48) for i in _order(len(df), 11)[:n]]


def items_chartqa(n, images=True):
    df = _frame("chartqa", images)
    return [_item("chartqa", i, _img(df, i),
                  f"Answer the question about the chart. {SHORT} Give a number without units when the answer is a number."
                  f"\n\nQuestion: {df.loc[df.index[i], 'query']}", [str(a) for a in df.label.iloc[i]], 32) for i in _order(len(df), 12)[:n]]


RECEIPT = {"total_price": ("total", "total_price"), "subtotal_price": ("sub_total", "subtotal_price"),
           "tax_price": ("sub_total", "tax_price"), "cash_price": ("total", "cashprice"), "change_price": ("total", "changeprice")}


def _receipt_gold(gt: str) -> dict:
    p = json.loads(gt)["gt_parse"]
    out = {}
    for k, (sec, f) in RECEIPT.items():
        v = (p.get(sec) or {}) if isinstance(p.get(sec), dict) else {}
        if isinstance(v.get(f), str) and _digits(v[f]):
            out[k] = v[f]
    return out


def items_receipt(n, images=True):
    df = _frame("cord", images)
    out = []
    for i in _order(len(df), 13):
        gold = _receipt_gold(df.ground_truth.iloc[i])
        if not gold:
            continue
        out.append(_item("receipt", i, _img(df, i),
                         "Read the receipt and reply with one JSON object only, with these fields as printed on it: "
                         "total_price, subtotal_price, tax_price, cash_price, change_price. Use null for a field the receipt "
                         "does not show.", gold, 128))
        if len(out) == n:
            break
    return out


def items_realworld(n, images=True):
    df = _frame("realworldqa", images)
    out = []
    for i in _order(len(df), 14)[:n]:
        q = df.question.iloc[i]
        out.append(_item("realworld", i, _img(df, i), q if "answer" in q.lower()[-120:] else f"{q}\n{SHORT}",
                         str(df.answer.iloc[i]).strip(), 16))
    return out


def items_pope(n, images=True):
    df = _frame("pope", images)
    return [_item("pope", df.question_id.iloc[i], _img(df, i), f"{df.question.iloc[i]} Answer yes or no.",
                  str(df.answer.iloc[i]).strip().lower(), 8) for i in _order(len(df), 15)[:n]]


def items_mmstar(n, images=True):
    df = _frame("mmstar", images)
    return [_item("mmstar", df["index"].iloc[i], _img(df, i),
                  f"{df.question.iloc[i]}\nAnswer with the option's letter only.", str(df.answer.iloc[i]).strip(), 256)
            for i in _order(len(df), 16)[:n]]


def items_count(n, images=True):
    df = _frame("countbenchqa", images)
    return [_item("count", i, _img(df, i), f"{df.question.iloc[i]} Answer with a number only.",
                  int(df.number.iloc[i]), 8) for i in _order(len(df), 17)[:n]]


TASKS = {"docvqa": items_docvqa, "chartqa": items_chartqa, "receipt": items_receipt, "realworld": items_realworld,
         "pope": items_pope, "mmstar": items_mmstar, "count": items_count}


def golds() -> dict:
    """id -> item without its image, for every item of every task whose data is here: rescoring stored answers."""
    out = {}
    for task, f in TASKS.items():
        try:
            out.update((it["id"], it) for it in f(100_000, images=False))
        except FileNotFoundError:
            pass
    return out


# ----------------------------------------------------------------------------------------------- scoring

def _clean(text: str) -> str:
    """The visible answer: reasoning blocks and a leading 'Answer:' removed, first line only."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    t = re.sub(r"^.*</think>", "", t, flags=re.S).strip()
    t = re.sub(r"^\s*(final answer|answer)\s*[:\-]\s*", "", t, flags=re.I)
    return t.strip().split("\n")[0].strip()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.%-]", "", str(s).lower())).strip(" .")


def _lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str, golds: list[str], tau: float = 0.5) -> float:
    """Average normalised Levenshtein similarity (DocVQA): best over the accepted answers, 0 below tau."""
    best = 0.0
    p = " ".join(pred.lower().split())
    for g in golds:
        g = " ".join(str(g).lower().split())
        if not g and not p:
            return 1.0
        s = 1 - _lev(p, g) / max(len(p), len(g), 1)
        best = max(best, s if s >= tau else 0.0)
    return best


def _number(s: str):
    m = re.search(r"-?\d[\d,]*\.?\d*", s.replace(" ", ""))
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None


def relaxed(pred: str, gold: str, tol: float = 0.05) -> bool:
    """ChartQA: numbers within 5% of the gold value, otherwise a case-insensitive exact match."""
    g = _number(gold) if re.fullmatch(r"\s*-?[\d,]*\.?\d+\s*%?\s*", gold) else None
    if g is not None:
        p = _number(pred)
        return p is not None and (abs(p - g) <= tol * abs(g) if g else p == 0)
    return _norm(pred) == _norm(gold)


def _letter(t: str):
    m = re.match(r"^\(?([A-F])\b[).:]?", t.strip()) or re.search(r"\b(?:answer|option)\s*(?:is)?\s*:?\s*\(?([A-F])\b", t, re.I)
    return m.group(1).upper() if m else None


_FINAL = [r"\\boxed\{\s*\(?([A-F])\)?\s*\}",
          r"\b(?:answer|correct (?:option|choice))\s*(?:is|would be|should be)?\s*[:\-]?\s*\**\s*\(?([A-F])\b"]


def _final_letter(text: str):
    """The option a model settles on after reasoning (it was asked for the letter only, but some explain first):
    the last boxed letter, else the last 'the answer is X', else a last line that is only a letter."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    t = re.sub(r"^.*</think>", "", t, flags=re.S)
    for pat in _FINAL:
        ms = re.findall(pat, t, re.I)
        if ms:
            return ms[-1].upper()
    lines = [x.strip() for x in t.strip().splitlines() if x.strip()]
    m = re.fullmatch(r"\**\(?([A-F])\)?\**[.:]?", lines[-1]) if lines else None
    return m.group(1) if m else None


def _digits(s) -> str:
    return re.sub(r"\D", "", str(s))


WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def score(item: dict, text: str):
    """(correct, partial credit in [0, 1], what was read from the answer)."""
    t, task, gold = _clean(text), item["task"], item["gold"]
    if task == "docvqa":
        s = anls(t, gold)
        return any(_norm(t) == _norm(g) for g in gold), s, t[:120]
    if task == "chartqa":
        ok = any(relaxed(t, g) for g in gold)
        return ok, float(ok), t[:120]
    if task == "receipt":
        from slmbench.bench import _json_obj
        obj = _json_obj(re.sub(r"<think>.*?</think>", "", text, flags=re.S)) or {}
        hit = {k: _digits(obj.get(k)) == _digits(v) for k, v in gold.items()} if isinstance(obj, dict) else {}
        frac = sum(hit.values()) / len(gold) if hit else 0.0
        return frac == 1.0, frac, json.dumps(obj)[:200] if obj else None
    if task in ("mmstar",) or (task == "realworld" and re.fullmatch(r"[A-F]", gold)):
        m = re.match(r"^\(?([A-F])\b[).:]?", t.strip())          # a reply that starts with the letter, else the final one
        got = (m.group(1).upper() if m else None) or _final_letter(text) or _letter(t)
        return got == gold, float(got == gold), got
    if task == "realworld":
        ok = _norm(t) == _norm(gold) or (_number(gold) is not None and _number(t) == _number(gold))
        return ok, float(ok), t[:60]
    if task == "pope":
        m = re.match(r"^\W*(yes|no)\b", t, re.I)
        got = m.group(1).lower() if m else None
        return got == gold, float(got == gold), got
    if task == "count":
        m = re.search(r"\b(\d+|" + "|".join(WORDS) + r")\b", t.lower())
        got = (int(m.group(1)) if m.group(1).isdigit() else WORDS[m.group(1)]) if m else None
        return got == gold, float(got == gold), got
    raise KeyError(task)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] != ["webp"] or len(sys.argv) != 3:
        sys.exit("usage: python -m slmbench.vqa webp <out dir>")
    import pandas as pd
    out, n = Path(sys.argv[2]), 0
    for d in ("docvqa", "chartqa", "cord", "realworldqa", "pope", "mmstar", "countbenchqa"):
        for f in sorted(glob.glob(str(DATA / d / "**" / "*.parquet"), recursive=True))[:1]:
            col = pd.read_parquet(f, columns=["image"]).image
            for i in range(len(col)):
                if _is_webp(_raw(col.iloc[i])):
                    (out / d).mkdir(parents=True, exist_ok=True)
                    (out / d / f"{i}.webp").write_bytes(_raw(col.iloc[i]))
                    n += 1
    print(n, "WebP images written under", out)
