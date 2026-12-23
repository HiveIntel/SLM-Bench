"""Download the evaluation data of the device benchmark to data/evals/, at the revisions the published runs used.

    python campaign/fetch_data.py                     # everything, about 1.7 GB
    python campaign/fetch_data.py --only gsm8k ai2_arc  # some of it
    python campaign/fetch_data.py --only practical    # the six practical tasks (slmbench/practical.py) and nltk's punkt_tab

Nothing downloaded is executed. Each dataset keeps its own licence. llama.cpp reads PNG and JPEG but not WebP, so the
WebP images of the vision tasks get a lossless PNG copy next to them (needs Pillow).
"""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slmbench import practical, vqa  # noqa: E402

HF = {  # directory -> (dataset, revision, file)
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
    "ai2_arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Challenge/test-00000-of-00001.parquet"),
    "docvqa": ("lmms-lab/DocVQA", "539088ef8a8ada01ac8e2e6d4e372586748a265e", "DocVQA/validation-00000-of-00006.parquet"),
    "chartqa": ("HuggingFaceM4/ChartQA", "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5", "data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"),
    "cord": ("naver-clova-ix/cord-v2", "7f0115a4b758a71d6473b8d085751692da2fef98", "data/test-00000-of-00001-9c204eb3f4e11791.parquet"),
    "realworldqa": ("xai-org/RealworldQA", "17e7f75e092e47169732462ea3cdfebe911105dd", "data/test-00000-of-00002.parquet"),
    "pope": ("lmms-lab/POPE", "4db1276663dfa5eb8ad16a52d24c31a09e470896", "Full/adversarial-00000-of-00001.parquet"),
    "mmstar": ("Lin-Chen/MMStar", "bc98d668301da7b14f648724866e57302778ab27", "mmstar.parquet"),
    "countbenchqa": ("vikhyatk/CountBenchQA", "76d600309e9d6147bd3713b4cd431518ac1206c8", "data/test-00000-of-00001.parquet"),
}
IMAGES = ("docvqa", "chartqa", "cord", "realworldqa", "pope", "mmstar", "countbenchqa")


def png_copies(d: str) -> int:
    """data/evals/<d>/png/<row>.png for every WebP image of the dataset."""
    import io
    import pandas as pd
    col, n = pd.read_parquet(vqa.DATA / d / HF[d][2], columns=["image"]).image, 0
    for i in range(len(col)):
        raw, out = vqa._raw(col.iloc[i]), vqa.DATA / d / "png" / f"{i}.png"
        if vqa._is_webp(raw) and not out.exists():
            from PIL import Image
            out.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                (im if im.mode in ("RGB", "RGBA", "L") else im.convert("RGB")).save(out, "PNG")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=[*HF, "practical"])
    want = ap.parse_args().only or [*HF, "practical"]
    from huggingface_hub import hf_hub_download
    for d in want:
        if d == "practical":
            import nltk
            practical.fetch()
            nltk.download("punkt_tab")
            continue
        repo, rev, f = HF[d]
        if not (vqa.DATA / d / f).exists():
            hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=vqa.DATA / d)
        print(f"{d}: ready" + (f", {png_copies(d)} WebP images copied as PNG" if d in IMAGES else ""))


if __name__ == "__main__":
    main()
