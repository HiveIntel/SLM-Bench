# SLM-Bench: Small Language Models, Measured on the Device

[![Code: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE.txt)
[![Results: CC BY 4.0](https://img.shields.io/badge/Results-CC%20BY%204.0-blue.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Paper: EMNLP 2025 Findings](https://img.shields.io/badge/Paper-EMNLP%202025%20Findings-red.svg)](https://aclanthology.org/2025.findings-emnlp.1165/)

**Which small language model should run on your device, and what does each answer cost in energy?** SLM-Bench runs quantised small models on real edge hardware and measures quality, speed and energy per answer.

**[Leaderboard](https://swarm.hiveintel.ai/leaderboard/)** · **[Results](results/edge/)** · **[How it works and how to run it](EDGE.md)** · **[The 2025 fine-tuning benchmark](FINETUNING.md)**

## New in December 2026: the device benchmark

- **137 models** from 90M to 74B parameters (the largest is sparse, with 9B active), run as GGUF files on llama.cpp
- **6 devices**: DGX Spark, Jetson AGX Thor, IGX Orin, Jetson AGX Orin 64 GB and two Orin NX 16 GB boards
- **17 tasks** in three tracks:
  - *Short text:* ARC-Challenge, GSM8K, JSON extraction, tool choice
  - *Practical:* function calling (BFCL), instruction following (IFEval), reading with unanswerable questions (HotpotQA), receipt text, SQL (Spider), code (MBPP+)
  - *Vision:* ChartQA, DocVQA, receipts, counting, POPE, MMStar, RealWorldQA
- **Energy** from each board's own power sensor, and at the wall plug for four of the devices
- Further runs on tool calling through chat templates, thinking budgets, speculative decoding, quantised KV caches and Jetson power modes

Not every model ran on every device or track. The larger ones don't fit the 16 GB boards.

## Results at a glance

The models with the highest score on the six practical tasks, among the 25 entries that ran them (20 on the Orin NX boards):

| Device | Highest score | Score | tok/s | J | Highest score up to 3 GB | Score | tok/s | J |
|---|---|---|---|---|---|---|---|---|
| DGX Spark | gemma-4-26B-A4B-it | 0.82 | 52 | 138 | Qwen3.5-4B | 0.75 | 63 | 107 |
| Jetson AGX Thor | gemma-4-26B-A4B-it | 0.84 | 39 | 252 | Qwen3.5-4B | 0.74 | 44 | 188 |
| IGX Orin | gemma-4-26B-A4B-it | 0.84 | 29 | 257 | Qwen3.5-4B | 0.74 | 32 | 191 |
| Jetson AGX Orin 64 GB (30 W) | gemma-4-26B-A4B-it | 0.84 | 19 | 173 | Qwen3.5-4B | 0.74 | 20 | 133 |
| Jetson Orin NX 16 GB | gemma-4-12b-it | 0.81 | 8 | 376 | Qwen3.5-4B | 0.73 | 16 | 137 |
| Orin NX 16 GB, second board | gemma-4-12b-it | 0.81 | 8 | 350 | Qwen3.5-4B | 0.73 | 16 | 128 |

*Score* is the mean over the six tasks, from 0 to 1; on the boards its standard error is about 0.03. *J* is energy per answer at the device's own sensor, idle draw included. The sensors cover different parts of each device, so compare joules only within a row. The [leaderboard](https://swarm.hiveintel.ai/leaderboard/) has all models, tracks and the wall-plug energy.

Two things stand out:

- **Short benchmarks no longer separate good models.** On the DGX Spark, models of 3B parameters and up score 0.88 to 0.98 on the short tasks, but 0.58 to 0.82 on the practical ones.
- **Speculative decoding saves energy.** With its built-in draft head, Qwen3.5-4B used 46 to 56% less energy per answer on the short tasks and 35 to 44% less on the practical ones, at about the same quality.

## Use the results

`results/edge/summary.csv` and `summary.json` hold one record per model and device, and `wall.csv` the wall-plug energy. For example, the best models for practical work on a Jetson Orin NX:

```python
import json

runs = json.load(open("results/edge/summary.json"))
best = [r for r in runs if r["device"] == "jetson" and r.get("study") == "practical" and r.get("prac_quality")]
for r in sorted(best, key=lambda r: -r["prac_quality"])[:5]:
    print(f"{r['model']:45} score {r['prac_quality']:.2f}   {r['prac_j_per_item']:.0f} J per answer")
```

[EDGE.md](EDGE.md#results-files) explains the fields.

## Run it on your device

You need Linux, Python 3.12 and an NVIDIA GPU or Jetson. [EDGE.md](EDGE.md#run-it) has the steps: build llama.cpp at the pinned commit, download the evaluation data, start the node and run a model.

To see what the energy meter reads on your board:

```bash
python energy.py probe
```

Want a model or device added? [Open an issue](https://github.com/HiveIntel/SLM-Bench/issues).

## What is in this repository

| Path | Contents |
|---|---|
| [EDGE.md](EDGE.md) | The device benchmark: devices, experiments, result fields, how to run it |
| `results/edge/` | Its results |
| `campaign/`, `slmbench/`, `scripts/`, `docker/` | Its runner, model list, scorers, energy meters and board setup |
| [FINETUNING.md](FINETUNING.md) | The 2025 fine-tuning benchmark: datasets, models, findings, energy and CO2 measurement |
| `train.py`, `energy.py`, `carbon.py`, `models.json`, `datasets.json` | Its code and settings |

## Citation

```bibtex
@inproceedings{pham-etal-2025-slm,
    title = "{SLM}-Bench: A Comprehensive Benchmark of Small Language Models on Environmental Impacts",
    author = "Pham, Nghiem Thanh and Kieu, Tung and Nguyen, Duc Manh and Xuan, Son Ha and Duong-Trung, Nghia and Le-Phuoc, Danh",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2025",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-emnlp.1165/",
    doi = "10.18653/v1/2025.findings-emnlp.1165",
    pages = "21369--21392"
}
```

The paper describes the 2025 fine-tuning benchmark. For the device results, please also credit "SLM-Bench, HiveIntel" with a link to this repository. An [extended version](https://arxiv.org/abs/2508.15478) of the paper is on arXiv.

## License

The code is under the [MIT License](LICENSE.txt), except `slmbench/practical_eval/` (Apache-2.0). The results in `results/edge/` are under CC BY 4.0. See [EDGE.md](EDGE.md#licences).
