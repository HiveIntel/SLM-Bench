# Device benchmark: small models on edge boards

`train.py` measures fine-tuning. This part measures **inference**: how well, how fast and at what energy cost quantised
small models answer real tasks on six devices. It runs GGUF models on llama.cpp and reports energy per item and per
correct answer.

- `results/edge/`: the results (state of 23 December 2026)
- `campaign/models.json`: every model and variant that was run or planned, with its Hub file and the boards it is for
- `campaign/`, `slmbench/`, `scripts/`, `docker/`: the code that produced them

## Devices

| `device` | Board | Power mode | What the energy sensor covers | Text models |
|---|---|---|---|---|
| `spark` | DGX Spark (GB10) | – | GPU only (NVML counter) | 210 |
| `thor` | Jetson AGX Thor | MAXN | module input | 164 |
| `jetson` | Jetson Orin NX 16 GB | MAXN | module input | 147 |
| `orin-nx-lab` | a second Orin NX 16 GB | MAXN | module input | 147 |
| `agx-orin` | Jetson AGX Orin 64 GB | 30 W | module supply rails | 51 |
| `igx` | IGX Orin | MAXN | module supply rails | 51 |

Sensor energy on the Spark leaves out CPU, memory and the rest of the system, so **don't compare sensor joules between
the Spark and the Jetsons**. Four of the devices also ran behind a wall plug: `results/edge/wall.csv`.

The power mode is logged only for the runs from 20 December on; earlier runs didn't record it. The text column counts finished runs of models and their quantisations. The `power` runs vary the power mode on `jetson`.

## Experiments

| `study` | What it runs | Finished runs |
|---|---|---|
| (none) | Four short text tasks (ARC-Challenge, GSM8K, JSON extraction, tool choice) and four cost workloads (decode, 1k and 4k context, 4k prefill) | 770 |
| `vqa` | Seven vision tasks: DocVQA, ChartQA, CORD receipts, RealWorldQA, POPE, MMStar, CountBenchQA | 202 |
| `practical` | Six practical text tasks: BFCL, IFEval, HotpotQA (half without the answer in the text), receipt text, Spider, MBPP+ | 140 |
| `practical_fc` | BFCL again, with the functions passed through the model's own chat template | 125 |
| `practical_think` | The practical tasks with thinking off and with a reasoning budget of 256 or 1,024 tokens. **Not finished on `agx-orin` and `orin-nx-lab`.** | 83 |
| `spec`, `kv` | Speculative decoding (MTP, draft models, n-grams) and quantised KV caches | 113, 31 |
| `sample`, `repeat`, `think` | Larger item counts, repeated runs, thinking on | 54, 2, 4 |
| `power` | Jetson power modes | 32 |

The Spark answers more items per task than the boards. The boards' items are a fixed prefix of the Spark's, so scores can
be compared item by item. Board samples are small (30–60 items per task): differences of a few points are noise.

## Results files

`summary.csv` and `summary.json` hold one record per device and model. The main fields:

- `quality`, `suite_j_per_item`: mean score and energy per item over the four short tasks
- `vqa_quality`, `vqa_j_per_item` and `prac_quality`, `prac_j_per_item`: the same for the vision and practical tasks
- `score_<task>`, `acc_<task>`, `j_item_<task>`, `j_correct_<task>`: per task; `score` gives partial credit, `acc` doesn't
- `decode_tok_s`, `j_per_gen_token`, `mj_per_prompt_token`: speed and energy of the cost workloads
- `cm_*`: a cost model fitted to the cost workloads, and its error on the tasks
- `fc_*`, `think_*`: the tool-calling and thinking runs
- `status`: `done`, or why there is no result (`load_failed`, `excluded`, `degenerate`)

`wall.csv` has the wall-plug energy (`wall_j`) of single task runs next to the sensor's (`sensor_j`).

## Run it

Needs Linux, Python 3.12, an NVIDIA GPU or Jetson, and `bubblewrap` (MBPP+ runs generated code in a sandbox without
network). Build llama.cpp at the commit the published runs used:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-edge.txt
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git -C third_party/llama.cpp checkout $(cat campaign/llama_cpp_commit.txt)
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build third_party/llama.cpp/build -j --target llama-server
.venv/bin/python campaign/fetch_data.py          # evaluation data, about 1.7 GB
```

Then, on the device itself:

```bash
scripts/node.sh start
.venv/bin/python campaign/campaign.py run --device spark --node http://127.0.0.1:8800 --only LFM2.5-1.2B-Instruct-Q4_K_M
.venv/bin/python campaign/analyze.py             # tables, and results/campaign/summary.csv
```

- `--device` picks a profile: item counts and which entries of `models.json` apply. Without `--only`, the runner works
  through all of the device's entries, which takes days. It can be stopped and resumed.
- Practical, vision and other variants are entries of their own: `<model>-prac`, `<model>-vqa`, `<model>-prac-t256`.
- To drive a board from another machine, `scripts/deploy_node.sh` or `scripts/deploy_node_docker.sh` sets up the node and
  an SSH tunnel; then add `--remote user@board`.
- The node listens on localhost only. Keep it that way: `/load` starts llama-server with any arguments it is given.
- Tests: `.venv/bin/python -m pytest tests -q` (needs the evaluation data).

To add a model, add an entry to `campaign/models.json`; `estimate.py table --device <device>` says whether it should fit.

## Differences from the published runs

- `campaign/filler.txt`, the text behind the 1k and 4k prompts, is not the one the published runs used. Prompts are cut to
  the same token counts. Speculative decoding depends on the text, so those runs may differ on the long prompts.
- The two entries with a `local` field were converted on our side. Convert and quantise the named Hub model yourself, into
  that directory, to run them.
- Wall-plug metering needs your own meter; its client is not included.

## Licences

The code is MIT, except `slmbench/practical_eval/`, which is adapted from the Berkeley Function-Calling Leaderboard and
Google's IFEval under Apache-2.0 (`LICENSES/Apache-2.0.txt`; changes are noted in the files). The results in
`results/edge/` are CC BY 4.0: credit "SLM-Bench, HiveIntel". Models and datasets keep their own licences and are not
included.
