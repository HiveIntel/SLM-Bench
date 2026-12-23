"""Long-running model campaign: cost workloads and quality tasks for every model in
campaign/models.json, on one device. Resumable; re-reads models.json between models.

    python campaign/campaign.py run --device spark  --node http://127.0.0.1:8800
    python campaign/campaign.py run --device jetson --node http://127.0.0.1:8801 --remote user@board
    python campaign/campaign.py status
    python campaign/campaign.py wait --minutes 120      # returns early when a runner exits

Outputs per device in logs/campaign/<device>/:
  results.jsonl   one row per (model, cost workload | task | meta)
  answers.jsonl   one row per evaluated item, with the raw text
  state.json      per-model status, attempts and timings
  runner.log      progress log
"""
import argparse, json, os, signal, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from slmbench import bench  # noqa: E402
import estimate  # noqa: E402

def VQA_SIZE(n):
    return {t: n for t in bench.vqa.ORDER}


# practical tasks (study "practical", ids "<text id>-prac"): the Spark's items, and the boards' (a prefix of them).
# BFCL cycles its eight categories, so 200 and 48 are whole rounds; CORD has 99 usable receipts.
PRAC_SPARK = {"bfcl": 200, "ifeval": 200, "hotpot": 160, "ocr_receipt": 99, "spider": 200, "mbpp": 200}
PRAC_BOARD = {"bfcl": 48, "ifeval": 50, "hotpot": 40, "ocr_receipt": 40, "spider": 50, "mbpp": 50}


DEFAULTS = {
    "spark": dict(sizes={"arc": 200, "json": 80, "tool": 80, "gsm8k": 150, **VQA_SIZE(120), **PRAC_SPARK}, blocks=2, per_block=3),
    "jetson": dict(sizes={"arc": 60, "json": 30, "tool": 30, "gsm8k": 30, **VQA_SIZE(40), **PRAC_BOARD}, blocks=2, per_block=2),
    "igx": dict(sizes={"arc": 60, "json": 30, "tool": 30, "gsm8k": 30, **VQA_SIZE(40), **PRAC_BOARD}, blocks=2, per_block=2),  # same items as the Jetson
    # a second Orin NX 16 GB and an AGX Orin 64 GB, node in Docker: scripts/deploy_node_docker.sh
    "orin-nx-lab": dict(sizes={"arc": 60, "json": 30, "tool": 30, "gsm8k": 30, **VQA_SIZE(40), **PRAC_BOARD}, blocks=2, per_block=2),
    "agx-orin": dict(sizes={"arc": 60, "json": 30, "tool": 30, "gsm8k": 30, **VQA_SIZE(40), **PRAC_BOARD}, blocks=2, per_block=2),
    # Jetson AGX Thor dev kit (from 11 December; 128 GB, JetPack 7, MAXN), node in Docker, the edge boards' items.
    # vision_env: llama-server's environment for vision models only. On Thor (CUDA 13.2, cuBLAS 13.4, sm_110) a CUDA
    # graph captured in the image encoder breaks it: InternVL crashes in cublasGemmBatchedEx when it batches an odd
    # number of tiles, and Qwen3-VL hangs. Text decoding keeps its graphs; on Thor they change decode speed by at most
    # 1% (InternVL3.5-1B and Qwen3-VL-2B, 13 Dec 2026).
    "thor": dict(sizes={"arc": 60, "json": 30, "tool": 30, "gsm8k": 30, **VQA_SIZE(40), **PRAC_BOARD}, blocks=2, per_block=2,
                 vision_env={"GGML_CUDA_DISABLE_GRAPHS": "1"}),
}
TASK_ORDER = ["arc", "json", "tool", "gsm8k"]
VQA_ORDER = bench.vqa.ORDER            # vision entries (an "mmproj" in models.json) run these instead
PRACTICAL_ORDER = bench.practical.ORDER  # and entries of study "practical" these
# chat entries ("chat": true, through the node's /chat; campaign/models.json tiers 51 and 52):
#   study "practical_fc"     BFCL with the functions as chat-template tools (task bfcl_fc), nothing else
#   study "practical_think"  the practical tasks with thinking off (t0), with a reasoning budget (t256, t1024), or at
#                            another reasoning effort; an entry with "ab_tasks" runs those tasks through /chat and
#                            /generate in alternating blocks instead (the path control)
STUDY_ORDER = {"practical": PRACTICAL_ORDER, "practical_think": PRACTICAL_ORDER, "practical_fc": ["bfcl_fc"]}
IMAGE_MAX_TOKENS = 1024                 # one image budget for every vision model, so image cost compares
MAX_CTX = 8192
CLOSE_ALLOW = 8                         # tokens a thinking-budget cap adds for the reasoning's closing tag and its newlines
PRE_MARGIN_MB = 500                     # the check before the download skips only what misses the guard by more
LLAMA_COMMIT = (ROOT / "campaign/llama_cpp_commit.txt").read_text().strip()[:10]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Runner:
    def __init__(self, a):
        self.a, self.dev = a, a.device
        self.out = ROOT / "logs/campaign" / self.dev
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg = DEFAULTS[self.dev]
        self.state_path = self.out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.lport = a.node.rsplit(":", 1)[-1].split("/")[0]
        self.node = bench.Node(a.node, reconnect=self.reconnect)
        self.stop = False
        signal.signal(signal.SIGTERM, self._sig)
        signal.signal(signal.SIGINT, self._sig)
        # logs/campaign/REQUEUE_<dev>: one model id per line, run again from scratch
        rq = ROOT / "logs/campaign" / f"REQUEUE_{self.dev}"
        if rq.exists():
            for mid in rq.read_text().split():
                self.state[mid] = {"attempts": 0, "status": "pending", "requeued": now()}
                self.log(f"requeued {mid}")
            self.save_state()
            rq.unlink()

    def _sig(self, *_):
        self.log("stop requested; finishing current model")
        self.stop = True

    # ---------------------------------------------------------------- plumbing
    def log(self, msg):
        line = f"{now()} [{self.dev}] {msg}"
        print(line, flush=True)
        with open(self.out / "runner.log", "a") as f:
            f.write(line + "\n")

    def save_state(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    def emit(self, name, row):
        with open(self.out / name, "a") as f:
            f.write(json.dumps(row) + "\n")

    def sh(self, cmd, timeout=7200):
        if self.a.remote:
            cmd = ["ssh", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes", self.a.remote, cmd]
            return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout, cwd=ROOT)

    def reconnect(self):
        if self.a.remote:
            self.log("reconnecting tunnel")
            subprocess.run(["pkill", "-f", f"^ssh .*-L {self.lport}:127.0.0.1:8800"])
            time.sleep(1)
            subprocess.run(["ssh", "-fN", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4", "-o", "ExitOnForwardFailure=yes",
                            "-o", "BatchMode=yes", "-L", f"{self.lport}:127.0.0.1:8800", self.a.remote], timeout=60)
        r = self.sh("cd ~/slm-bench 2>/dev/null || true; curl -sf http://127.0.0.1:8800/health >/dev/null || scripts/node.sh start", timeout=120)
        if r.returncode:
            self.log(f"node start: {r.stdout[-200:]} {r.stderr[-200:]}")

    def restart_node(self):
        r = self.sh("cd ~/slm-bench 2>/dev/null || true; scripts/node.sh restart", timeout=180)
        if "started" not in r.stdout:
            self.log(f"node restart problem: {r.stdout[-300:]} {r.stderr[-300:]}")
        import httpx
        for i in range(60):  # plain client: the node's reconnect hook could start a second node mid-startup
            try:
                r = httpx.get(self.a.node.rstrip("/") + "/health", timeout=10)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            if self.a.remote and i in (8, 25, 45):
                up = self.sh("curl -sf http://127.0.0.1:8800/health >/dev/null", timeout=60).returncode == 0
                if up:  # node is fine on the device, so the tunnel is the problem
                    self.reconnect()
            time.sleep(2)
        raise RuntimeError("node did not come back after restart")

    # ---------------------------------------------------------------- models
    def models(self):
        ms = json.loads((ROOT / "campaign/models.json").read_text())
        ms = sorted(ms, key=lambda m: m.get(f"{self.dev}_rank", 0))  # stable: devices without a rank keep file order
        return [m for m in ms if self.dev in m["devices"] and (not self.a.only or m["id"] in self.a.only)]

    def pending(self):
        for m in self.models():
            st = self.state.get(m["id"], {})
            if st.get("status") in ("done", "load_failed", "skipped_memory", "skipped_disk", "degenerate", "excluded"):
                continue
            if st.get("attempts", 0) >= 2:
                continue
            return m
        return None

    def fetch(self, m):
        """Make the model available to the node; returns the path the node should load.
        An entry with "local" (a directory under models/, e.g. models/local/<model>) was built on this machine
        rather than taken from the Hub: its files, projector included, are loaded in place here and copied to a board."""
        name = Path(m["file"]).name
        local = ROOT / m["local"] if m.get("local") else None
        m = {**m, "id": m.get("files_from", m["id"])}  # entries that share another entry's files share its directory
        if self.a.remote:
            base = "~/slm-bench/models"
            # variants come from their own repo; some (the -MTP builds) share a file name with the first-pass model,
            # and so may a local build: those never take a board's file of the same name
            if not local and len(m["parts"]) == 1 and not m.get("variant_of") and self.sh(f"test -s {base}/{name}").returncode == 0:
                return f"models/{name}"
            d = f"{base}/campaign/{m['id']}"
            free = int((self.sh(f"df --output=avail -B1 {base}/ | tail -1").stdout or "0").strip() or 0) / 1e9
            if free < m["size_gb"] + 5:
                self.log(f"disk low ({free:.1f} GB); clearing old campaign files")
                self.sh(f"rm -rf {base}/campaign/*")
                free = int((self.sh(f"df --output=avail -B1 {base}/ | tail -1").stdout or "0").strip() or 0) / 1e9
                if free < m["size_gb"] + 5:
                    raise MemoryError(f"disk: {free:.1f} GB free")
            if local:  # rsync from here; --partial resumes a copy that was cut off
                self.sh(f"mkdir -p {d}")
                for p in m["parts"]:
                    r = subprocess.run(["rsync", "-a", "--partial", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=20",
                                        str(local / p), f"{self.a.remote}:{d.removeprefix('~/')}/{p}"],
                                       capture_output=True, text=True, timeout=4 * 3600)
                    if r.returncode:
                        raise RuntimeError(f"copy failed: {r.stderr[-300:]}")
                return f"models/campaign/{m['id']}/{m['parts'][0]}"
            cmds = [f"mkdir -p {d}"]
            for p in m["parts"]:
                url = f"https://huggingface.co/{m['repo']}/resolve/main/{p}"
                cmds.append(f"mkdir -p \"$(dirname {d}/{p})\"; [ -s {d}/{p} ] || {{ curl -sSfL --http1.1 --retry 8 --retry-delay 15 -C - -o {d}/{p}.part '{url}' && mv {d}/{p}.part {d}/{p}; }}")
            r = self.sh(" && ".join(cmds), timeout=4 * 3600)
            if r.returncode:
                raise RuntimeError(f"download failed: {r.stderr[-300:]}")
            return f"models/campaign/{m['id']}/{m['parts'][0]}"
        if local:
            if not (local / m["parts"][0]).is_file():
                raise FileNotFoundError(f"local build missing: {local / m['parts'][0]}")
            return str(local / m["parts"][0])
        legacy = ROOT / "models" / name
        if len(m["parts"]) == 1 and not m.get("variant_of") and legacy.exists():
            return str(legacy)
        from huggingface_hub import hf_hub_download
        d = ROOT / "models/campaign" / m["id"]
        for p in m["parts"]:
            for attempt in range(5):
                try:
                    hf_hub_download(m["repo"], p, local_dir=d)
                    break
                except Exception as e:
                    if attempt == 4:
                        raise
                    self.log(f"download retry {p}: {e}")
                    time.sleep(30)
        return str(d / m["parts"][0])

    def cleanup(self, m):
        if self.a.remote:
            fid = m.get("files_from", m["id"])
            done = ("done", "load_failed", "skipped_memory", "skipped_disk", "degenerate", "excluded")
            later = [x["id"] for x in self.models() if x["id"] != m["id"] and x.get("files_from", x["id"]) == fid
                     and self.state.get(x["id"], {}).get("status") not in done and self.state.get(x["id"], {}).get("attempts", 0) < 2]
            if later:  # another entry of this run loads the same files next
                self.log(f"    files kept for {later[0]}")
                return
            self.sh(f"rm -rf ~/slm-bench/models/campaign/{fid}")

    # ---------------------------------------------------------------- one model
    def run_model(self, m):
        mid = m["id"]
        st = self.state.setdefault(mid, {})
        st["attempts"] = st.get("attempts", 0) + 1
        st.update(status="running", started=now())
        self.save_state()
        base = {"device": self.dev, "model": mid, "repo": m["repo"], "file": m["file"], "arch": m["arch"], "params_b": m["params_b"],
                "active_b": m["active_b"], "size_gb": m["size_gb"], "created": m["created"], "tier": m["tier"], "llama_cpp": LLAMA_COMMIT,
                **{k: m[k] for k in ("variant_of", "quant", "rep", "base_model", "study", "sizes", "power_mode", "local", "parent", "chat", "think_budget",
                                          "template_kwargs") if k in m}}
        if m.get("mmproj"):
            base.update(vision=True, mmproj=m["mmproj"]["file"], image_max_tokens=m.get("image_max_tokens", IMAGE_MAX_TOKENS))
        env = self.cfg.get("vision_env", {}) if m.get("mmproj") else {}
        if env:
            base["server_env"] = env
        if m.get("power_mode"):  # the mode as the board reports it, and its GPU clock cap
            base["power_mode_seen"] = self.power_mode()
            f = self.sh("cat /sys/class/devfreq/*.gpu/max_freq 2>/dev/null | head -1", timeout=60).stdout.strip()
            base["gpu_max_freq_hz"] = int(f) if f.isdigit() else None
        t0 = time.time()
        self.log(f"=== {mid} ({m['size_gb']} GB, {m['arch']}) attempt {st['attempts']}")
        need, need_est = estimate.need_flat_mb(m), self.estimates(m)
        free = self.lacks_memory(need)
        if free is not None:  # the guard below would skip it too, after a download of every file
            st.update(status="skipped_memory", detail=f"free {free:.0f} MB < need {need:.0f} MB, before the download")
            self.log(st["detail"])
            return
        path = self.fetch(m)
        srv_extra = list(m.get("server_extra", []))
        if m.get("draft"):  # a separate draft model for speculative decoding, fetched into the same directory
            srv_extra += ["-md", self.fetch({**m, **m["draft"], "parts": [m["draft"]["file"]], "variant_of": m.get("variant_of") or "draft"}),
                          "-ngld", "999"]
        if m.get("mmproj"):  # the vision projector, from the model's repo unless the entry names another
            mp = m["mmproj"]
            # models that attend to the image non-causally (Gemma 3, Gemma 4 12B and 26B) need the whole image in
            # one ubatch, and llama-server quietly cuts the image budget to n_ubatch (512 by default): a ubatch as
            # large as the budget keeps it the same for every vision model
            base["ubatch"] = max(512, base["image_max_tokens"])
            srv_extra += ["--mmproj", self.fetch({**m, "repo": mp.get("repo", m["repo"]), "parts": [mp["file"]],
                                                  "variant_of": m.get("variant_of") or "mmproj"}),
                          "--image-max-tokens", str(base["image_max_tokens"]), "-ub", str(base["ubatch"])]
        t_dl = time.time() - t0
        health = self.restart_node()
        chat, budget = bool(m.get("chat")), m.get("think_budget")
        if chat and "chat" not in health.get("features", []):  # the board still runs a node from before /chat
            st["attempts"] -= 1
            st.update(status="pending", detail="node has no /chat endpoint")
            self.log("node has no /chat endpoint (old code on the board): runner stops")
            self.stop = True
            return
        if chat:  # the conditions a comparison must share: recorded, not assumed
            base["power_mode_seen"] = self.power_mode()
        mem0 = health["free_mem_mb"]
        if mem0 < need:  # estimate.need_flat_mb: the files, 8% and 900 MB, and 500 MB for a vision projector
            st.update(status="skipped_memory", detail=f"free {mem0:.0f} MB < need {need:.0f} MB")
            self.log(st["detail"])
            self.cleanup(m)
            return
        if chat and need_est and mem0 < need_est:  # for chat entries the KV-aware estimate decides too
            st.update(status="skipped_memory", detail=f"free {mem0:.0f} MB < need {need_est:.0f} MB with its context")
            self.log(st["detail"])
            self.cleanup(m)
            return
        n_ctx = MAX_CTX
        load, err = None, None
        # no host-RAM prompt cache or context checkpoints: nothing reuses them (cache_prompt is off) and on the
        # 16 GB Jetson the default 8 GiB cache got llama-server OOM-killed (Qwen3.5-9B, 1 Dec 21:25)
        srv = ["-np", "1", "--cache-ram", "0", "--ctx-checkpoints", "0", *srv_extra]
        for extra in (srv, srv + ["--flash-attn", "auto"], srv + ["--flash-attn", "off"]):
            try:
                load = self.node.post("/load", {"model_path": path, "n_ctx": n_ctx, "extra_args": extra, **({"env": env} if env else {})})
                break
            except Exception as e:
                err = str(e)
                self.log(f"load failed with {extra}: {err[:200]}")
        if load is None:
            st.update(status="load_failed", detail=err[:500])
            self.emit("results.jsonl", {**base, "kind": "meta", "status": "load_failed", "error": err[:500], "time": time.time()})
            self.node.post("/unload", {})
            self.cleanup(m)
            return
        if (m.get("mmproj") and not load.get("multimodal")) or load.get("env", {}) != env:  # an older node drops either quietly
            err = ("node loaded the model without image support" if m.get("mmproj") and not load.get("multimodal")
                   else "node ignored the server environment")
            st.update(status="load_failed", detail=err)
            self.emit("results.jsonl", {**base, "kind": "meta", "status": "load_failed", "error": err, "time": time.time()})
            self.node.post("/unload", {})
            self.cleanup(m)
            return
        h1 = self.node.get("/health")
        if load.get("n_ctx") and load["n_ctx"] < n_ctx:
            self.log(f"context capped at {load['n_ctx']} by the model; long-prompt workloads shrink to fit")
            n_ctx = load["n_ctx"]
        kw = {**bench.TEMPLATE_KWARGS, **m.get("template_kwargs", {})}  # Qwen4 rejects enable_thinking=false with effort low
        if budget is not None:  # a reasoning budget: thinking on, and none of the off settings
            kw = dict(m.get("template_kwargs") or {"enable_thinking": True})
        # does it reason even with thinking disabled? probe five ARC items
        think = m["think"]
        if not think and budget is None:
            probe = bench.items_arc(5)
            prompts = [self.node.template(it["messages"], kw) for it in probe]
            outs = [self.node.gen(p, 64) for p in prompts]
            empty = sum(1 for o in outs if o["stop_reason"] == "limit" and not bench.visible(o["text"]))
            # some models reason in plain text, with no think tags: count answers cut off before any label
            unanswered = sum(1 for o, it in zip(outs, probe)
                             if o["stop_reason"] == "limit" and bench.score_arc(o["text"], it["gold"], it["labels"])[1] is None)
            if empty >= 2 or unanswered >= 3:
                think = True
                self.log(f"reasoning detected despite enable_thinking=false ({empty}/5 empty, {unanswered}/5 cut off unanswered at 64 tokens); using thinking budgets")
        cm = {"think": bool(think or budget is not None), "budget": budget} if chat else None
        if chat and not m.get("ab_tasks"):  # unmetered: what the server does with this model's tools or budget
            why = self.chat_probe(m, base, kw, budget)
            if why:  # nothing to measure: no tool parser for this template, or a budget the server does not apply
                st.update(status="excluded", detail=why)
                self.log(f"    excluded: {why}")
                self.emit("results.jsonl", {**base, "kind": "meta", "status": "excluded", "error": why, "time": time.time()})
                self.node.post("/unload", {})
                self.cleanup(m)
                return
        if m.get("cost", True):
            cost = bench.run_cost(self.node, n_ctx, warmup=1, blocks=self.cfg["blocks"], per_block=self.cfg["per_block"], kwargs=kw, log=self.log)
            for r in cost:
                self.emit("results.jsonl", {**base, "kind": "cost", **r, "time": time.time()})
        else:
            # the model's cost workloads are its parent entry's: two short replies as warm-up, then a row whose time
            # opens the first task's wall window
            for it in bench.items_arc(2):
                if chat:
                    self.node.chat(it["messages"], 16, kw, budget=budget)
                else:
                    self.node.gen(self.node.template(it["messages"], kw), 16)
            self.emit("results.jsonl", {**base, "kind": "start", "time": time.time()})
        h2 = self.node.get("/health")
        order = VQA_ORDER if m.get("mmproj") else m.get("ab_tasks") or STUDY_ORDER.get(m.get("study"), TASK_ORDER)
        sizes = {**self.cfg["sizes"], **m.get("sizes", {}), **m.get("sizes_by_device", {}).get(self.dev, {})}
        sizes.setdefault("bfcl_fc", sizes["bfcl"])  # the tool-calling task runs the strict task's items
        chat_rows, answer_cap = [], {}
        for task in order:  # a stop request still finishes the model
            items = bench.ALL_TASKS[task](sizes[task])
            answer_cap.update({it["id"]: it["max_tokens"] for it in items})
            if budget is not None:  # one cap for the reply: the budget, its closing tag, and the task's answer budget
                for it in items:
                    it["max_tokens"] = budget + CLOSE_ALLOW + it["max_tokens"]
            elif think:
                for it in items:
                    it["max_tokens"] = min(2048, max(1024, int(it["max_tokens"] * 3.2)))
            if m.get("ab_tasks"):  # the path control: each block through /chat and /generate, the order alternating
                self.run_ab(mid, base, task, items, kw, cm)
                continue
            summ, per = bench.run_task(self.node, items, kwargs=kw, chat=cm)
            for p in per:
                self.emit("answers.jsonl", {"device": self.dev, "model": mid, **p})
            chat_rows += per if chat else []
            over = [p["id"] for p in per if (p["prompt_tokens"] or 0) + p["max_tokens"] > n_ctx]
            if over:
                self.log(f"    {task}: {len(over)} items whose prompt and cap exceed the context of {n_ctx}: {over[:5]}")
            self.emit("results.jsonl", {**base, "kind": "task", "think": think, **summ, "time": time.time()})
            if summ.get("degenerate"):
                self.log(f"    {task}: degenerate output (every item filled its budget with nothing usable); task cut short")
            jpc = f"{summ['j_per_correct']:.1f}" if summ["j_per_correct"] else "-"
            self.log(f"    {task:6s} {summ['correct']}/{summ['n']} acc={summ['accuracy']:.2f} trunc={summ['truncated']} "
                     f"tok={summ['gen_tokens']} E={summ['energy_j']:.0f}J J/item={summ['j_per_item']:.2f} J/correct={jpc} wall={summ['wall_s']:.0f}s")
        meta = {**base, "kind": "meta", "status": "done", "think": think, "n_ctx": n_ctx, "server_args": extra,
                "load_time_s": load["load_time_s"], "backend_rss_mb": h2.get("backend_rss_mb"),
                "free_mem_before_mb": mem0, "free_mem_loaded_mb": h1["free_mem_mb"], "free_mem_after_cost_mb": h2["free_mem_mb"],
                "footprint_mb": mem0 - min(h1["free_mem_mb"], h2["free_mem_mb"]), "idle_w": health.get("idle_w"),
                "need_mb": round(need), "need_est_mb": need_est,
                "temp_start_c": health.get("temp_c"), "download_s": t_dl, "model_wall_s": time.time() - t0, "time": time.time()}
        self.emit("results.jsonl", meta)
        if chat_rows:  # after the last task row: outside every energy episode and every task's wall window
            try:
                self.token_counts(mid, chat_rows, answer_cap)
            except Exception as e:
                self.log(f"    token counts failed: {type(e).__name__}: {str(e)[:200]}")
        self.node.post("/unload", {})
        self.cleanup(m)
        st.update(status="done", finished=now(), wall_s=round(time.time() - t0), think=think)
        self.log(f"=== {mid} done in {(time.time() - t0) / 60:.1f} min")

    # ---------------------------------------------------------------- chat entries
    def run_ab(self, mid, base, task, items, kw, cm, block_size=10):
        """The path control: every block of a task through /chat and through /generate, back to back, the order
        alternating from block to block. Rows go to ab.jsonl with their path, and one "ab" result row per path."""
        per = {"chat": [], "generate": []}
        for b in range((len(items) + block_size - 1) // block_size):
            for path in (("chat", "generate") if b % 2 == 0 else ("generate", "chat")):
                _, rows = bench.run_task(self.node, items, kwargs=kw, chat=cm if path == "chat" else None, blocks=[b], block_size=block_size)
                for p in rows:
                    self.emit("ab.jsonl", {"device": self.dev, "model": mid, **p, "path": path})
                per[path] += rows
        for path, rows in per.items():
            n, e = len(rows) or 1, sum(p["energy_j"] for p in rows)
            self.emit("results.jsonl", {**base, "kind": "ab", "task": task, "path": path, "n": n, "correct": sum(p["correct"] for p in rows),
                                        "partial": sum(p["partial"] for p in rows) / n, "gen_tokens": sum(p["gen_tokens"] or 0 for p in rows),
                                        "prompt_tokens": sum(p["prompt_tokens"] or 0 for p in rows), "wall_s": sum(p["wall_s"] for p in rows),
                                        "energy_j": e, "j_per_item": e / n, "time": time.time()})
            self.log(f"    {task:6s} {path:8s} {sum(p['correct'] for p in rows)}/{n} tok={sum(p['gen_tokens'] or 0 for p in rows)} J/item={e / n:.2f}")

    def chat_probe(self, m, base, kw, budget):
        """Before a chat entry's tasks, outside every measurement: one row in chat_probe.jsonl saying what the server
        does for this model. Returns a reason to leave the entry out, or None.
          tools    the template's advertised capabilities (/props), then one single-call and one parallel-call BFCL
                   item with `verbose`: the chat format, whether a grammar was built, whether the tool text reached
                   the prompt, and how many calls the parser returned. A request the server refuses (no parser for
                   the template) leaves the entry out.
          budget   one HotpotQA item at a 64-token budget with `verbose`: the true token list beside the counts
                   token_counts() will estimate, and whether reasoning was closed and an answer followed. If the
                   reply runs past the budget with its reasoning still open, the server did not apply the budget
                   to this template and the entry is left out."""
        P = bench.practical
        row = {"device": self.dev, "model": m["id"], "time": time.time()}
        why = None
        try:
            row["caps"] = self.node.get("/props").get("chat_template_caps")
        except Exception as e:
            row["caps_error"] = str(e)[:200]
        if m.get("study") == "practical_fc":
            its = P.items_bfcl_fc(8)
            for name, it in (("single", its[0]), ("parallel", its[2])):
                try:
                    r = self.node.chat(it["messages"], it["max_tokens"], kw, tools=it["tools"], verbose=True)
                except Exception as e:
                    row[name] = {"error": str(e)[:300]}
                    why = why or f"the server refused a tools request ({name}): {str(e)[:160]}"
                    continue
                gs = (r.get("verbose") or {}).get("generation_settings") or {}
                prompt = (r.get("verbose") or {}).get("prompt") or ""
                row[name] = {"chat_format": gs.get("chat_format"), "grammar_chars": len(gs.get("grammar") or ""), "grammar_lazy": gs.get("grammar_lazy"),
                             "tool_in_prompt": it["tools"][0]["function"]["name"] in prompt, "prompt_tokens": r["prompt_tokens"],
                             "calls": len(r.get("tool_calls") or []), "finish": r.get("finish_reason"), "raw": (r.get("raw") or "")[:400],
                             "correct": bool(P.score(it, P.chat_text(r))[0])}
                if not row[name]["tool_in_prompt"]:
                    why = why or "the chat template does not render the tools: the model never sees them"
        elif budget is not None:
            it = P.items_hotpot(1)[0]
            b, cap = min(budget, 64), min(budget, 64) + CLOSE_ALLOW + it["max_tokens"]
            try:
                r = self.node.chat(it["messages"], cap, kw, budget=b, verbose=True)
                rec = P.chat_record(P.chat_text(r, think=True, budget=b))
                ans = P.final_answer(rec)
                tk = self.node.post("/tokenize", {"texts": [rec["raw"], rec["reasoning"], ans or ""]})["counts"]
                v = r.get("verbose") or {}
                row["budget"] = {"budget": b, "cap": cap, "gen_tokens": r["gen_tokens"], "true_tokens": len(v.get("tokens") or []),
                                 "stop_type": v.get("stop_type"), "finish": r.get("finish_reason"), "raw_tokens": tk[0], "reasoning_tokens": tk[1],
                                 "answer_tokens": tk[2], "answered": ans is not None, "raw_tail": rec["raw"][-200:],
                                 "chat_format": (v.get("generation_settings") or {}).get("chat_format")}
                if ans is None and r.get("finish_reason") == "length":
                    why = f"reasoning still open after a {b}-token budget and a cap of {cap}: the server applies no budget to this template"
            except Exception as e:
                row["budget"] = {"error": str(e)[:300]}
                why = f"the budget probe failed: {str(e)[:160]}"
        if why:
            row["excluded"] = why
        self.emit("chat_probe.jsonl", row)
        return why

    def token_counts(self, mid, rows, answer_cap, batch=40):
        """tokens.jsonl: for each chat reply, the tokens of its raw text, its reasoning and its final answer, by the
        loaded model's tokenizer. These are estimates beside the exact total (gen_tokens, from the server's
        timings): diff = gen_tokens - raw_tokens - end_token is 0 when the reply is fully accounted for. An answer
        longer than the task's normal answer budget also gets its text cut to that budget (answer_cut)."""
        P = bench.practical
        recs = [(p, P.chat_record(p["text"]) or {}) for p in rows]
        texts, cuts = [], []
        for p, rec in recs:
            texts += [rec.get("raw") or "", rec.get("reasoning") or "", P.final_answer(rec) or ""]
            cuts += [None, None, answer_cap.get(p["id"])]
        counts, cut_texts = [], []
        for i in range(0, len(texts), batch):
            r = self.node.post("/tokenize", {"texts": texts[i:i + batch], "cut": cuts[i:i + batch]})
            counts += r["counts"]
            cut_texts += r["cut_texts"]
        for k, (p, rec) in enumerate(recs):
            end = 1 if p.get("finish") in ("stop", "tool_calls") else 0
            self.emit("tokens.jsonl", {"device": self.dev, "model": mid, "id": p["id"], "task": p["task"], "gen_tokens": p["gen_tokens"],
                                       "raw_tokens": counts[3 * k], "reasoning_tokens": counts[3 * k + 1], "answer_tokens": counts[3 * k + 2],
                                       "end_token": end, "diff": (p["gen_tokens"] or 0) - counts[3 * k] - end,
                                       "answer_cap": answer_cap.get(p["id"]), "answer_cut": cut_texts[3 * k + 2], "time": time.time()})

    # ---------------------------------------------------------------- estimates (campaign/estimate.py)
    def estimates(self, m):
        """Logs what the run is expected to take; returns the KV-aware memory estimate for the meta row, MB or None.
        Only a note beside the run: nothing here may stop it."""
        try:
            est = estimate.need_est_mb(m, MAX_CTX)
            (tps, b1), (wall, b2) = estimate.est_decode_tps(m, self.dev), estimate.est_wall_s(m, self.dev)
            self.log(f"    expect {f'{est:.0f} MB' if est else 'no memory estimate'}, "
                     + (f"{tps:.1f} tok/s ({b1}), " if tps else "") + (f"about {wall / 60:.0f} min ({b2})" if wall else "no run time estimate"))
            return round(est) if est else None
        except Exception as e:
            self.log(f"    no estimate: {type(e).__name__}: {e}")
            return None

    def lacks_memory(self, need):
        """Before the download: the board's free memory in MB if it misses `need` by more than PRE_MARGIN_MB, else
        None. A low first reading is taken again after a node restart, which is how the guard after the download
        reads it; within the margin the download goes ahead and that guard decides."""
        try:
            if self.node.get("/health")["free_mem_mb"] + PRE_MARGIN_MB >= need:
                return None
            free = self.restart_node()["free_mem_mb"]
            return free if free + PRE_MARGIN_MB < need else None
        except Exception as e:
            self.log(f"    memory not checked before the download: {type(e).__name__}: {e}")
            return None

    # ---------------------------------------------------------------- power mode (Jetson power study)
    def power_mode(self):
        """The board's nvpmodel mode name (e.g. MAXN, 25W), or None where there is no nvpmodel."""
        out = self.sh("nvpmodel -q 2>/dev/null | head -1", timeout=60).stdout.strip()
        return out.split(":", 1)[1].strip() if out.startswith("NV Power Mode:") else None

    def ensure_power(self, m):
        """True when the board is in the entry's power mode. Switches itself where `sudo -n nvpmodel` is allowed
        (a sudoers rule for nvpmodel only); otherwise the user switches and the runner waits."""
        want = m["power_mode"]
        if self.power_mode() == want:
            return True
        r = self.sh(f"sudo -n /usr/sbin/nvpmodel -m {m['power_mode_id']} < /dev/null", timeout=120)
        cur = self.power_mode()
        if cur == want:
            self.log(f"power mode switched to {want}")
            time.sleep(30)  # let clocks and rails settle before the next model is metered
            return True
        if getattr(self, "_waiting_for", None) != want:
            self.log(f"waiting for power mode {want} (now {cur}): run `sudo nvpmodel -m {m['power_mode_id']}` on the board"
                     + (f"; sudo said: {r.stderr.strip()[-120:]}" if r.returncode else ""))
            self._waiting_for = want
        return False

    def run(self):
        self.log(f"runner start pid={os.getpid()} node={self.a.node} remote={self.a.remote} llama.cpp={LLAMA_COMMIT}")
        (self.out / "runner.pid").write_text(str(os.getpid()))
        while not self.stop:
            flag = ROOT / "logs/campaign" / f"RESTART_{self.dev}"
            if flag.exists():  # supervisor relaunches with the current code
                flag.unlink()
                self.log("restart requested between models")
                break
            m = self.pending()
            if m is None:
                self.log("queue empty")
                break
            if m.get("power_mode") and not self.ensure_power(m):
                for _ in range(60):  # no attempt spent; poll the mode once a minute, still stoppable
                    if self.stop or flag.exists():
                        break
                    time.sleep(1)
                continue
            self._waiting_for = None
            try:
                self.run_model(m)
            except Exception as e:
                st = self.state.setdefault(m["id"], {})
                st.update(status="failed", detail=f"{type(e).__name__}: {e}"[:500], finished=now())
                self.log(f"FAILED {m['id']}: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
                self.emit("results.jsonl", {"device": self.dev, "model": m["id"], "kind": "meta", "status": "failed", "error": str(e)[:500], "time": time.time()})
                try:
                    self.node.post("/unload", {})
                except Exception:
                    pass
                if isinstance(e, MemoryError):
                    st["status"] = "skipped_disk"
            self.save_state()
        self.log("runner exit")


def status():
    for d in DEFAULTS:
        p = ROOT / "logs/campaign" / d / "state.json"
        if not p.exists():
            continue
        st = json.loads(p.read_text())
        ms = [m for m in json.loads((ROOT / "campaign/models.json").read_text()) if d in m["devices"]]
        cnt = {}
        for m in ms:
            s = st.get(m["id"], {}).get("status", "pending")
            cnt[s] = cnt.get(s, 0) + 1
        pidf = ROOT / "logs/campaign" / d / "runner.pid"
        alive = pidf.exists() and Path(f"/proc/{pidf.read_text().strip()}").exists()
        running = [k for k, v in st.items() if v.get("status") == "running"]
        print(f"{d}: {cnt} runner={'alive' if alive else 'stopped'} current={running}")


def wait(minutes):
    """Block until the time is up or a runner process exits (for supervision)."""
    pids = {}
    for d in DEFAULTS:
        pidf = ROOT / "logs/campaign" / d / "runner.pid"
        if pidf.exists():
            pids[d] = pidf.read_text().strip()
    end = time.time() + minutes * 60
    while time.time() < end:
        dead = [d for d, p in pids.items() if not Path(f"/proc/{p}").exists()]
        if dead:
            print(f"runner exited: {dead}")
            break
        time.sleep(20)
    status()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--device", choices=list(DEFAULTS), required=True)
    r.add_argument("--node", required=True)
    r.add_argument("--remote", default=None)
    r.add_argument("--only", nargs="*", default=None)
    sub.add_parser("status")
    w = sub.add_parser("wait")
    w.add_argument("--minutes", type=float, default=120)
    a = ap.parse_args()
    if a.cmd == "run":
        Runner(a).run()
    elif a.cmd == "status":
        status()
    else:
        wait(a.minutes)
