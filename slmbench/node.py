"""The per-device daemon of the benchmark.

Wraps a llama-server subprocess and meters every generate call with the NVML
sampler. Same API on every device; only the backend and power source differ.

    POST /load      {model_path, n_ctx, n_gpu_layers, alias}
    POST /unload
    POST /generate  {prompt, max_tokens, temperature, top_p, seed, n_probs, stop, ignore_eos, episode, agent}
    POST /template  {messages, chat_template_kwargs} -> {prompt}  (unmetered)
    POST /chat      {messages, tools, chat_template_kwargs, max_tokens, reasoning_budget_tokens, episode, ...}
                    llama-server's chat endpoint, metered like /generate: the server renders the template (and the
                    tools), applies the reasoning budget and parses the reply into content, reasoning and tool calls
    POST /tokenize  {texts} -> {counts}   (unmetered)
    GET  /props     the backend's /props: chat template capabilities  (unmetered)
    POST /episode/start {episode}      one counter read; episode-level energy, immune to short-call quantisation
    POST /episode/end   {episode}      -> EnergyReport for the whole episode
    GET  /health
    GET  /telemetry  (server-sent events, one power sample per line)

Every generate call is appended to logs/calls.jsonl as one JSON record. 
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import time
import uuid
from pathlib import Path
from typing import Optional

import httpx
import psutil
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .energy_meter import PowerSampler, measure

ROOT = Path(__file__).resolve().parent.parent
LLAMA_SERVER = Path(os.environ.get("LLAMA_SERVER", ROOT / "third_party/llama.cpp/build/bin/llama-server"))
LOG_DIR = Path(os.environ.get("SLMBENCH_LOG_DIR", ROOT / "logs"))
DEVICE_ID = os.environ.get("SLMBENCH_DEVICE_ID", socket.gethostname())
BACKEND_PORT = int(os.environ.get("LLAMA_PORT", "8081"))
SAMPLE_INTERVAL = float(os.environ["SLMBENCH_SAMPLE_INTERVAL"]) if "SLMBENCH_SAMPLE_INTERVAL" in os.environ else None
IDLE_SECONDS = float(os.environ.get("SLMBENCH_IDLE_SECONDS", "3.0"))

app = FastAPI(title="node", version="0.1")
sampler = PowerSampler(interval_s=SAMPLE_INTERVAL)   # backend auto-detected, see power.py
state: dict = {"proc": None, "model": None, "alias": None, "loaded_at": None, "load_time_s": None, "n_ctx": None}
episodes: dict = {}   # episode id -> (e0, t0, disturbed)
LOG_DIR.mkdir(parents=True, exist_ok=True)
CALL_LOG = LOG_DIR / "calls.jsonl"


class LoadReq(BaseModel):
    model_path: str
    alias: Optional[str] = None
    n_ctx: int = 4096
    n_gpu_layers: int = 999
    extra_args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)  # added to llama-server's environment (e.g. GGML_CUDA_DISABLE_GRAPHS)


class GenReq(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.95
    seed: int = -1
    n_probs: int = 1          # logprob of the sampled token; >1 adds alternatives
    stop: list[str] = Field(default_factory=list)
    ignore_eos: bool = False  # force exactly max_tokens; used for cost-model sweeps
    episode: Optional[str] = None
    agent: Optional[str] = None
    role: Optional[str] = None
    multimodal_data: Optional[list[str]] = None  # base64 images, one per media marker in the prompt (see /template)


def _backend_prompt(req: GenReq):
    """The prompt as llama-server's /completion takes it: text, or text with its images."""
    return {"prompt_string": req.prompt, "multimodal_data": req.multimodal_data} if req.multimodal_data else req.prompt


def _backend_proc() -> Optional[psutil.Process]:
    p = state["proc"]
    if p is None or p.poll() is not None:
        return None
    try:
        return psutil.Process(p.pid)
    except psutil.NoSuchProcess:
        return None


def _rss_mb() -> float:
    pr = _backend_proc()
    if pr is None:
        return 0.0
    try:
        return pr.memory_info().rss / 1e6
    except psutil.Error:
        return 0.0


@app.on_event("startup")
async def _startup():
    sampler.start()
    # idle baseline before anything is loaded; two counter reads IDLE_SECONDS apart
    await asyncio.get_event_loop().run_in_executor(None, sampler.measure_idle, IDLE_SECONDS)


@app.on_event("shutdown")
async def _shutdown():
    await _unload()
    sampler.stop()


async def _wait_ready(timeout_s: float = 600.0):
    t0 = time.monotonic()
    async with httpx.AsyncClient() as c:
        while time.monotonic() - t0 < timeout_s:
            if state["proc"].poll() is not None:
                raise HTTPException(500, f"llama-server exited with code {state['proc'].returncode}")
            try:
                r = await c.get(f"http://127.0.0.1:{BACKEND_PORT}/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
    raise HTTPException(504, "llama-server did not become ready")


@app.post("/load")
async def load(req: LoadReq):
    if not LLAMA_SERVER.exists():
        raise HTTPException(500, f"llama-server not found at {LLAMA_SERVER}")
    path = Path(req.model_path)
    if not path.exists():
        raise HTTPException(404, f"model not found: {path}")
    await _unload()
    cmd = [str(LLAMA_SERVER), "-m", str(path), "--port", str(BACKEND_PORT), "--host", "127.0.0.1",
           "-c", str(req.n_ctx), "-ngl", str(req.n_gpu_layers), "--metrics", "--no-webui",
           "--flash-attn", "on", *req.extra_args]
    t0 = time.monotonic()
    log = open(LOG_DIR / "llama-server.log", "ab")
    state["proc"] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **req.env} if req.env else None)
    await _wait_ready()
    n_ctx = req.n_ctx
    try:  # llama-server caps -c at the model's training context; report what it actually allocated
        async with httpx.AsyncClient() as c:
            n_ctx = (await c.get(f"http://127.0.0.1:{BACKEND_PORT}/props", timeout=5.0)).json()["default_generation_settings"]["n_ctx"]
    except Exception:
        pass
    state.update(model=str(path), alias=req.alias or path.stem, loaded_at=time.time(),
                 load_time_s=time.monotonic() - t0, n_ctx=n_ctx, multimodal="--mmproj" in req.extra_args)
    return {"ok": True, "alias": state["alias"], "load_time_s": state["load_time_s"], "resident_mem_mb": _rss_mb(), "n_ctx": n_ctx,
            "multimodal": state["multimodal"], "env": req.env}


async def _unload():
    p = state["proc"]
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
    state.update(proc=None, model=None, alias=None, loaded_at=None, load_time_s=None, n_ctx=None, multimodal=False)


@app.post("/unload")
async def unload():
    await _unload()
    return {"ok": True}


class TemplateReq(BaseModel):
    messages: list[dict]
    chat_template_kwargs: dict = Field(default_factory=dict)


@app.post("/template")
async def template(req: TemplateReq):
    """Render messages with the loaded model's chat template (unmetered)."""
    if _backend_proc() is None:
        raise HTTPException(409, "no model loaded")
    async with httpx.AsyncClient(timeout=60.0) as c:
        r = await c.post(f"http://127.0.0.1:{BACKEND_PORT}/apply-template", json=req.model_dump())
    if r.status_code != 200:
        raise HTTPException(502, f"backend error {r.status_code}: {r.text[:500]}")
    return {"prompt": r.json()["prompt"]}


@app.post("/generate")
async def generate(req: GenReq):
    if _backend_proc() is None:
        raise HTTPException(409, "no model loaded")
    payload = {
        "prompt": _backend_prompt(req), "n_predict": req.max_tokens, "temperature": req.temperature,
        "top_p": req.top_p, "seed": req.seed, "n_probs": req.n_probs, "stop": req.stop,
        "ignore_eos": req.ignore_eos, "stream": False, "cache_prompt": False,
    }
    call_id = uuid.uuid4().hex
    rss_before = _rss_mb()
    peak_rss = rss_before
    in_episode = req.episode is not None and req.episode in episodes
    async with httpx.AsyncClient(timeout=600.0) as c:
        with measure(sampler, use_counter=not in_episode) as m:
            t_send = time.monotonic()
            r = await c.post(f"http://127.0.0.1:{BACKEND_PORT}/completion", json=payload)
            t_recv = time.monotonic()
            peak_rss = max(peak_rss, _rss_mb())
    if r.status_code != 200:
        raise HTTPException(502, f"backend error {r.status_code}: {r.text[:500]}")
    out = r.json()
    tim = out.get("timings", {})
    probs = out.get("completion_probabilities", [])
    tokens, logprobs = [], []
    for p in probs:
        tokens.append(p.get("token", p.get("content")))
        lp = p.get("logprob")
        if lp is None and "probs" in p and p["probs"]:
            lp = p["probs"][0].get("logprob") or (p["probs"][0].get("prob") and __import__("math").log(p["probs"][0]["prob"]))
        logprobs.append(lp)
    rep = m.report
    rec = {
        "call_id": call_id, "device": DEVICE_ID, "model": state["alias"], "model_path": state["model"],
        "episode": req.episode, "agent": req.agent, "role": req.role, "wall_time": time.time(),
        "prompt_tokens": tim.get("prompt_n"), "gen_tokens": tim.get("predicted_n"),
        "stop_reason": {"eos": "eos", "limit": "limit", "word": "stop_word"}.get(out.get("stop_type"), out.get("stop_type")) if out.get("stop_type")
                       else "eos" if out.get("stopped_eos") else "limit" if out.get("stopped_limit") else "stop_word" if out.get("stopped_word") else "unknown",
        "timing": {
            "wall_s": t_recv - t_send,
            "ttft_s": (tim.get("prompt_ms") or 0) / 1000.0,
            "prefill_tok_s": tim.get("prompt_per_second"),
            "decode_tok_s": tim.get("predicted_per_second"),
            "tpot_s": ((tim.get("predicted_per_token_ms") or 0) / 1000.0),
        },
        "telemetry": {**rep.as_dict(), "rss_mb_before": rss_before, "rss_mb_peak": peak_rss},
        "text": out.get("content", ""),
        "tokens": tokens,
        "logprobs": logprobs,
    }
    with open(CALL_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


class ChatReq(BaseModel):
    messages: list[dict]
    tools: Optional[list[dict]] = None
    chat_template_kwargs: dict = Field(default_factory=dict)
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 0.95
    seed: int = 1
    reasoning_budget_tokens: Optional[int] = None  # None: not sent, the server's default (no budget)
    verbose: bool = False     # probes only: the reply carries the server's __verbose block (prompt, grammar, tokens)
    episode: Optional[str] = None
    agent: Optional[str] = None
    role: Optional[str] = None


@app.post("/chat")
async def chat(req: ChatReq):
    """llama-server's /v1/chat/completions with the decoding settings of /generate: no prompt cache, one
    log-probability per token. `raw` is the generated text as the server emitted it, reasoning and tags included
    (joined pieces: right as text, but not one piece per token, so never a token count)."""
    if _backend_proc() is None:
        raise HTTPException(409, "no model loaded")
    payload = {
        "messages": req.messages, "chat_template_kwargs": req.chat_template_kwargs, "max_tokens": req.max_tokens,
        "temperature": req.temperature, "top_p": req.top_p, "seed": req.seed, "stream": False, "cache_prompt": False,
        "logprobs": True, "top_logprobs": 1,
    }
    if req.tools:
        payload.update(tools=req.tools, tool_choice="auto", parallel_tool_calls=True)
    if req.reasoning_budget_tokens is not None:
        payload["reasoning_budget_tokens"] = req.reasoning_budget_tokens
    if req.verbose:
        payload.update(verbose=True, return_tokens=True)
    call_id = uuid.uuid4().hex
    rss_before = _rss_mb()
    peak_rss = rss_before
    in_episode = req.episode is not None and req.episode in episodes
    async with httpx.AsyncClient(timeout=600.0) as c:
        with measure(sampler, use_counter=not in_episode) as m:
            t_send = time.monotonic()
            r = await c.post(f"http://127.0.0.1:{BACKEND_PORT}/v1/chat/completions", json=payload)
            t_recv = time.monotonic()
            peak_rss = max(peak_rss, _rss_mb())
    if r.status_code != 200:
        raise HTTPException(502, f"backend error {r.status_code}: {r.text[:500]}")
    out = r.json()
    tim = out.get("timings", {})
    ch = (out.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    pieces = ((ch.get("logprobs") or {}).get("content")) or []
    fin = ch.get("finish_reason")
    rep = m.report
    rec = {
        "call_id": call_id, "device": DEVICE_ID, "model": state["alias"], "model_path": state["model"],
        "episode": req.episode, "agent": req.agent, "role": req.role, "wall_time": time.time(), "path": "chat",
        "prompt_tokens": tim.get("prompt_n"), "gen_tokens": tim.get("predicted_n"),
        "stop_reason": {"length": "limit", "stop": "eos", "tool_calls": "eos"}.get(fin, fin or "unknown"), "finish_reason": fin,
        "timing": {
            "wall_s": t_recv - t_send,
            "ttft_s": (tim.get("prompt_ms") or 0) / 1000.0,
            "prefill_tok_s": tim.get("prompt_per_second"),
            "decode_tok_s": tim.get("predicted_per_second"),
            "tpot_s": ((tim.get("predicted_per_token_ms") or 0) / 1000.0),
        },
        "telemetry": {**rep.as_dict(), "rss_mb_before": rss_before, "rss_mb_peak": peak_rss},
        "text": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
        "tool_calls": msg.get("tool_calls") or [], "raw": "".join(p.get("token") or "" for p in pieces),
        "tokens": [p.get("token") for p in pieces], "logprobs": [p.get("logprob") for p in pieces],
    }
    with open(CALL_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if req.verbose:
        rec["verbose"] = out.get("__verbose")
    return rec


class TokenizeReq(BaseModel):
    texts: list[str]
    cut: Optional[list[Optional[int]]] = None  # per text: also return its first n tokens as text, if it has more


@app.post("/tokenize")
async def tokenize(req: TokenizeReq):
    """Token counts of texts with the loaded model's tokenizer, tags read as special tokens (unmetered).
    cut_texts: for a text with more tokens than its cut, the text of its first `cut` tokens; else None."""
    if _backend_proc() is None:
        raise HTTPException(409, "no model loaded")
    counts, cut_texts = [], []
    async with httpx.AsyncClient(timeout=60.0) as c:
        for i, t in enumerate(req.texts):
            r = await c.post(f"http://127.0.0.1:{BACKEND_PORT}/tokenize", json={"content": t, "add_special": False, "parse_special": True})
            if r.status_code != 200:
                raise HTTPException(502, f"backend error {r.status_code}: {r.text[:500]}")
            ids = r.json()["tokens"]
            counts.append(len(ids))
            n = req.cut[i] if req.cut and i < len(req.cut) else None
            if n is not None and len(ids) > n:
                d = await c.post(f"http://127.0.0.1:{BACKEND_PORT}/detokenize", json={"tokens": ids[:n]})
                if d.status_code != 200:
                    raise HTTPException(502, f"backend error {d.status_code}: {d.text[:500]}")
                cut_texts.append(d.json()["content"])
            else:
                cut_texts.append(None)
    return {"counts": counts, "cut_texts": cut_texts}


@app.get("/props")
async def props():
    if _backend_proc() is None:
        raise HTTPException(409, "no model loaded")
    async with httpx.AsyncClient(timeout=30.0) as c:
        r = await c.get(f"http://127.0.0.1:{BACKEND_PORT}/props")
    if r.status_code != 200:
        raise HTTPException(502, f"backend error {r.status_code}: {r.text[:500]}")
    return r.json()


class EpisodeReq(BaseModel):
    episode: str


@app.post("/episode/start")
async def episode_start(req: EpisodeReq):
    episodes[req.episode] = sampler.read_energy_j()
    return {"ok": True, "episode": req.episode, "t_start": episodes[req.episode][1]}


@app.post("/episode/end")
async def episode_end(req: EpisodeReq):
    if req.episode not in episodes:
        raise HTTPException(404, "unknown episode")
    e0, t0, d0 = episodes.pop(req.episode)
    rep = await asyncio.get_event_loop().run_in_executor(None, sampler.close_window, e0, t0, d0)
    rec = {"episode": req.episode, "device": DEVICE_ID, "wall_time": time.time(), "telemetry": rep.as_dict()}
    with open(LOG_DIR / "episodes.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


@app.get("/health")
async def health():
    s = sampler.latest()
    vm = psutil.virtual_memory()
    return {
        "device": DEVICE_ID, "gpu": sampler.name, "power_backend": sampler.backend.name, "covers": sampler.backend.covers, "model": state["alias"], "model_path": state["model"],
        "backend_alive": _backend_proc() is not None, "n_ctx": state["n_ctx"],
        "temp_c": s.temp_c if s else None, "watts": s.watts if s else None, "clock_mhz": s.clock_mhz if s else None,
        "throttled": s.throttled if s else None,
        "free_mem_mb": vm.available / 1e6, "total_mem_mb": vm.total / 1e6, "backend_rss_mb": _rss_mb(),
        "sample_interval_s": sampler.interval_s, "idle_w": sampler.idle_w,
        "multimodal": state.get("multimodal", False), "features": ["multimodal_data", "chat"],
    }


@app.get("/telemetry")
async def telemetry():
    async def gen():
        last_t = 0.0
        while True:
            s = sampler.latest()
            if s and s.t != last_t:
                last_t = s.t
                yield "data: " + json.dumps({"device": DEVICE_ID, "wall": s.wall, "watts": s.watts, "temp_c": s.temp_c,
                                             "clock_mhz": s.clock_mhz, "throttled": s.throttled}) + "\n\n"
            await asyncio.sleep(sampler.interval_s)
    return StreamingResponse(gen(), media_type="text/event-stream")


def main():
    import uvicorn
    uvicorn.run("slmbench.node:app", host=os.environ.get("SLMBENCH_HOST", "127.0.0.1"),
                port=int(os.environ.get("SLMBENCH_PORT", "8800")), log_level="info")


if __name__ == "__main__":
    main()
