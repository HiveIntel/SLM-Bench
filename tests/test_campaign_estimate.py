"""campaign/estimate.py: GGUF header reading, the memory and speed estimates, and the runner's check before a download."""
import importlib.util
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CAMPAIGN = Path(__file__).parents[1] / "campaign"
sys.path.insert(0, str(CAMPAIGN))
import estimate  # noqa: E402

spec = importlib.util.spec_from_file_location("campaign", CAMPAIGN / "campaign.py")
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


# ---------------------------------------------------------------- GGUF header
def _s(x):
    return struct.pack("<Q", len(x)) + x.encode()


def gguf(kv):
    """A GGUF header with these keys: int -> u32, str -> string, list of int -> u32 array, list of str -> string array,
    list of bool -> bool array."""
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for k, v in kv.items():
        out += _s(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + _s(v)
        elif isinstance(v, list) and v and isinstance(v[0], str):
            out += struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_s(x) for x in v)
        elif isinstance(v, list) and v and isinstance(v[0], bool):
            out += struct.pack("<IIQ", 9, 7, len(v)) + struct.pack(f"<{len(v)}?", *v)
        elif isinstance(v, list):
            out += struct.pack("<IIQ", 9, 4, len(v)) + struct.pack(f"<{len(v)}I", *v)
        else:
            out += struct.pack("<II", 4, v)
    return out


def test_header_keys_and_per_layer_arrays(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(gguf({"general.architecture": "lfm2", "general.name": "x", "lfm2.block_count": 4,
                        "lfm2.embedding_length": 256, "lfm2.attention.head_count": 4,
                        "lfm2.attention.head_count_kv": [0, 2, 0, 2], "lfm2.context_length": 32768,
                        "tokenizer.ggml.tokens": ["a", "b"], "lfm2.attention.key_length": 999}))
    h = estimate.read_header(str(f))
    assert h == {"arch": "lfm2", "block_count": 4, "embedding_length": 256, "head_count": 4,
                 "head_count_kv": [0, 2, 0, 2], "context_length": 32768}      # stops at the tokenizer


def test_header_reads_past_a_tokenizer_written_first(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(gguf({"general.architecture": "llama", "tokenizer.ggml.tokens": ["a"] * 50, "llama.block_count": 2,
                        "llama.attention.head_count": 8, "llama.embedding_length": 512}))
    assert estimate.read_header(str(f))["block_count"] == 2


def test_header_rejects_other_files(tmp_path):
    f = tmp_path / "m.bin"
    f.write_bytes(b"not a model file")
    with pytest.raises(ValueError):
        estimate.read_header(str(f))


# ---------------------------------------------------------------- memory
def test_kv_cache_dense_with_grouped_heads():
    h = {"block_count": 2, "head_count": 16, "head_count_kv": 4, "key_length": 64, "value_length": 64, "embedding_length": 1024}
    assert estimate.kv_mb(h, 1000) == pytest.approx(2 * 4 * 128 * 1000 * 2 / 1e6)
    assert estimate.kv_mb(h, 1000, slots=4) == pytest.approx(4 * estimate.kv_mb(h, 1000))   # each slot its own context


def test_kv_cache_defaults_and_hybrid_layers():
    h = {"block_count": 4, "head_count": 4, "head_count_kv": [0, 2, 0, 2], "embedding_length": 256}
    assert estimate.kv_mb(h, 1000) == pytest.approx(2 * 2 * (64 + 64) * 1000 * 2 / 1e6)     # key = embedding / heads
    assert estimate.kv_mb({"block_count": 2, "head_count": 4, "embedding_length": 256}, 1000) == \
        pytest.approx(2 * 4 * 128 * 1000 * 2 / 1e6)                                          # no GQA: every head
    assert estimate.kv_mb({"arch": "x"}, 1000) is None


def test_kv_cache_sliding_window_and_shared_layers():
    base = {"arch": "gemma3", "block_count": 12, "head_count": 4, "head_count_kv": 1, "key_length": 256, "value_length": 256}
    full = estimate.kv_mb(base, 8192)
    h = {**base, "sliding_window": 1024}                    # gemma3's default: layers 5 and 11 keep the whole context
    swa_cells = 1536                                        # window + one ubatch of 512, a multiple of 256
    assert estimate.kv_mb(h, 8192) == pytest.approx(512 * (2 * 8192 + 10 * swa_cells) * 2 / 1e6)
    assert estimate.kv_mb(h, 1024) == pytest.approx(estimate.kv_mb(base, 1024))              # never above the context
    g4 = {**base, "arch": "gemma4", "sliding_window": 1024, "sliding_window_pattern": [True, True, False] * 4,
          "key_length_swa": 128, "value_length_swa": 128, "shared_kv_layers": 3}
    assert estimate.kv_mb(g4, 8192) == pytest.approx((6 * 256 * swa_cells + 3 * 512 * 8192) * 2 / 1e6)
    assert estimate.kv_mb({**base, "arch": "other", "sliding_window": 1024}, 8192) == full    # layers not named: all full


def test_kv_cache_skips_linear_attention_layers():
    h = {"arch": "qwen35", "block_count": 8, "head_count": 16, "head_count_kv": 4, "key_length": 256, "value_length": 256}
    one = 4 * 512 * 1000 * 2 / 1e6                                         # one attention layer, 1000 cells
    assert estimate.kv_mb(h, 1000) == pytest.approx(2 * one)               # llama.cpp's default: every 4th layer
    assert estimate.kv_mb({**h, "full_attention_interval": 2}, 1000) == pytest.approx(4 * one)
    assert estimate.kv_mb({**h, "recurrent_layers": [True] * 7 + [False]}, 1000) == pytest.approx(one)
    assert estimate.kv_mb({**h, "block_count": 9, "nextn_predict_layers": 1}, 1000) == pytest.approx(3 * one)  # MTP layer
    assert estimate.kv_mb({**h, "arch": "qwen3"}, 1000) == pytest.approx(8 * one)                              # not hybrid


def test_flat_need_is_the_runners_guard():
    m = {"size_gb": 4.0}
    assert estimate.need_flat_mb(m) == 4.0 * 1000 * 1.08 + 900
    assert estimate.need_flat_mb({**m, "draft": {"size_gb": 0.5}}) == 4.5 * 1000 * 1.08 + 900
    assert estimate.need_flat_mb({**m, "mmproj": {"size_gb": 1.0}}) == 5.0 * 1000 * 1.08 + 900 + 500


def test_need_estimate_uses_the_cached_header(monkeypatch):
    m = {"id": "a", "repo": "org/a", "parts": ["a.gguf"], "size_gb": 4.0}
    h = {"block_count": 2, "head_count": 4, "head_count_kv": 4, "key_length": 64, "value_length": 64}
    monkeypatch.setattr(estimate, "_cache", {"org/a/a.gguf": h, "org/b/b.gguf": {"error": "401"}})
    cal = {"overhead_mb": 700, "overhead_vision_mb": 1200}
    kv = estimate.kv_mb(h, 8192)
    assert estimate.need_est_mb(m, cal=cal) == pytest.approx(4000 + kv + 700)
    assert estimate.need_est_mb(m, slots=3, cal=cal) == pytest.approx(4000 + 3 * kv + 700)
    assert estimate.need_est_mb({**m, "mmproj": {"size_gb": 1.0}}, cal=cal) == pytest.approx(5000 + kv + 1200)
    assert estimate.need_est_mb({**m, "repo": "org/b", "parts": ["b.gguf"]}, cal=cal) is None     # header never read
    assert estimate.need_est_mb({**m, "repo": "org/c"}, cal=cal) is None


# ---------------------------------------------------------------- speed and run time
def fleet():
    """Ten dense models on two boards (board b at half a's speed and twice its time) and one sparse model on a."""
    models = {f"m{i}": {"id": f"m{i}", "size_gb": float(i + 1), "params_b": 2.0 * (i + 1), "active_b": None} for i in range(10)}
    models["moe"] = {"id": "moe", "size_gb": 20.0, "params_b": 30.0, "active_b": 3.0}
    models["new"] = {"id": "new", "size_gb": 5.0, "params_b": 8.0, "active_b": None}
    recs = []
    for i in range(10):
        for d, k, t in (("a", 100.0, 60.0), ("b", 50.0, 120.0)):
            recs.append({"device": d, "model": f"m{i}", "status": "done", "decode_tok_s": k / (i + 1), "model_wall_s": t * (i + 1)})
    recs.append({"device": "a", "model": "moe", "status": "done", "decode_tok_s": 25.0, "model_wall_s": 300.0})
    recs.append({"device": "a", "model": "m3", "status": "load_failed"})
    return recs, models


def test_calibration_fits_k_and_board_ratios():
    recs, models = fleet()
    cal = estimate.calibration(recs, models)
    assert cal["K"]["a"] == pytest.approx(100.0) and cal["K"]["b"] == pytest.approx(50.0)
    assert cal["ratio_tps"]["b/a"] == pytest.approx(0.5) and cal["ratio"]["b/a"] == pytest.approx(2.0)
    assert cal["moe_fixed"] == estimate.MOE_FIXED                      # one sparse run is too few to fit A
    assert cal["K"]["thor"] == pytest.approx(273.0 * 0.55)             # a board with no runs: llmfit's default


def test_estimates_prefer_the_entrys_own_runs_on_other_boards():
    recs, models = fleet()
    cal = estimate.calibration(recs, models)
    assert estimate.est_decode_tps(models["moe"], "b", cal) == (pytest.approx(12.5), "1 board")
    assert estimate.est_wall_s(models["moe"], "b", cal) == (pytest.approx(600.0), "1 board")
    tps, basis = estimate.est_decode_tps(models["new"], "b", cal)       # no board ran it: bandwidth
    assert (tps, basis) == (pytest.approx(10.0), "bandwidth")
    wall, basis = estimate.est_wall_s(models["new"], "b", cal)
    assert basis == "bandwidth" and wall == pytest.approx(120.0 * 5)    # as a dense 5 GB model took on b


def test_sparse_models_read_part_of_their_file():
    m = {"size_gb": 20.0, "params_b": 30.0, "active_b": 3.0}
    assert estimate.read_gb(m, 0.1) == pytest.approx(20.0 * (0.1 + 0.9 * 0.1))
    assert estimate.read_gb({"size_gb": 20.0, "params_b": 30.0, "active_b": None}, 0.1) == 20.0
    assert estimate.speculative({"id": "Qwen3.5-4B-MTP-Q4_K_M"}) and estimate.speculative({"id": "x", "draft": {"file": "d"}})
    assert not estimate.speculative({"id": "Qwen3.5-4B-Q4_K_M"})


# ---------------------------------------------------------------- the runner's check before the download
def runner(free, after_restart=None):
    r = object.__new__(campaign.Runner)
    r.a, r.dev, r.logged, r.restarts = SimpleNamespace(remote="u@board"), "igx", [], 0
    r.log = r.logged.append
    r.node = SimpleNamespace(get=lambda path: {"free_mem_mb": free})

    def restart():
        r.restarts += 1
        return {"free_mem_mb": free if after_restart is None else after_restart}
    r.restart_node = restart
    return r


def test_enough_memory_needs_no_restart():
    r = runner(free=20000)
    assert r.lacks_memory(19000) is None and r.restarts == 0
    assert r.lacks_memory(20400) is None and r.restarts == 0            # within the margin: the guard after the download decides


def test_low_memory_is_read_again_after_a_restart():
    r = runner(free=17000)
    assert r.lacks_memory(20000) == 17000 and r.restarts == 1
    r = runner(free=17000, after_restart=21000)                         # a model was still loaded
    assert r.lacks_memory(20000) is None and r.restarts == 1


def test_an_unreachable_node_does_not_skip_the_model():
    r = runner(free=0)
    r.node = SimpleNamespace(get=lambda path: (_ for _ in ()).throw(ConnectionError("down")))
    assert r.lacks_memory(20000) is None and "not checked" in r.logged[-1]


def test_a_model_that_cannot_fit_is_skipped_before_its_download():
    r = runner(free=17000)
    r.state, r.cfg, r.save_state = {}, {}, lambda: None
    r.estimates = lambda m: None
    r.fetch = lambda m: pytest.fail("downloaded a model that cannot fit")
    m = {"id": "big", "repo": "org/big", "file": "big.gguf", "parts": ["big.gguf"], "arch": "qwen35", "params_b": 27.0,
         "active_b": None, "size_gb": 16.56, "created": "2026-01-01", "tier": 0}
    r.run_model(m)
    assert r.state["big"]["status"] == "skipped_memory" and r.state["big"]["attempts"] == 1
    assert "before the download" in r.state["big"]["detail"]
