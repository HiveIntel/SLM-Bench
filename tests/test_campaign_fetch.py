"""campaign.py fetch(): models built on this machine (an entry's "local") never come from the Hub or a board's file."""
import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("campaign", Path(__file__).parents[1] / "campaign/campaign.py")
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


def runner(remote=None, sh=None):
    r = object.__new__(campaign.Runner)          # no state files, node or signal handlers
    r.a, r.dev = SimpleNamespace(remote=remote), "thor"
    r.log = lambda *_: None
    r.sh = sh or (lambda cmd, timeout=0: pytest.fail(f"unexpected shell call: {cmd}"))
    return r


def entry(tmp_path):
    (tmp_path / "Qwen3.5-4B-Q4_K_M.gguf").write_bytes(b"gguf")
    (tmp_path / "mmproj-Qwen3.5-4B-F16.gguf").write_bytes(b"proj")
    return {"id": "Qwen3.5-4B-Q4_K_M-local-vqa", "repo": "Qwen/Qwen3.5-4B", "file": "Qwen3.5-4B-Q4_K_M.gguf",
            "parts": ["Qwen3.5-4B-Q4_K_M.gguf"], "size_gb": 2.74, "local": str(tmp_path)}


def test_local_build_loads_in_place(tmp_path):
    m = entry(tmp_path)
    r = runner()
    assert r.fetch(m) == str(tmp_path / "Qwen3.5-4B-Q4_K_M.gguf")
    # the projector, fetched as the runner does: the entry's "local" carries over
    mp = r.fetch({**m, "parts": ["mmproj-Qwen3.5-4B-F16.gguf"], "variant_of": "mmproj"})
    assert mp == str(tmp_path / "mmproj-Qwen3.5-4B-F16.gguf")
    with pytest.raises(FileNotFoundError):
        r.fetch({**m, "parts": ["missing.gguf"]})


def test_local_build_is_copied_to_a_board(tmp_path, monkeypatch):
    m = entry(tmp_path)
    calls, copies = [], []

    def sh(cmd, timeout=0):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="900000000000\n" if cmd.startswith("df") else "", stderr="")

    def run(cmd, **kw):
        copies.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(campaign.subprocess, "run", run)
    path = runner("thor@board", sh).fetch(m)
    assert path == "models/campaign/Qwen3.5-4B-Q4_K_M-local-vqa/Qwen3.5-4B-Q4_K_M.gguf"
    assert not any(c.startswith("test -s") for c in calls)    # a board's same-named Hub file is never taken
    assert not any("curl" in c for c in calls)
    (cmd,) = copies
    assert cmd[0] == "rsync" and cmd[-2] == str(tmp_path / "Qwen3.5-4B-Q4_K_M.gguf")
    assert cmd[-1] == "thor@board:slm-bench/models/campaign/Qwen3.5-4B-Q4_K_M-local-vqa/Qwen3.5-4B-Q4_K_M.gguf"
