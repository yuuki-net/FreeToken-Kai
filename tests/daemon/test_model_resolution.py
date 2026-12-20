"""A profile's model must be something ft serve can open.

A bare folder name is read as a Hugging Face repo id, and the engine dies at load with a hub 401 --
which is what a profile saved before this check did. Resolution happens when a profile is saved AND
again on start/switch, so an old profile (or ``ft daemon start``, or curl) cannot get past it either.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from freetoken.daemon.app import build_app
from freetoken.daemon.logring import LogRing
from freetoken.webui.models import resolve_model


def _model_dir(root, name):
    d = root / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"architectures": ["X"], "model_type": "x"}))
    (d / "model.safetensors").write_bytes(b"0" * 16)
    return d


@pytest.fixture
def models(tmp_path, monkeypatch):
    root = tmp_path / "models"
    _model_dir(root, "Ornith-1.5-35B-A3B-NVFP4")
    _model_dir(root, "gpt-oss-20b")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # so ~/models cannot leak the real machine in
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("FREETOKEN_MODELS_DIRS", str(root))
    return root


def test_the_q2_gguf_next_to_a_flash_next_checkpoint_is_its_expert_tier_not_a_model(models):
    from freetoken.webui.models import list_models

    flash = _model_dir(models, "Qwen3.8-Flash-Next-NVFP4")
    (flash / "config.json").write_text(json.dumps({"architectures": ["X"], "model_type": "qwen4_exp"}))
    g = models / "Qwen3.8-Flash-Next-GSQ-RCO-GGUF" / "Q2_0"
    g.mkdir(parents=True)
    (g / "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf").write_bytes(b"0")
    (g / "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf").write_bytes(b"0")
    listed = {m["name"]: m for m in list_models()}
    assert "Qwen3.8-Flash-Next-GSQ-RCO-GGUF" not in listed  # the GGUF folder is not a model
    assert listed["Qwen3.8-Flash-Next-NVFP4"]["expert_gguf"].endswith("Q2_0-00001-of-00002.gguf")
    assert "expert_gguf" not in listed["Ornith-1.5-35B-A3B-NVFP4"]


def test_bare_name_resolves_to_the_local_folder(models):
    assert resolve_model("Ornith-1.5-35B-A3B-NVFP4") == str(models / "Ornith-1.5-35B-A3B-NVFP4")


def test_paths_and_repo_ids_pass_through(models, tmp_path):
    assert resolve_model(str(models / "gpt-oss-20b")) == str(models / "gpt-oss-20b")
    assert resolve_model("openai/gpt-oss-120b") == "openai/gpt-oss-120b"  # a repo id is ft serve's problem


@pytest.mark.parametrize("bad", ["", "   ", "no-such-model", "/definitely/not/here"])
def test_unusable_models_are_refused(models, bad):
    with pytest.raises(ValueError):
        resolve_model(bad)


def test_unknown_name_error_lists_what_is_there(models):
    with pytest.raises(ValueError, match="gpt-oss-20b"):
        resolve_model("gpt-oss-20B")  # case matters: it is a folder name


@pytest.fixture
def gguf(models):
    d = models / "Qwen4-35B-A3B-GSQ-RCO-GGUF"
    d.mkdir()
    for name, size in (("Q-Q3_K-00001-of-00002.gguf", 3), ("Q-Q3_K-00002-of-00002.gguf", 4), ("mmproj-Q-BF16.gguf", 9)):
        (d / name).write_bytes(b"0" * size)
    return d


def test_a_gguf_model_is_listed_by_its_file(gguf):
    from freetoken.webui.models import list_models

    entry = next(m for m in list_models() if m.get("kind") == "gguf")  # one: no second shard, no vision tower
    assert entry["value"] == str(gguf / "Q-Q3_K-00001-of-00002.gguf")
    assert (entry["name"], entry["size_bytes"]) == ("Q-Q3_K", 7)
    assert sum(m.get("kind") == "gguf" for m in list_models()) == 1


@pytest.mark.parametrize("given", [
    "{d}/Q-Q3_K-00001-of-00002.gguf", "{d}/Q-Q3_K-00002-of-00002.gguf", "{d}", "{d}/",
    "Q-Q3_K", "Q-Q3_K-00001-of-00002.gguf", "Qwen4-35B-A3B-GSQ-RCO-GGUF",
])
def test_every_way_to_name_a_gguf_resolves_to_the_file_ft_serve_opens(gguf, given):
    assert resolve_model(given.format(d=gguf)) == str(gguf / "Q-Q3_K-00001-of-00002.gguf")


def test_gguf_files_that_are_not_a_model_are_refused(gguf):
    with pytest.raises(ValueError, match="vision tower"):
        resolve_model(str(gguf / "mmproj-Q-BF16.gguf"))
    with pytest.raises(ValueError, match="no GGUF file"):
        resolve_model(str(gguf / "missing.gguf"))
    (gguf / "Q-Q3_K-00001-of-00002.gguf").unlink()
    with pytest.raises(ValueError, match="first shard"):
        resolve_model(str(gguf / "Q-Q3_K-00002-of-00002.gguf"))
    with pytest.raises(ValueError, match="no model in"):
        resolve_model(str(gguf))


def test_a_folder_of_several_ggufs_asks_for_the_file(gguf):
    (gguf / "Q-Q4_K.gguf").write_bytes(b"0")
    with pytest.raises(ValueError, match="Q-Q4_K.gguf"):
        resolve_model(str(gguf))
    with pytest.raises(ValueError, match="more than one"):
        resolve_model(gguf.name)
    assert resolve_model("Q-Q4_K") == str(gguf / "Q-Q4_K.gguf")


def test_a_folder_with_other_weights_or_converted_from_a_gguf_stays_a_folder(models):
    (models / "gpt-oss-20b" / "extra.gguf").write_bytes(b"0")
    assert resolve_model("gpt-oss-20b") == str(models / "gpt-oss-20b")
    ftw = models / "converted"
    ftw.mkdir()
    (ftw / "source_metadata.gguf").write_bytes(b"0")
    assert resolve_model(str(ftw)) == str(ftw)


def test_an_expert_tier_at_the_top_of_its_folder_is_still_not_a_model(models):
    from freetoken.webui.models import list_models

    flash = _model_dir(models, "Qwen3.8-Flash-Next-NVFP4")
    (flash / "config.json").write_text(json.dumps({"architectures": ["X"], "model_type": "qwen4_exp"}))
    g = models / "Qwen3.8-Flash-Next-GGUF"
    g.mkdir()
    (g / "Qwen3.8-Flash-Next-Q2_0.gguf").write_bytes(b"0")
    assert not any(m.get("kind") == "gguf" for m in list_models())


def test_a_gguf_profile_is_saved_and_edited_as_the_file(gguf, tmp_path):
    from freetoken.daemon.profiles import ProfileStore

    store = ProfileStore(str(tmp_path / "profiles.json"))
    saved = store.put("q", str(gguf), 1919, ["--dtype", "float16"])
    assert saved["model"] == str(gguf / "Q-Q3_K-00001-of-00002.gguf")
    assert store.put("q", saved["model"], 1919, saved["args"])["model"] == saved["model"]


def test_no_recommended_settings_for_a_gguf(gguf):
    from freetoken.webui.recommend import recommend

    with pytest.raises(ValueError, match="GGUF"):
        recommend(str(gguf))


class _Manager:
    def __init__(self):
        self.started = None

    def status(self):
        return {"running": False, "port": None}

    def current_pid(self):
        return None

    def serve_args(self):
        return []

    def start(self, model, port, args, api_key=None):
        self.started = (model, port, args)
        return {"pid": 1, "model": model, "port": port}


@pytest.fixture
def client(models):
    manager = _Manager()
    app = build_app(
        manager=manager, ring=LogRing(), probe=None, footprint_fn=lambda pid: {},
        lifecycle_pool=ThreadPoolExecutor(1), proxy_pool=ThreadPoolExecutor(1), default_serve_port=1919,
    )
    return TestClient(app), manager


def test_start_resolves_a_bare_name_before_spawning(client, models):
    c, manager = client
    r = c.post("/engine/start", json={"model": "gpt-oss-20b", "port": 1919, "args": ["--moe-collect-stats"]})
    assert r.status_code == 200, r.text
    assert manager.started == (str(models / "gpt-oss-20b"), 1919, ["--moe-collect-stats"])


def test_start_refuses_a_model_that_is_not_there(client):
    c, manager = client
    r = c.post("/engine/start", json={"model": "not-here", "port": 1919})
    assert r.status_code == 400
    assert "not-here" in r.json()["detail"]
    assert manager.started is None


def test_the_benchmark_refuses_a_gguf_before_it_starts_anything(gguf, tmp_path, monkeypatch):
    from freetoken.webui.tuner import TuneJob

    started = []
    monkeypatch.setattr(TuneJob, "start", lambda self, *a, **k: started.append(a) or {})
    app = build_app(
        manager=_Manager(), ring=LogRing(), probe=None, footprint_fn=lambda pid: {},
        lifecycle_pool=ThreadPoolExecutor(1), proxy_pool=ThreadPoolExecutor(1), default_serve_port=1919,
        console=True, console_cache_dir=str(tmp_path / "console"),
    )
    c = TestClient(app, base_url="http://127.0.0.1:1901", client=("127.0.0.1", 50000))
    r = c.post("/tune/start", json={"model": str(gguf)})
    assert r.status_code == 400 and "GGUF" in r.json()["detail"]
    assert started == []
