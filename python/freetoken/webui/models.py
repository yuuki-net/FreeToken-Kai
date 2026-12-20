"""Models present on this host, for the web console's profile editor. stdlib only (the daemon imports it).

A profile's model must be something ``ft serve --model`` can open: a local folder by absolute path (a
bare folder name is taken for a Hugging Face repo id and fails), a ``.gguf`` file (the first shard of a
split one; never its folder), or a repo id already in the Hugging Face cache. Looks in ``~/models`` plus ``$FREETOKEN_MODELS_DIRS`` (``:``-separated) and the HF hub cache."""

from __future__ import annotations

import json
import os
import re

WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt")
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def model_dirs(extra: list[str] | None = None) -> list[str]:
    dirs = [os.path.expanduser("~/models")]
    dirs += [d for d in os.environ.get("FREETOKEN_MODELS_DIRS", "").split(":") if d]
    dirs += list(extra or [])
    seen, out = set(), []
    for d in dirs:
        d = os.path.abspath(os.path.expanduser(d))
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _describe(folder: str) -> dict | None:
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    weights = [n for n in names if n.endswith(WEIGHT_SUFFIXES)]
    if "config.json" not in names and not any(n.endswith(".gguf") for n in names):
        return None
    size = 0
    for n in weights:
        try:
            size += os.stat(os.path.join(folder, n)).st_size  # follows the HF cache's blob symlinks
        except OSError:
            pass
    info: dict = {"size_bytes": size, "weights": len(weights)}
    try:
        with open(os.path.join(folder, "config.json")) as fh:
            cfg = json.load(fh)
        info["architecture"] = (cfg.get("architectures") or [None])[0]
        info["model_type"] = cfg.get("model_type")
        quant = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config") or {}
        info["quant"] = quant.get("quant_method") or quant.get("quant_algo")
        info["max_context"] = cfg.get("max_position_embeddings") or (cfg.get("text_config") or {}).get("max_position_embeddings")
    except (OSError, ValueError, AttributeError):
        pass
    return info if weights else None


def is_gguf(path: str) -> bool:
    return path.endswith(".gguf")


def display_name(value: str) -> str:
    """The last part of a path; a GGUF's without its extension and shard number."""
    name = os.path.basename(value)
    return _SHARD.sub("", name).removesuffix(".gguf")


def gguf_models(folder: str) -> list[str] | None:
    """The GGUF files in this folder that ``--model`` opens: one per model, the first shard of a split
    one, without the vision towers (``mmproj*``). None when the folder itself is the model: it
    holds another weight format, or is a converted checkpoint that carries its source's GGUF metadata."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return None
    if "source_metadata.gguf" in names or any(n.endswith(WEIGHT_SUFFIXES) and not is_gguf(n) for n in names):
        return None
    ggufs = [n for n in names if is_gguf(n)]
    if not ggufs:
        return None
    heads = [n for n in ggufs if "mmproj" not in n.lower() and (not (m := _SHARD.search(n)) or m.group(1) == "00001")]
    return [os.path.join(folder, n) for n in heads]


def _gguf_size(path: str) -> int:
    m = _SHARD.search(path)
    shards = [f"{path[:m.start()]}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, int(m.group(2)) + 1)] if m else [path]
    size = 0
    for p in shards:
        try:
            size += os.stat(p).st_size
        except OSError:
            pass
    return size


def _gguf_entries(files: list[str], source: str) -> list[dict]:
    return [{"value": f, "name": display_name(f), "source": source, "kind": "gguf", "quant": "GGUF", "size_bytes": _gguf_size(f)}
            for f in files]


def _resolve_gguf(path: str) -> str:
    """A ``.gguf`` file somebody named: any shard stands for its first one."""
    if not os.path.isfile(path):
        raise ValueError(f"no GGUF file at {path}")
    if "mmproj" in os.path.basename(path).lower():
        raise ValueError(f"{os.path.basename(path)} is a vision tower, not a model; give the model's own .gguf (the tower next to it is found by itself)")
    m = _SHARD.search(path)
    if m and m.group(1) != "00001":
        first = f"{path[:m.start()]}-00001-of-{m.group(2)}.gguf"
        if not os.path.isfile(first):
            raise ValueError(f"{os.path.basename(path)} is one shard of a split GGUF and the first shard is not next to it")
        return first
    return path


def _resolve_gguf_folder(folder: str, files: list[str]) -> str:
    if len(files) == 1:
        return files[0]
    if not files:
        raise ValueError(f"no model in {folder}: its GGUF files are vision towers or later shards")
    raise ValueError(f"{folder} holds more than one GGUF model; give one of the files: {', '.join(os.path.basename(f) for f in files)}")


def q2_gguf_for(path: str) -> str | None:
    """The Q2_0 GGUF of this checkpoint's experts, when one sits next to it: a sibling directory
    whose name starts with the checkpoint's own (its quantization suffix dropped) and contains
    "GGUF", holding ``*Q2_0*.gguf`` (shard 1 of a split). None when there is none. The GGUF is
    not a model -- ``ft serve --model`` stays the checkpoint -- it is the expert tier the profile
    editor offers for it (``--moe-expert-gguf``, docs/gguf.md)."""
    path = os.path.normpath(path)
    base = os.path.basename(path)
    stem = base
    for suffix in ("-NVFP4", "-FP8", "-MXFP4", "-AWQ", "-GPTQ", "-bf16", "-BF16"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    parent = os.path.dirname(path)
    try:
        siblings = sorted(os.listdir(parent))
    except OSError:
        return None
    for d in siblings:
        full = os.path.join(parent, d)
        if d == base or not d.startswith(stem) or "GGUF" not in d.upper() or not os.path.isdir(full):
            continue
        for root, _, files in os.walk(full):
            hits = sorted(f for f in files if f.endswith(".gguf") and "Q2_0" in f.upper() and ("-00001-of-" in f or "-of-" not in f))
            if hits:
                return os.path.join(root, hits[0])
    return None


def resolve_model(value: str, extra_dirs: list[str] | None = None) -> str:
    """What to hand ``ft serve --model``, or ValueError explaining why this one cannot work.

    A bare folder name (``Ornith-1.5-35B-A3B-NVFP4``) is what a person types and what ft serve reads as
    a Hugging Face repo id -- it then fails at load with a 401 from the hub. Resolve it against the
    local model directories instead, and only give up when nothing there matches."""
    value = os.path.expanduser((value or "").strip()).rstrip("/")
    if not value:
        raise ValueError("model is required")
    if os.path.isabs(value):
        if is_gguf(value) and not os.path.isdir(value):
            return _resolve_gguf(value)
        if not os.path.isdir(value):
            raise ValueError(f"no model folder at {value}")
        files = gguf_models(value)
        return value if files is None else _resolve_gguf_folder(value, files)
    if "/" in value:  # org/name: a Hugging Face repo id, left to ft serve
        return value
    local = [m for m in list_models(extra_dirs) if m["value"].startswith("/")]
    matches = [m["value"] for m in local if value in _names(m)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        known = ", ".join(sorted(m["name"] for m in local)) or "(none)"
        raise ValueError(
            f"no model folder named {value!r}; a bare name is read as a Hugging Face repo id and fails at load. "
            f"Give the folder path or one of: {known}"
        )
    raise ValueError(f"{value!r} matches more than one model folder; give the full path")


def _names(entry: dict) -> tuple[str, ...]:
    """What a person may call this model: its name, and for a GGUF also the file's and its folder's."""
    path = entry["value"]
    if entry.get("kind") != "gguf":
        return (os.path.basename(path),)
    return entry["name"], os.path.basename(path), os.path.basename(os.path.dirname(path))


def _hf_cache() -> str:
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(home, "hub")


def list_models(extra_dirs: list[str] | None = None) -> list[dict]:
    """Each entry's ``value`` is what ``--model`` takes: a folder, a repo id, or with ``kind: "gguf"`` a file."""
    out = []
    for root in model_dirs(extra_dirs):
        try:
            entries = sorted(os.listdir(root))
        except OSError:
            continue
        for name in entries:
            path = os.path.join(root, name)
            if not os.path.isdir(path):
                continue
            files = gguf_models(path)
            if files is not None:
                out += _gguf_entries(files, root)
                continue
            info = _describe(path)
            if info:
                entry = {"value": path, "name": name, "source": root, **info}
                gguf = q2_gguf_for(path) if info.get("model_type") == "qwen4_exp" else None
                if gguf:
                    entry["expert_gguf"] = gguf  # the Q2_0 expert tier next to it (--moe-expert-gguf)
                out.append(entry)
    cache = _hf_cache()
    try:
        repos = sorted(os.listdir(cache))
    except OSError:
        repos = []
    for repo in repos:
        if not repo.startswith("models--"):
            continue
        snaps = os.path.join(cache, repo, "snapshots")
        try:
            revs = sorted(os.listdir(snaps), key=lambda r: os.stat(os.path.join(snaps, r)).st_mtime, reverse=True)
        except OSError:
            continue
        for rev in revs:
            snap = os.path.join(snaps, rev)
            files = gguf_models(snap)
            if files:  # ft serve opens a GGUF by its file, not by the repo it came from
                out += _gguf_entries(files, "Hugging Face キャッシュ")
                break
            info = _describe(snap) if files is None else None
            if info:
                repo_id = repo[len("models--"):].replace("--", "/")
                out.append({"value": repo_id, "name": repo_id, "source": "Hugging Face キャッシュ", **info})
                break
    tiers = {m.get("expert_gguf") for m in out}  # a checkpoint's expert tier is offered with the checkpoint
    return [m for m in out if m["value"] not in tiers]
