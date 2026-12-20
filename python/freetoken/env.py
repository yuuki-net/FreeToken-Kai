from __future__ import annotations

import os
from functools import partial
from typing import Callable, Generic, TypeVar


class BaseEnv:
    def _init(self, name: str) -> None:
        raise NotImplementedError


T = TypeVar("T")


class EnvVar(BaseEnv, Generic[T]):
    def __init__(self, default_value: T, fn: Callable[[str], T]):
        self.value = default_value
        self.fn = fn
        super().__init__()

    def _init(self, name: str) -> None:
        env_value = os.getenv(name)
        if env_value is not None:
            try:
                self.value = self.fn(env_value)
            except Exception:
                pass

    def __bool__(self):
        return self.value

    def __str__(self):
        return str(self.value)


_TO_BOOL = lambda x: x.lower() in ("1", "true", "yes")


def _PARSE_MEM_BYTES(mem: str) -> int:
    mem = mem.strip().upper()
    if not mem[-1].isalpha():
        return int(mem)
    if mem.endswith("B"):
        mem = mem[:-1]
    UNIT_MAP = {"K": 1024, "M": 1024**2, "G": 1024**3}
    return int(float(mem[:-1]) * UNIT_MAP[mem[-1]])


ENV_PREFIX = "FREETOKEN_"
EnvInt = partial(EnvVar[int], fn=int)
EnvFloat = partial(EnvVar[float], fn=float)
EnvBool = partial(EnvVar[bool], fn=_TO_BOOL)
EnvOption = partial(EnvVar[bool | None], fn=_TO_BOOL, default_value=None)
EnvMem = partial(EnvVar[int], fn=_PARSE_MEM_BYTES)
EnvStr = partial(EnvVar[str], fn=str)


class EnvClassSingleton:
    _instance: EnvClassSingleton | None = None

    # shell
    SHELL_MAX_TOKENS = EnvInt(2048)
    # None = unset -> resolved from the model's generation_config.json sampling defaults
    # (sglang's sampling_defaults='model'); set the env var to override.
    SHELL_TOP_K = EnvInt(None)
    SHELL_TOP_P = EnvFloat(None)
    SHELL_TEMPERATURE = EnvFloat(None)

    # backend runtime
    FLASHINFER_USE_TENSOR_CORES = EnvOption()
    DISABLE_OVERLAP_SCHEDULING = EnvBool(False)
    PYNCCL_MAX_BUFFER_SIZE = EnvMem(1024**3)
    # PyNCCL symmetric window: 1 = always register, 0 = never register, unset = auto (full NVLink only)
    PYNCCL_SYMMETRIC = EnvOption()
    # GatedDeltaNet recurrent (SSM) state dtype: float32 (default) | bfloat16 | float16; --mamba-ssm-cache-dtype overrides it.
    # fp32 matches the Qwen3.x configs (mamba_ssm_dtype); fp16/bf16 halves the GDN state
    # pool at some precision cost on the long recurrence (mirrors SGLang's mamba_ssm_dtype).
    MAMBA_SSM_DTYPE = EnvStr("float32")
    # Stall diagnostics, in seconds (<= 0 turns one off). ADMISSION: the head of the prefill
    # queue has been refused this long. RANK_WAIT: a gloo send/recv between ranks has blocked
    # this long -- keep it above the longest prefill chunk, which the other rank may be running.
    # Both repeat every max(threshold, 60 s) while the condition lasts.
    ADMISSION_WARN_SECONDS = EnvFloat(30.0)
    RANK_WAIT_WARN_SECONDS = EnvFloat(60.0)
    # How long a rank that reaches a startup collective early waits for the others (seconds);
    # loading can leave the ranks minutes apart (distributed/rendezvous.py).
    RANK_JOIN_TIMEOUT_SECONDS = EnvFloat(3600.0)
    # --pp-size: how long a gloo send/recv between the ranks may block while serving (seconds)
    # before gloo gives up and the server stops. A rank that died is seen at once ("Connection
    # closed by peer") whatever this is; it only bounds a rank that is alive but not answering,
    # which RANK_WAIT_WARN_SECONDS already reports. The group used to carry
    # --distributed-timeout (60 s) here, and a step on one rank that ran past a minute (reported
    # once, on a first request after a start) took the server down.
    RANK_WAIT_TIMEOUT_SECONDS = EnvFloat(86400.0)
    # DFlash taps of Qwen3.8-Flash-Next / Qwen4 targets: 1 = via the next layer's attention mix, 0 = stream mean, unset = by model
    DFLASH_TAP_VIA_ATTN_MIX = EnvOption()
    # aux-stream branches in captured graphs (shared expert, QSA indexer): 1 = parallel, 0 = serial, unset = serial on ROCm, parallel elsewhere
    AUX_STREAM_PARALLEL = EnvOption()
    # Triton top-k / top-p sampling launch: cooperative | plain | single; unset = plain on ROCm, cooperative elsewhere.
    # plain assumes one sampling process per GPU: two processes spinning on partial grids can hang each other.
    SAMPLING_LAUNCH = EnvStr("")

    def __new__(cls):
        # single instance
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        for attr_name in dir(self):
            if attr_name.startswith("_"):
                continue
            attr_value = getattr(self, attr_name)
            assert isinstance(attr_value, BaseEnv)
            attr_value._init(f"{ENV_PREFIX}{attr_name}")


ENV = EnvClassSingleton()
