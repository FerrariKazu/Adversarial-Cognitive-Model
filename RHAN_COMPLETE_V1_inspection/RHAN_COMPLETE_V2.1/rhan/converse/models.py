"""Chat-model adapters for the conversation layer (WP02).

All adapters are lazy: importing this module never loads weights or touches the
network.  Every model revision is a full 40-character commit hash.  Real weights
are NOT exercised in CI.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence

from ..controller.adapter import HFCausalLMAdapter, strip_reasoning as _strip_reasoning


class ChatModel(Protocol):
    def generate(self, messages: Sequence[Dict[str, str]], max_new_tokens: int = 256) -> str: ...


@dataclass
class ChatModelSpec:
    key: str
    model_id: str
    revision: str
    adapter: str = "hf"  # "hf" or "gguf"
    recommended: bool = False
    notes: str = ""
    filename: Optional[str] = None
    enable_thinking: Optional[bool] = None


# Real pins (verified 2026-12-17 from the Hub; Apache-2.0 per card metadata).
QWEN_05B_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
SMOLLM2_360M_REV = "a10cc1512eabd3dde888204e902eca88bddb4951"
NANBEIGE_GGUF_REPO = "Nanbeige/Nanbeige4.3-3B-GGUF"
NANBEIGE_GGUF_REV = "fe50591c889c2beeb957f0bc39a9bec23783846f"
NANBEIGE_GGUF_FILE = "Nanbeige4.3-3B-Q4_K_M.gguf"

_REV40 = re.compile(r"^[0-9a-fA-F]{40}$")


def _require_pinned(revision: str) -> str:
    if not isinstance(revision, str) or not _REV40.match(revision):
        raise ValueError("revision must be a full 40-character hex commit hash")
    return revision


def _offline_env(flag: bool = False) -> bool:
    if flag:
        return True
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        if str(os.environ.get(k, "")).strip().lower() in ("1", "true", "yes", "on"):
            return True
    return False


def strip_reasoning(text: str) -> str:
    """Strip a reasoning block; an unclosed block yields an empty reply (no half-thought)."""
    try:
        return _strip_reasoning(text)
    except Exception:
        return ""


class ScriptedChatModel:
    def __init__(self, outputs, name: str = "scripted"):
        self.outputs = list(outputs)
        self.name = name
        self._idx = 0

    def generate(self, messages, max_new_tokens=256):
        if self._idx < len(self.outputs):
            out = self.outputs[self._idx]
            self._idx += 1
            return str(out)
        return ""


class HFChatAdapter:
    """Transformers chat adapter.  Reuses ``HFCausalLMAdapter`` loading, chat template,
    device/dtype placement and thinking switch; text-only, greedy decoding (no temperature)."""

    def __init__(self, model_id: str, revision: str, *, device: Optional[str] = None,
                 max_new_tokens: int = 256, trust_remote_code: bool = False,
                 local_files_only: bool = False, enable_thinking: Optional[bool] = None,
                 dtype: Optional[str] = None):
        if trust_remote_code:
            raise ValueError("trust_remote_code is not allowed")
        self.revision = _require_pinned(revision)
        self.model_id = model_id
        self.device = device or "cpu"
        self.max_new_tokens = max_new_tokens
        self.local_files_only = bool(local_files_only)
        self.enable_thinking = enable_thinking
        self.dtype = dtype
        self._backend = None

    def _load(self):
        if self._backend is not None:
            return
        self._backend = HFCausalLMAdapter(
            self.model_id, self.revision, device=self.device, dtype=self.dtype,
            local_files_only=self.local_files_only or _offline_env(),
            use_chat_template=True, json_prefill=False, enable_thinking=self.enable_thinking,
        )

    def generate(self, messages, max_new_tokens: Optional[int] = None) -> str:
        self._load()
        import torch
        base = self._backend
        tok, model, device = base.tok, base.model, base.device
        msgs = [dict(m) for m in messages]
        if base._templated():
            kw = {} if base.enable_thinking is None else {"enable_thinking": bool(base.enable_thinking)}
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        else:
            # Base models without a chat template get plain content blocks (not "role: content").
            text = "\n\n".join(str(m.get("content", "")) for m in msgs)
        ids = tok(text, return_tensors="pt", add_special_tokens=not base._templated()).to(device)
        n = int(max_new_tokens if max_new_tokens is not None else self.max_new_tokens)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=n, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return strip_reasoning(text)


class LlamaCppChatAdapter:
    """GGUF chat adapter via optional ``llama-cpp-python``.  Downloads ONE pinned file
    with ``hf_hub_download``, then uses ``create_chat_completion`` (greedy)."""

    def __init__(self, repo_id: str, revision: str, filename: Optional[str] = None, *,
                 model_path: Optional[str] = None, n_ctx: int = 2048,
                 local_files_only: bool = False, enable_thinking: bool = False,
                 max_new_tokens: int = 256, **kw: Any):
        if model_path is None and not filename:
            raise ValueError("GGUF adapter needs a filename or a local model_path")
        if model_path is None:
            self.revision = _require_pinned(revision)
        else:
            self.revision = revision
        self.repo_id = repo_id
        self.filename = filename
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.local_files_only = bool(local_files_only)
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens
        self.kw = kw
        self._llm = None
        self._resolved_path = None

    def _resolve_path(self) -> str:
        if self.model_path:
            return str(self.model_path)
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            self.repo_id, self.filename, revision=self.revision,
            local_files_only=self.local_files_only or _offline_env(),
        )
        return str(path)

    def _load(self):
        if self._llm is not None:
            return
        try:
            from llama_cpp import Llama
        except Exception as e:  # noqa: BLE001
            from ..core.errors import DependencyUnavailable
            raise DependencyUnavailable("llama-cpp-python is required for LlamaCppChatAdapter") from e
        path = self._resolve_path()
        self._resolved_path = path
        self._llm = Llama(model_path=path, n_ctx=self.n_ctx, **self.kw)

    def generate(self, messages, max_new_tokens: Optional[int] = None) -> str:
        self._load()
        n = int(max_new_tokens if max_new_tokens is not None else self.max_new_tokens)
        # llama-cpp-python (<=0.3.x) has no chat_template_kwargs, so the ChatML prompt is built
        # here and the thinking switch is explicit: thinking OFF pre-closes an empty <think>
        # block (what the model's own template does for enable_thinking=false).  The BOS token
        # is <|im_start|>, so the prompt must not start with a second one.
        parts = ["<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"]) for m in messages]
        prompt = "".join(parts) + "<|im_start|>assistant\n"
        prompt += "<think>\n" if self.enable_thinking else "<think>\n\n</think>\n\n"
        if prompt.startswith("<|im_start|>"):
            prompt = prompt[len("<|im_start|>"):]
        out = self._llm.create_completion(
            prompt, max_tokens=n, temperature=0.0, stop=["<|im_end|>"],
        )
        content = (out.get("choices") or [{}])[0].get("text", "") or ""
        if self.enable_thinking:
            content = "<think>\n" + content
        return strip_reasoning(content)


CHAT_MODELS: Dict[str, ChatModelSpec] = {
    "qwen2.5-0.5b": ChatModelSpec(
        key="qwen2.5-0.5b", model_id="Qwen/Qwen2.5-0.5B-Instruct", revision=QWEN_05B_REV,
        adapter="hf", recommended=False, notes="floor model"),
    "smollm2": ChatModelSpec(
        key="smollm2", model_id="HuggingFaceTB/SmolLM2-360M-Instruct", revision=SMOLLM2_360M_REV,
        adapter="hf", recommended=False, notes=""),
    "nanbeige": ChatModelSpec(
        key="nanbeige", model_id=NANBEIGE_GGUF_REPO, revision=NANBEIGE_GGUF_REV,
        adapter="gguf", recommended=False, filename=NANBEIGE_GGUF_FILE,
        enable_thinking=False, notes="Q4_K_M GGUF; thinking off by default; strip reasoning"),
}


def make_chat_model(spec: ChatModelSpec, *, offline: bool = False, device: Optional[str] = None):
    """Construct an adapter from a spec.  Refuses an unpinned revision."""
    _require_pinned(spec.revision)
    if spec.adapter == "hf":
        return HFChatAdapter(spec.model_id, spec.revision, device=device,
                             local_files_only=offline, enable_thinking=spec.enable_thinking)
    if spec.adapter == "gguf":
        return LlamaCppChatAdapter(spec.model_id, spec.revision, spec.filename,
                                   local_files_only=offline,
                                   enable_thinking=bool(spec.enable_thinking) if spec.enable_thinking is not None else False)
    raise ValueError(f"unknown adapter {spec.adapter!r}")
