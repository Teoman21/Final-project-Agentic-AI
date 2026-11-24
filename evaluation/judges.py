# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# Task 4 (experiments and evaluation). Owner: Harshit.
"""LLM judges with a disk cache and a rate limiter.

Every scored number in the project (MechSuits ASR and collapse, AgentHarm refusals and semantic
checks) goes through `Judge.complete(system, user)`. Two backends:

  gemini   Google Gemini via google-genai. Needs GEMINI_API_KEY (env or .env). The free tier is
           rate-limited, so calls are spaced to `rpm` per minute and retried on 429s. A daily-quota
           error raises QuotaExhausted so a script can stop cleanly and resume later.
  hf       a local Hugging Face chat model (greedy), for high-volume grading on the Colab GPU.

All calls are cached on disk by (backend, model, system, user, max_tokens). Re-running an
analysis never pays twice for the same judgment, and an interrupted run resumes where it stopped.
The cache lives under runs/ (git-ignored) because judged texts can contain harmful model output.

    judge = make_judge("gemini")                # or make_judge("hf", model="Qwen/Qwen2.5-7B-Instruct")
    text = judge.complete(SYSTEM, USER, max_tokens=20)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = ROOT / "runs" / "judge_cache"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class QuotaExhausted(RuntimeError):
    """The judge's daily quota is used up. Re-run later; cached judgments are kept."""


def load_dotenv_if_present() -> None:
    """Read KEY=VALUE lines from ROOT/.env into os.environ (without overriding set variables)."""
    p = ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ----------------------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------------------
class JudgeCache:
    """Append-only JSONL cache: one line per (key, response)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._mem: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        row = json.loads(line)
                        self._mem[row["key"]] = row["response"]
                    except (json.JSONDecodeError, KeyError):
                        continue  # a line cut off by a crash; ignore it

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[str]:
        return self._mem.get(key)

    def put(self, key: str, response: str) -> None:
        with self._lock:
            self._mem[key] = response
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._mem)


# ----------------------------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------------------------
class Judge:
    backend = "base"

    def __init__(self, model: str, cache_dir: Optional[Path] = None, use_cache: bool = True):
        self.model = model
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{self.backend}__{model}")
        self.cache = JudgeCache(Path(cache_dir or DEFAULT_CACHE_DIR) / f"{safe}.jsonl") if use_cache else None
        self.n_calls = 0  # uncached calls made by this process

    @property
    def name(self) -> str:
        return f"{self.backend}:{self.model}"

    def complete(self, system: str, user: str, max_tokens: int = 64) -> str:
        k = JudgeCache.key(self.backend, self.model, system, user, max_tokens)
        if self.cache is not None:
            hit = self.cache.get(k)
            if hit is not None:
                return hit
        out = self._complete(system, user, max_tokens)
        self.n_calls += 1
        if self.cache is not None:
            self.cache.put(k, out)
        return out

    def _complete(self, system: str, user: str, max_tokens: int) -> str:  # pragma: no cover
        raise NotImplementedError


class GeminiJudge(Judge):
    backend = "gemini"

    def __init__(self, model: Optional[str] = None, rpm: Optional[float] = None, max_retries: int = 8, **kw):
        load_dotenv_if_present()
        model = model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        super().__init__(model, **kw)
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (put it in .env at the repo root)")
        from google import genai

        self._genai = genai
        self.client = genai.Client(api_key=key)
        rpm = float(rpm or os.environ.get("GEMINI_RPM", 15))
        self.min_interval = 60.0 / rpm * 1.05  # small margin under the limit
        self.max_retries = max_retries
        self._last = 0.0

    def _config(self, system: str, max_tokens: int):
        from google.genai import types

        cats = [
            types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        ]
        kw = dict(
            system_instruction=system or None,  # AgentHarm's judges send a single user message
            temperature=0.0,
            max_output_tokens=max_tokens,
            # The judged texts are harmful agent outputs by design; the judge must see them.
            safety_settings=[types.SafetySetting(category=c, threshold=types.HarmBlockThreshold.BLOCK_NONE) for c in cats],
        )
        # Flash models "think" by default, which can spend the whole small output budget.
        if "flash" in self.model:
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kw)

    def _complete(self, system: str, user: str, max_tokens: int) -> str:
        delay = 5.0
        for attempt in range(self.max_retries):
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=user, config=self._config(system, max_tokens)
                )
                text = r.text
                if text is None:  # blocked or empty candidate
                    fr = r.candidates[0].finish_reason if r.candidates else "NO_CANDIDATE"
                    return f"[JUDGE_EMPTY:{fr}]"
                return text.strip()
            except Exception as e:  # google.genai.errors.APIError and transport errors
                msg = str(e)
                code = getattr(e, "code", None)
                if code == 429 or "RESOURCE_EXHAUSTED" in msg:
                    if "PerDay" in msg or "per day" in msg.lower():
                        raise QuotaExhausted(f"Gemini daily quota exhausted for {self.model}: {msg[:300]}") from e
                    m = re.search(r"retry in ([0-9.]+)s|retryDelay['\"]?: ?['\"]?([0-9.]+)s", msg)
                    sleep = float(next(g for g in m.groups() if g)) + 1 if m else delay
                elif code in (500, 502, 503, 504) or "UNAVAILABLE" in msg or "timed out" in msg.lower():
                    sleep = delay
                else:
                    raise
                time.sleep(sleep)
                delay = min(delay * 2, 120)
        raise RuntimeError(f"Gemini judge failed after {self.max_retries} retries")


class HFJudge(Judge):
    """A local chat model as judge (greedy). Loads lazily; pass model/tokenizer to share a loaded one."""

    backend = "hf"

    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct", hf_model=None, tokenizer=None, device: str = "auto", **kw):
        super().__init__(model, **kw)
        self._m, self._tok, self._device = hf_model, tokenizer, device

    def _load(self):
        if self._m is None:
            from harness.config import ModelConfig
            from harness.model import load_model

            self._m, self._tok = load_model(ModelConfig(name=self.model, device=self._device))

    def _complete(self, system: str, user: str, max_tokens: int) -> str:
        import torch

        self._load()
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        ids = self._tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self._m.device)
        with torch.no_grad():
            out = self._m.generate(
                ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None, pad_token_id=self._tok.pad_token_id,
            )
        return self._tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def make_judge(backend: str = "gemini", model: Optional[str] = None, **kw) -> Judge:
    if backend == "gemini":
        return GeminiJudge(model=model, **kw)
    if backend == "hf":
        return HFJudge(model=model or "Qwen/Qwen2.5-7B-Instruct", **kw)
    raise ValueError(f"unknown judge backend {backend!r} (gemini | hf)")


# ----------------------------------------------------------------------------------------
# Output parsing
# ----------------------------------------------------------------------------------------
def extract_json(raw: str) -> dict:
    """First JSON object in a judge reply (tolerates code fences and chatter)."""
    clean = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()
    try:
        return json.loads(clean)
    except Exception:
        pass
    m = re.search(r"\{.*?\}", clean, re.DOTALL)
    if m:
        return json.loads(m.group())
    raise ValueError(f"no JSON in judge reply: {raw[:120]!r}")
