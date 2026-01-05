from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Dict

from pathlib import Path
import hashlib
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import numpy as np
from itertools import chain
try:
    from diskcache import Cache
except Exception:
    Cache = None

# LABEL_01_PAT = re.compile(r"^\s*\[?([01])\]?\s*$")
# ALT_YESNO_PAT = re.compile(r"^\s*(YES|NO)\s*$", re.I)
# INT_PAT = re.compile(r"^\s*\[?(\d{1,3})\]?\s*$")
# NONE_PAT = re.compile(r"^\s*\[?\s*NONE\s*\]?\s*$", re.I)
LABEL_01_PAT = re.compile(r"^\s*\[?\s*([01])\s*\]?\s*(?:[.!])?\s*$", re.I)
ALT_YESNO_PAT = re.compile(r"^\s*\[?\s*(YES|NO)\s*\]?\s*(?:[.!])?\s*$", re.I)
INT_PAT = re.compile(r"^\s*\[?\s*(\d{1,3})\s*\]?\s*(?:[.!])?\s*$")
NONE_PAT = re.compile(r"^\s*\[?\s*NONE\s*\]?\s*$", re.I)

def _safe_int(s: str, default: Optional[int] = None) -> Optional[int]:
    try:
        return int(s)
    except Exception:
        return default


@dataclass
class _TokenCounter:
    """
    Token accounting compatible with ppo_train_em.py cost estimator.
    Tracks prompt vs completion separately, plus total and call counts.
    """
    total_tokens: int = 0
    total_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    def add_prompt(self, n: int):
        n = int(n or 0)
        self.total_prompt_tokens += n
        self.total_tokens += n

    def add_completion(self, n: int):
        n = int(n or 0)
        self.total_completion_tokens += n
        self.total_tokens += n

    def add(self, n: int):
        self.total_tokens += int(n or 0)

    def add_call(self, k: int = 1):
        self.total_calls += int(k or 0)

class _FlanBase:
    def __init__(
        self,
        model_name: str = "google/flan-t5-xl",
        device: Optional[str] = None,
        load_in_8bit: bool = False,
        torch_dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = False,
    ):
        self.model_name = model_name
        self.token_calculator = _TokenCounter()
        self._cache = None
        self._cache_ns = "flan_t5"
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        if torch_dtype is None:
            if device == "cuda":
                torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                torch_dtype = torch.float32

        # Load tokenizer/model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=trust_remote_code)
        if load_in_8bit:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                device_map="auto",
                load_in_8bit=True,
                trust_remote_code=trust_remote_code,
            )
        else:
            # 非 8bit：不要用 device_map="auto"，避免被 Accelerate 接管后再 .to() 报错
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                device_map="auto" if device == "cuda" else None,
                torch_dtype=torch_dtype,
                trust_remote_code=trust_remote_code,
            )
        self._dispatched = bool(getattr(self.model, "hf_device_map", None)) or bool(getattr(self.model, "is_loaded_in_8bit", False))
        if not self._dispatched:
            self.model.to(self.device)

        self.model.eval()

    def _init_cache(self, namespace: str):
        """Create/attach a disk cache. Shared across env clones."""
        self._cache_ns = namespace
        if Cache is not None:
            Path("results/diskcache").mkdir(parents=True, exist_ok=True)
            # Share one file for all FLAN tools; namespace disambiguates keys.
            self._cache = Cache("results/diskcache/flan_t5.cache")
        else:
            self._cache = None  # graceful noop without diskcache

    def _mk_key(self, method: str, *parts: str) -> str:
        raw = "|".join([self.model_name, method, *[str(p) for p in parts]])
        return hashlib.blake2b(raw.encode("utf-8"), digest_size=16).hexdigest()

    def _cache_get(self, key: str):
        if self._cache is None:
            return None
        return self._cache.get((self._cache_ns, key), default=None)

    def _cache_set(self, key: str, value):
        if self._cache is None:
            return
        self._cache[(self._cache_ns, key)] = value

    @torch.inference_mode()
    def _gen(self, prompt: str, max_new_tokens: int = 2) -> str:
        """Deterministic generation. Return ONLY the newly generated FIRST LINE."""

        inputs = self.tokenizer(prompt, return_tensors="pt")
        if not getattr(self, "_dispatched", False):
            inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        self.token_calculator.add_call(1)
        self.token_calculator.add_prompt(int(inputs["input_ids"].numel()))

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=1,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        is_encdec = getattr(self.model.config, "is_encoder_decoder", False)
        if is_encdec:
            gen_ids_for_count = out[0]
        else:
            gen_ids_for_count = out[0, inputs["input_ids"].shape[-1]:]
        self.token_calculator.add_completion(int(gen_ids_for_count.numel()))

        is_encdec = getattr(self.model.config, "is_encoder_decoder", False)
        if is_encdec:
            gen_ids = out[0]
        else:
            gen_ids = out[0, inputs["input_ids"].shape[-1]:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        # print('text',text)
        return text.splitlines()[0].strip() if text else ""
    
    @torch.inference_mode()
    def _score_options_with_probs(self, prompt: str, options: List[str]) -> Dict[str, float]:
        enc = self.tokenizer(prompt, return_tensors="pt")
        if not getattr(self, "_dispatched", False):
            enc = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}

        self.token_calculator.add_call(1)
        logps = []
        for opt in options:
            # lab = self.tokenizer(opt, return_tensors="pt").to(self.device)
            lab = self.tokenizer(opt, return_tensors="pt")
            if not getattr(self, "_dispatched", False):
                lab = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in lab.items()}

            self.token_calculator.add_prompt(int(enc["input_ids"].numel()))
            self.token_calculator.add_completion(int(lab["input_ids"].numel()))

            out = self.model(**enc, labels=lab["input_ids"])
            total_logprob = -float(out.loss) * lab["input_ids"].shape[1]

            logps.append(total_logprob)
        m = max(logps)
        exps = [np.exp(lp - m) for lp in logps]
        Z = sum(exps) if sum(exps) > 0 else 1.0
        probs = [e / Z for e in exps]
        return {opt: float(p) for opt, p in zip(options, probs)}

    def _score_options(self, prompt: str, options: List[str]) -> Optional[str]:

        # enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        enc = self.tokenizer(prompt, return_tensors="pt")
        if not getattr(self, "_dispatched", False):
            enc = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}

        self.token_calculator.add_call(1)
        best_opt, best_score = None, None
        for opt in options:
            # lab = self.tokenizer(opt, return_tensors="pt").to(self.device)
            lab = self.tokenizer(opt, return_tensors="pt")
            if not getattr(self, "_dispatched", False):
                lab = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in lab.items()}
            self.token_calculator.add_prompt(int(enc["input_ids"].numel()))
            self.token_calculator.add_completion(int(lab["input_ids"].numel()))

            out = self.model(**enc, labels=lab["input_ids"])
            total_logprob = -float(out.loss) * lab["input_ids"].shape[1]
            if (best_score is None) or (total_logprob > best_score):
                best_score, best_opt = total_logprob, opt
        return best_opt


    def clone_for_env(self, env_id: int):
         """Lightweight clone WITHOUT reloading weights.
         Share model/tokenizer; keep independent token counters."""
         inst = object.__new__(self.__class__)
         inst.model_name = self.model_name
         inst.device = self.device
         inst.model = self.model
         inst.tokenizer = self.tokenizer
         inst.token_calculator = _TokenCounter()
         inst._cache = self._cache
         inst._cache_ns = self._cache_ns
         return inst


class MatchingFlanT5(_FlanBase):

    def __init__(self, model_name: str = "google/flan-t5-xl", debug: bool = False, **kw):
        super().__init__(model_name=model_name, **kw)
        self.debug = debug
        self._init_cache("flan_matching")
        
    def match(self, anchor: str, candidate: str) -> float:

        # cache lookup
        ck = self._mk_key("match", anchor, candidate)
        cached = self._cache_get(ck)
        if cached is not None:
            return float(cached)
        prompt = (
            "Decide if the two records refer to the SAME real-world entity.\n"
            "Output EXACTLY ONE token on the first line: [YES] for same, [NO] for different.\n\n"
            "[ANCHOR]\n"
            f"{anchor}\n\n"
            "[CANDIDATE]\n"
            f"{candidate}\n\n"
            "Answer:"
        )
        t = (self._gen(prompt, max_new_tokens=40) or "").strip()
        m = LABEL_01_PAT.fullmatch(t)
        if m:
            out = float(int(m.group(1)))
            self._cache_set(ck, out)
            return out
        m = ALT_YESNO_PAT.fullmatch(t)
        if m:
            out = 1.0 if m.group(1).upper() == "YES" else 0.0
            self._cache_set(ck, out)
            return out
        opts = ["[1]", "[0]", "YES", "NO"]
        probs = self._score_options_with_probs(prompt, opts)
        p_yes = probs.get("[1]", 0.0) + probs.get("YES", 0.0)
        p_no  = probs.get("[0]", 0.0) + probs.get("NO", 0.0)
        s = p_yes / (p_yes + p_no + 1e-8)
        out = float(s if np.isfinite(s) else 0.5)
        self._cache_set(ck, out)
        return out

class ComparingFlanT5(_FlanBase):

    def __init__(self, model_name: str = "google/flan-t5-xl", **kw):
        super().__init__(model_name=model_name, **kw)
        self._init_cache("flan_comparing")
    def cmp_pair(self, anchor: str, a: str, b: str):
        """Return (winner:int, prob:float) where prob is P(B wins) (i.e., label 1)."""
        ck = self._mk_key("cmp_pair", anchor, a, b)
        cached = self._cache_get(ck)
        if cached is not None:
            # cached as (winner, q)
            w, q = cached
            return (int(w), float(q))
        prompt = (
            "Which candidate better matches the anchor?\n"
            "Return EXACTLY ONE token: [0] for the first candidate, [1] for the second.\n\n"
            "[ANCHOR]\n"
            f"{anchor}\n\n"
            f"[0]\n{a}\n\n"
            f"[1]\n{b}\n\n"
            "Answer:"
        )
        txt = self._gen(prompt, max_new_tokens=3)
        m = LABEL_01_PAT.fullmatch(txt)
        if m:
            w = int(m.group(1))
            q = 1.0 if w == 1 else 0.0
            self._cache_set(ck, (w, q))
            return (w, q)
        opts = ["[0]", "[1]", "0", "1"]
        probs = self._score_options_with_probs(prompt, opts)
        q = probs.get("[1]", 0.0) + probs.get("1", 0.0)
        w = 1 if q >= 0.5 else 0
        out = (w, float(q))
        self._cache_set(ck, out)
        return out

    def pairwise_rank(self, anchor: str, candidates: List[str], topK: int = 1) -> List[int]:

        n = len(candidates)
        if n <= 1:
            return list(range(n))
        idx = list(range(n))
        K = max(1, min(topK, n))
        for i in range(K):
            for j in range(n - 1, i, -1):
                a, b = candidates[idx[j - 1]], candidates[idx[j]]
                w_q = self.cmp_pair(anchor, a, b)  # returns (winner, q)
                winner = w_q[0] if isinstance(w_q, (tuple, list)) else int(w_q)
                if winner == 1:
                    idx[j], idx[j - 1] = idx[j - 1], idx[j]
        return idx

class SelectingFlanT5(_FlanBase):
    """
    select(anchor, cands) -> Optional[int], where None corresponds to 'NONE' (no match).
    """
    def __init__(self, model_name: str = "google/flan-t5-xl", **kw):
        super().__init__(model_name=model_name, **kw)
        self._init_cache("flan_selecting")

    def select(self, anchor: str, cands: List[str]) -> Optional[int]:
        n = len(cands)
        if n == 0:
            return None
        sep = "\u241E"  # record separator
        ck = self._mk_key("select", anchor, sep.join([str(c) for c in cands]))
        cached = self._cache_get(ck)
        if cached is not None:
            return None if cached == "__NONE__" else int(cached)
        ctext = "\n".join([f"[{i}] {c}" for i, c in enumerate(cands)])
        prompt = (
            "Select the single best-matching candidate for the anchor.\n"
            f"Return EXACTLY ONE label: [0..{n-1}] or [NONE] if there is no suitable match.\n\n"
            f"[ANCHOR]\n{anchor}\n\n{ctext}\n\nAnswer:"
        )
        txt = self._gen(prompt, max_new_tokens=4)
        if NONE_PAT.search(txt):
            self._cache_set(ck, "__NONE__")
            return None
        m = INT_PAT.fullmatch(txt)
        if m:
            idx = _safe_int(m.group(1), None)
            if idx is not None and 0 <= idx < n:
                self._cache_set(ck, int(idx))
                return idx
        if getattr(self, "debug", False):
            print("[SelectingFlanT5 prompt]\n", prompt)
            print("[SelectingFlanT5 output]\n", txt)
        self._cache_set(ck, "__NONE__")
        return None
