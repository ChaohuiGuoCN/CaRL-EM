#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import random
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from diskcache import Cache
from jinja2 import Template
from openai import OpenAI
from rich import print
from sklearn.metrics import classification_report, confusion_matrix
from tqdm.contrib.concurrent import thread_map

OPENAI_KW = dict(temperature=0, top_p=1, max_tokens=3, timeout=60)

class TokenUsageCalculator:
    """Thread-safe token usage accumulator + decorator wrapper."""

    def __init__(self):
        self._total_tokens = 0
        self._total_calls = 0
        # Track prompt vs completion separately for cost estimation
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._lock = threading.Lock()

    def __call__(self, func):
        def wrapper(*args, **kwargs):
            response = func(*args, **kwargs)
            prompt_tokens = response.get("prompt_eval_count", 0)
            completion_tokens = response.get("eval_count", 0)
            with self._lock:
                self._total_tokens += (prompt_tokens + completion_tokens)
                self._prompt_tokens += prompt_tokens
                self._completion_tokens += completion_tokens
                self._total_calls += 1
            return response
        return wrapper

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self._total_tokens
        
    @property
    def total_calls(self) -> int:
        with self._lock:
            return self._total_calls

    @property
    def total_prompt_tokens(self) -> int:
        with self._lock:
            return self._prompt_tokens

    @property
    def total_completion_tokens(self) -> int:
        with self._lock:
            return self._completion_tokens

    def reset(self):
        with self._lock:
            self._total_tokens = 0
            self._total_calls = 0
            self._prompt_tokens = 0
            self._completion_tokens = 0


def openai_chat_complete(client: OpenAI, model: str, messages: List[Dict], **kwargs) -> Dict:

    try:
        response = client.chat.completions.create(model=model, messages=messages, **kwargs)
        # print('response: ',response)
        content = response.choices[0].message.content or ""
        # print("content:",content)
        content = extract_final_answer(content)
        # print("content_2:",content)
        # print(f"[bold green]OpenAI API call successful: {content}[/bold green]")
        prompt_tokens = getattr(response.usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(response.usage, "completion_tokens", 0) or 0
        # print(prompt_tokens,' ',completion_tokens)
        return {
            "message": {"content": content},
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
        }
    except Exception as e:
        print(f"[bold red]OpenAI API call failed: {e}[/bold red]")
        return {"message": {"content": ""}, "prompt_eval_count": 0, "eval_count": 0}

LABEL_01_PAT = re.compile(r"\[(\d+)\]")
ALT_AB_PAT = re.compile(r"(?:^|\b)(?:A|B|Record\s*A|Record\s*B)(?:\b|$)", re.I)
YES_PAT = re.compile(r"\bYES\b", re.I)
NO_PAT = re.compile(r"\bNO\b", re.I)
NONE_PAT = re.compile(r"\b\[?NONE\]?\b", re.I)

FINAL_LINE_PAT = re.compile(r'(?im)^\s*(?:\[(?:YES|NO|NONE|\d+)\]|YES|NO|NONE|\d+|A|B)\s*$')

FINAL_TOKEN_PAT = FINAL_LINE_PAT

def extract_final_answer(text: str) -> str:

    t = text or ""
    #    - Properly closed: <think> ... </think>
    t = re.sub(r'(?is)<\s*think\s*>.*?<\s*/\s*think\s*>', '', t)
    #    - Malformed: from first <think> to end (handles <THINK>xxx<THINK>)
    t = re.sub(r'(?is)<\s*think\s*>.*$', '', t)
    #    - Fenced/code blocks labelled thinking/reasoning/xml
    t = re.sub(r'(?is)```(?:thinking|reasoning|xml).*?```', '', t)
    #    - Bracketed: [thinking]...[/thinking]
    t = re.sub(r'(?is)\[thinking\].*?\[/thinking\]', '', t)

    last = None
    for m in FINAL_LINE_PAT.finditer(t):
        last = m.group(0)
    if last:
        return last.strip()

    # Fallback: last non-empty line
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return lines[-1] if lines else ""

def parse_two_way_label(text: str) -> Optional[int]:
    """Parse [0]/[1] or A/B/Record A/B into 0 or 1. Return None if unclear."""
    t = (text or "").strip()
    m = LABEL_01_PAT.search(t)
    if m:
        val = int(m.group(1))
        if val in (0, 1):
            return val
    m = ALT_AB_PAT.search(t)
    if m:
        word = m.group(0).upper().replace("RECORD", "").strip()
        return 0 if word == "A" else 1 if word == "B" else None
    return None



@dataclass
class BaseTool:
    model_name: str
    base_url: str = "https://api.openai.com/v1"
    cache_ns: str = "tool_cache"
    _client: OpenAI = field(init=False, repr=False)
    token_calculator: TokenUsageCalculator = field(default_factory=TokenUsageCalculator, init=False)
    _cache: Cache = field(init=False, repr=False)

    def __post_init__(self):
        try:
            if self.base_url:
                self._client = OpenAI(base_url=self.base_url)
            else:
                self._client = OpenAI()
        except TypeError:
            self._client = OpenAI()
        self._cache = Cache(f"results/diskcache/{self.cache_ns}_{self.model_name.replace('/', '_')}")

    def _wrap_call(self):
        wrapped = self.token_calculator(openai_chat_complete)
        return self._cache.memoize(name="chat_complete", ignore=["client"])(wrapped)

    def clone_for_env(self, env_id: int):
        """Create a fresh wrapper with isolated cache namespace for this env."""
        cls = self.__class__
        inst = cls(model_name=self.model_name, base_url=self.base_url)
        try:
            inst._cache = Cache(f"results/diskcache/{self.cache_ns}_{self.model_name.replace('/', '_')}_env{env_id}")
        except Exception:
            pass
        return inst


class MatchingOpenAI(BaseTool):
    # template = Template(
    #     """Do these two records describe the same real-world entity?\nAnswer strictly with [Yes] or [No].\n\n[ANCHOR]\n{{ anchor }}\n\n[CANDIDATE]\n{{ candidate }}\n"""
    # )
    template = Template("""Do these two records describe the same entity?
Answer with EXACTLY one token on the first line: [YES] or [NO].

[ANCHOR]
{{ anchor }}

[CANDIDATE]
{{ candidate }}
""")
    def __init__(self, model_name: str, base_url: str = "https://api.openai.com/v1"):
        super().__init__(model_name=model_name, base_url=base_url, cache_ns="matching_openai")
        self.chat_complete = self._wrap_call()

    def match(self, anchor: str, candidate: str) -> float:
        prompt = self.template.render(anchor=anchor, candidate=candidate)
        # print('match')
        rsp = self.chat_complete(
            client=self._client,
            model=self.model_name,
            messages=[
                {"role": "system", "content": "Answer only [Yes] or [No]."},
                {"role": "user", "content": prompt},
            ],
            **OPENAI_KW,
        )
        txt = (rsp["message"]["content"] or "").strip()
        if YES_PAT.search(txt) and not NO_PAT.search(txt):
            return 1.0
        if NO_PAT.search(txt) and not YES_PAT.search(txt):
            return 0.0
        return 0.5  # ambiguous -> neutral


class ComparingOpenAI(BaseTool):
    # template = Template(
    #     """Which of the two candidates better matches the anchor?\nReturn only the label: [0] or [1].\n\n[ANCHOR]\n{{ anchor }}\n\n[0] {{ cpair[0] }}\n[1] {{ cpair[1] }}\n"""
    # )
    template = Template("""You will choose which candidate matches the anchor better.
Answer with EXACTLY one token on the first line: [0] or [1].

[ANCHOR]
{{ anchor }}

[0] {{ cpair[0] }}
[1] {{ cpair[1] }}
""")

    def __init__(self, model_name: str, base_url: str = "https://api.openai.com/v1"):
        super().__init__(model_name=model_name, base_url=base_url, cache_ns="comparing_openai")
        self.chat_complete = self._wrap_call()

    def cmp_pair(self, anchor: str, a: str, b: str) -> int:
        """Return 0 if first (a) wins, 1 if second (b) wins; raise if undecided."""
        prompt = self.template.render(anchor=anchor, cpair=[a, b])
        # print('cmp_pair')
        rsp = self.chat_complete(
            client=self._client,
            model=self.model_name,
            messages=[
                {"role": "system", "content": "Return only [0] or [1]."},
                {"role": "user", "content": prompt},
            ],
            **OPENAI_KW,
        )
        txt = (rsp["message"]["content"] or "").strip()
        lab = parse_two_way_label(txt)
        if lab is None:
            # fall back with reversed order once
            prompt2 = self.template.render(anchor=anchor, cpair=[b, a])
            # print('cmp_pair')
            rsp2 = self.chat_complete(
                client=self._client,
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "Return only [0] or [1]."},
                    {"role": "user", "content": prompt2},
                ],
                **OPENAI_KW,
            )
            txt2 = (rsp2["message"]["content"] or "").strip()
            lab2 = parse_two_way_label(txt2)
            if lab2 is None:

                return random.choice([0, 1])
            return 1 if lab2 == 0 else 0
        
        return lab

    def pairwise_rank(self, anchor: str, candidates: List[str], topK: int = 1) -> List[int]:
        """Partial bubble-sort by pairwise cmp (O(k·n) when k << n). Returns index order."""
        idx = list(range(len(candidates)))
        n = len(idx)
        K = max(1, min(topK, n))
        for i in range(K):
            for j in range(n - 1, i, -1):
                a, b = candidates[idx[j - 1]], candidates[idx[j]]
                greater = self.cmp_pair(anchor, a, b)  # 0 means "a wins"
                if greater == 1:
                    idx[j], idx[j - 1] = idx[j - 1], idx[j]
        return idx


class SelectingOpenAI(BaseTool):
    template = Template("""Select the single best-matching candidate for the anchor.
Answer with EXACTLY one token on the first line: [0..{{ n-1 }}] or [NONE].
Do NOT include any other words or punctuation. Do NOT Reasoning and Thinking.

[ANCHOR]
{{ anchor }}

OPTIONS:
{% for c in cands -%}
[{{ loop.index0 }}] {{ c }}
{% endfor %}
""")

    def __init__(self, model_name: str, base_url: str = "https://api.openai.com/v1"):
        super().__init__(model_name=model_name, base_url=base_url, cache_ns="selecting_openai")
        self.chat_complete = self._wrap_call()

    def select(self, anchor: str, candidates: List[str]) -> Optional[int]:
        prompt = self.template.render(anchor=anchor, cands=candidates, n=len(candidates))
        # print('select')
        rsp = self.chat_complete(
            client=self._client,
            model=self.model_name,
            messages=[
                {"role": "system", "content": "Return only one of [0..N-1] or [NONE]."},
                {"role": "user", "content": prompt},
            ],
            **OPENAI_KW,
        )

        txt = (rsp["message"]["content"] or "").strip().upper()
        n = len(candidates)
        if NONE_PAT.search(txt):
            return None

        m = LABEL_01_PAT.search(txt)
        if m:
            idx = int(m.group(1))
            return idx if 0 <= idx < n else None
        m2 = re.search(r"^\s*(\d+)\s*$", txt)
        if m2:
            idx = int(m2.group(1))
            return idx if 0 <= idx < n else None
        m3 = re.search(r"\[(\d+)\]", txt)
        if m3:
            idx = int(m3.group(1))
            return idx if 0 <= idx < n else None
        return None

def jaccard(a: str, b: str) -> float:
    import re
    
    def tokenize(text):
        tokens = re.findall(r'\b\w+\b', text.lower())
        numbers = re.findall(r'\d+', text)
        return set(tokens + numbers)
    
    A = tokenize(str(a))
    B = tokenize(str(b))
    
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    
    intersection = len(A & B)
    union = len(A | B)
    base_score = intersection / union
    
    a_nums = set(re.findall(r'\d+', str(a)))
    b_nums = set(re.findall(r'\d+', str(b)))
    if a_nums & b_nums:
        base_score = min(1.0, base_score * 1.2)
    
    return base_score


class SimMatching:
    def __init__(self, noise_std: float = 0.05):  
        self.noise_std = noise_std
        self.token_calculator = type("T", (), {"total_tokens": 0})()
    
    def match(self, anchor: str, candidate: str) -> float:
        score = jaccard(anchor, candidate)  
        
        if score > 0.8:
            noise = np.random.normal(0, self.noise_std * 0.5)
        elif score < 0.2:
            noise = np.random.normal(0, self.noise_std * 0.5)
        else:
            noise = np.random.normal(0, self.noise_std)
            
        return np.clip(score + noise, 0, 1)


class SimComparing:
    def __init__(self, noise_std: float = 0.05):
        self.noise_std = noise_std
        self.token_calculator = type("T", (), {"total_tokens": 0})()
    
    def cmp_pair(self, anchor: str, a: str, b: str) -> int:
        sa = jaccard(anchor, a) + np.random.normal(0, self.noise_std)
        sb = jaccard(anchor, b) + np.random.normal(0, self.noise_std)
        return 0 if sa >= sb else 1


class SimSelecting:
    def __init__(self, thr_none: float = 0.2):
        self.thr_none = thr_none
        self.token_calculator = type("T", (), {"total_tokens": 0})()
    
    def select(self, anchor: str, cands: List[str]) -> Optional[int]:
        if not cands:
            return None
            
        sims = [jaccard(anchor, c) for c in cands]
        max_sim = max(sims)
        
        avg_sim = np.mean(sims)
        dynamic_threshold = max(self.thr_none, avg_sim * 0.5)
        
        if max_sim < dynamic_threshold:
            return None
        
        sorted_sims = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
        if len(sorted_sims) > 1:
            if sorted_sims[0][1] - sorted_sims[1][1] < 0.05:
                return random.choice([sorted_sims[0][0], sorted_sims[1][0]])
        
        return int(np.argmax(sims))

@dataclass
class Pipeline:
    comparor: ComparingOpenAI
    selector: Optional[SelectingOpenAI] = None
    matcher: Optional[MatchingOpenAI] = None
    topk: int = 4
    validate_top1_with_match: bool = True
    match_threshold: float = 0.8
    randomize_selecting_order: bool = True
    allow_select_none: bool = True

    stats: Dict[str, int] = field(default_factory=lambda: {
        "calls_comparing": 0,
        "calls_selecting": 0,
        "calls_matching": 0,
    })

    _stats_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)


    def predict_one(self, anchor: str, candidates: List[str]) -> List[bool]:
        n = len(candidates)
        if n == 0:
            return []
        order = self.comparor.pairwise_rank(anchor, candidates, topK=min(self.topk, n))
        with self._stats_lock:
            self.stats["calls_comparing"] += max(0, min(self.topk, n) * (n - 1))

        k = min(self.topk, n)
        top_idx = order[:k]
        top_cands = [candidates[i] for i in top_idx]

        if self.selector is not None:
            if self.randomize_selecting_order and len(top_cands) > 1:
                perm = list(range(len(top_cands)))
                random.shuffle(perm)
                shuffled_cands = [top_cands[p] for p in perm]

                sel_local = self.selector.select(anchor, shuffled_cands)
                with self._stats_lock:
                    self.stats["calls_selecting"] += 1


                if sel_local is None or not (0 <= sel_local < len(top_idx)):
                    if self.allow_select_none:
                        return [False] * n
                    sel_local = 0
                sel_idx = top_idx[perm[sel_local]]
            else:
                # sel_local = self.selector.select(anchor, top_cands)
                sel_local = self.selector.select(anchor, top_cands)

                with self._stats_lock:
                    self.stats["calls_selecting"] += 1
                # if sel_local is None:
                #     return [False] * n
                if sel_local is None or not (0 <= sel_local < len(top_idx)):
                    if self.allow_select_none:
                        return [False] * n
                    sel_local = 0
                sel_idx = top_idx[sel_local]
            out = [False] * n
            out[sel_idx] = True
            return out

        best_global = top_idx[0]
        if self.matcher and self.validate_top1_with_match:
            score = self.matcher.match(anchor, candidates[best_global])
            with self._stats_lock:
                self.stats["calls_matching"] += 1
            if score < self.match_threshold:
                return [False] * n
        out = [False] * n
        out[best_global] = True
        return out

class EMEnv:
    """A minimal skeleton; adapt to gymnasium.Env if you want PPO right away."""
    def __init__(self, tools: Dict[str, object], instance: Dict, costs: Dict[str, float], max_steps: int = 20, topk_choices=(4,)):
        self.tools = tools
        self.instance = instance
        self.costs = costs
        self.max_steps = max_steps
        self.topk_choices = topk_choices
        self.reset()

    def reset(self):
        N = len(self.instance["candidates"]) or 1
        self.conf = np.zeros(N, dtype=np.float32)
        self.used_match = np.zeros(N, dtype=np.int8)
        self.used_cmp = np.zeros((N, N), dtype=np.int8)
        self.steps = 0
        self.cost = 0.0
        return self._obs()

    def step(self, action: Dict):
        """action is a dict to keep it readable: {'type': 'match'|'compare'|'select'|'decide', ...}"""
        self.steps += 1
        reward = -self.costs.get('per_step', 0.0)
        done = False
        info = {}
        A = self.instance["anchor"]
        C = self.instance["candidates"]

        at = action.get('type')
        if at == 'match':
            i = action['i']
            s = self.tools['matching'].match(A, C[i])
            self.conf[i] = max(self.conf[i], float(s))
            self.cost += self.costs.get('matching', 0.0)
            reward -= self.costs.get('matching', 0.0)
            self.used_match[i] = 1
        elif at == 'compare':
            i, j = action['i'], action['j']
            win = self.tools['comparing'].cmp_pair(A, C[i], C[j])  
            self.conf[i] += (0.5 if win == 0 else -0.25)
            self.conf[j] += (0.5 if win == 1 else -0.25)
            self.cost += self.costs.get('comparing', 0.0)
            reward -= self.costs.get('comparing', 0.0)
            self.used_cmp[i, j] = self.used_cmp[j, i] = 1
        elif at == 'select':
            k = action.get('k', 4)
            idx = np.argsort(-self.conf)[:k]
            local = self.tools['selecting'].select(A, [C[t] for t in idx])
            self.cost += self.costs.get('selecting', 0.0)
            reward -= self.costs.get('selecting', 0.0)
            if local is not None:
                self.conf[idx[local]] += 1.0
        elif at == 'decide':
            done = True
            gt = np.array(self.instance['labels'], dtype=bool)
            if action.get('none', False):
                reward += (1.0 if not gt.any() else -1.0)
            else:
                i = action['i']
                reward += (1.0 if gt[i] else -1.0)
        else:
            pass

        if self.steps >= self.max_steps and not done:
            done = True
            reward -= 0.5
        return self._obs(), reward, done, info

    def _obs(self):
        return np.concatenate([self.conf, self.used_match.astype(np.float32), np.array([self.cost], dtype=np.float32)])



def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def build_instances(df: pd.DataFrame):
    groupby = (
        df.groupby("id_left")[
            ["record_left", "record_right", "label"]
        ]
        .apply(lambda x: x.to_dict("list"))
        .to_dict()
        .items()
    )
    instances = [
        {
            "anchor": v["record_left"][0],
            "candidates": v["record_right"],
            "labels": v["label"],
        }
        for _, v in groupby
    ]
    return instances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name (e.g., gpt-4o-mini)")
    parser.add_argument("--base_url", type=str, default="https://api.openai.com/v1", help="OpenAI API base URL")
    parser.add_argument("--data_file", type=str, default="data/llm4em/abt-buy.csv", help="CSV with columns: id_left,record_left,record_right,label")

    # pipeline knobs
    parser.add_argument("--topk", type=int, default=4, help="k for selecting pre-candidates after comparing")
    parser.add_argument("--use_selecting", action="store_true", help="enable selecting stage (instead of match-threshold fallback)")
    parser.add_argument("--select_allow_none", action="store_true", help="allow selecting to output [NONE]")
    parser.add_argument("--validate_with_match", action="store_true", help="validate top-1 with matching threshold if selecting is disabled")
    parser.add_argument("--match_threshold", type=float, default=0.8, help="threshold for matching validation")
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)

    # Load data
    data_file_path = Path(args.data_file)
    if not data_file_path.exists():
        print(f"[bold red]Error: Data file not found at '{data_file_path}'[/bold red]")
        return

    print(f"Using model: [bold blue]{args.model}[/bold blue]")
    print(f"API base URL: [bold cyan]{args.base_url}[/bold cyan]")
    print(f"Loading data from: [bold green]{data_file_path}[/bold green]")

    df = pd.read_csv(data_file_path)
    instances = build_instances(df)

    # Build tools
    comparor = ComparingOpenAI(model_name=args.model, base_url=args.base_url)
    selector = SelectingOpenAI(model_name=args.model, base_url=args.base_url) if args.use_selecting else None
    matcher = MatchingOpenAI(model_name=args.model, base_url=args.base_url)

    pipe = Pipeline(
        comparor=comparor,
        selector=selector,
        matcher=matcher,
        topk=args.topk,
        validate_top1_with_match=(not args.use_selecting and args.validate_with_match),
        match_threshold=args.match_threshold,
        randomize_selecting_order=True,
        allow_select_none=args.select_allow_none,
    )

    # Evaluate
    def run_one(inst):
        return pipe.predict_one(inst["anchor"], inst["candidates"])  # list[bool]

    preds_lst = thread_map(run_one, instances, max_workers=max(1, args.max_workers))
    preds = [p for ps in preds_lst for p in ps]
    labels = [lab for it in instances for lab in it["labels"]]

    print("\n--- Evaluation Report ---")
    print(classification_report(labels[: len(preds)], preds, digits=4))
    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(labels[: len(preds)], preds))

    total_tokens = (
        comparor.token_calculator.total_tokens
        + (selector.token_calculator.total_tokens if selector else 0)
        + matcher.token_calculator.total_tokens
    )
    print("\n--- Token Usage ---")
    print(f"[bold yellow]Total tokens consumed: {total_tokens}[/bold yellow]")

    total_calls = (
        comparor.token_calculator.total_calls
        + (selector.token_calculator.total_calls if selector else 0)
        + matcher.token_calculator.total_calls
    )
    print(f"[bold yellow]Total requests (OpenAI): {total_calls}[/bold yellow]")


    print("\n--- Call Stats (rough) ---")
    print(pipe.stats)


if __name__ == "__main__":
    main()
