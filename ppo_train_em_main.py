from __future__ import annotations

import argparse
import json
import random
import os
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecEnv
from stable_baselines3.common.monitor import Monitor
from copy import deepcopy
from collections import OrderedDict
import threading
import shutil

try:
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    MASKABLE_PPO_AVAILABLE = True
except ImportError:
    print("WARNING: sb3-contrib not installed. Install with: pip install sb3-contrib")
    from stable_baselines3 import PPO as MaskablePPO
    MASKABLE_PPO_AVAILABLE = False

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from datetime import datetime
import logging
from collections import Counter, deque
from pathlib import Path
from tqdm import tqdm
import pickle
import atexit
import time
                                      
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
     
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("sentence-t not installed")
    SentenceTransformer = None

                                         
from em_pipeline_vllm_rl import (
    MatchingVLLM, ComparingVLLM, SelectingVLLM,
    SimMatching, SimComparing, SimSelecting
)
from em_pipline_openai import SelectingOpenAI
try:
    from em_pipeline_flan_t5 import MatchingFlanT5, ComparingFlanT5, SelectingFlanT5
except Exception as _e:
    MatchingFlanT5 = ComparingFlanT5 = SelectingFlanT5 = None           
                         
class PerfectSimMatching:
                                 
    def __init__(
        self,
        noise_std: float = 0.05,
        pos_mean: float = 0.8,
        neg_mean: float = 0.2,
    ):
        self.token_calculator = type("T", (), {"total_tokens": 0})()
        self.context = None
        self.noise_std = float(noise_std)
        self.pos_mean = float(pos_mean)
        self.neg_mean = float(neg_mean)

    def set_context(self, anchor: str, candidates: List[str], labels: List[bool]):
        self.context = {
            'candidate_to_label': {cand: label for cand, label in zip(candidates, labels)}
        }

    def match(self, anchor: str, candidate: str) -> float:
        if not self.context:
            return 0.5
        ct = self.context['candidate_to_label']
        base = self.pos_mean if ct.get(candidate, False) else self.neg_mean
        if self.noise_std > 0:
            base = float(np.random.normal(base, self.noise_std))
        return float(np.clip(base, 0.0, 1.0))

class PerfectSimComparing:
    def __init__(self, noise_std: float = 0.03, left_bias: float = 0.55):
        self.token_calculator = type("T", (), {"total_tokens": 0})()
        self.context = None
        self.noise_std = noise_std
        self.left_bias = left_bias                   

    def set_context(self, anchor: str, candidates: List[str], labels: List[bool]):
        base = [0.9 if lab else 0.1 for lab in labels]
        self.context = {
            "cands": candidates,
            "base": np.array(base, dtype=np.float32),
            "index": {c: i for i, c in enumerate(candidates)},
        }

    def cmp_pair(self, anchor: str, a: str, b: str) -> int:
        if not self.context:
            return (0, 0.5)
        ia = self.context["index"].get(a, None)
        ib = self.context["index"].get(b, None)
        if ia is None or ib is None:
            return (0, 0.5)
        sa = float(self.context["base"][ia] + np.random.normal(0, self.noise_std))
        sb = float(self.context["base"][ib] + np.random.normal(0, self.noise_std))      
        tau = 0.05
        if abs(sa - sb) < 1e-6:
            q = self.left_bias
        else:
            q = 1.0 / (1.0 + np.exp(-(sb - sa) / tau))
        winner = 1 if q >= 0.5 else 0
        return (winner, float(q))          
                         
class CalibratedSimSelecting:
       
    def __init__(
        self,
        hit_mean: float = 0.90,
        hit_std: float = 0.04,
        fp_mean: float = 0.08,
        fp_std: float = 0.04,
        none_mean: float = 0.85,
        none_std: float = 0.05,
        seed: Optional[int] = None,
    ):
        self.token_calculator = type("T", (), {"total_tokens": 0})()
        self.rng = random.Random(seed)
        self.context = None
        self.hit_mean = float(hit_mean)
        self.hit_std = float(hit_std)
        self.fp_mean = float(fp_mean)
        self.fp_std = float(fp_std)
        self.none_mean = float(none_mean)
        self.none_std = float(none_std)
                            
        self.p_hit = self.hit_mean
        self.p_fp = self.fp_mean
        self.p_none = self.none_mean

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, float(x)))

    def set_context(self, anchor: str, candidates: List[str], labels: List[bool]):
                           
        n01 = lambda mu, sd: self._clip01(np.random.normal(mu, sd))
        self.p_hit  = n01(self.hit_mean,  self.hit_std)
        self.p_fp   = n01(self.fp_mean,   self.fp_std)
        self.p_none = n01(self.none_mean, self.none_std)
        self.context = {
            'candidate_to_label': {cand: bool(label) for cand, label in zip(candidates, labels)}
        }

    def select(self, anchor: str, cands: List[str]) -> Optional[int]:
        if not self.context or not cands:
            return None
        lbl = [bool(self.context['candidate_to_label'].get(c, False)) for c in cands]
        k = len(cands)
        any_true = any(lbl)
                                    
        p_fp_k   = self._clip01(1.0 - (1.0 - self.p_fp) ** max(1, k - 1))
        p_none_k = self._clip01(self.p_none - 0.03 * max(0, k - 1))

        if any_true:
            true_idx = next((i for i, t in enumerate(lbl) if t), 0)
            if self.rng.random() < self.p_hit:
                return int(true_idx)                               
                                 
            if self.rng.random() < p_fp_k:
                wrongs = [i for i, t in enumerate(lbl) if not t]
                return int(self.rng.choice(wrongs)) if wrongs else None
            return None
        else:
                                               
            if self.rng.random() < p_none_k:
                return None
            return int(self.rng.randrange(k))

class RandomSelecting:
                                        
    def __init__(self, allow_none: bool = True, seed: Optional[int] = None):
        self.allow_none = allow_none
        self.rng = random.Random(seed)
                          
        self.token_calculator = type("T", (), {"total_tokens": 0, "total_calls": 0})()
        self.context = None

    def set_context(self, anchor: str, candidates: List[str], labels: List[bool]):
        self.context = {
            "anchor": anchor,
            "candidates": list(candidates),
            "labels": [bool(l) for l in labels],
        }

    def select(self, anchor: str, cands: List[str]) -> Optional[int]:
        try:
            self.token_calculator.total_calls = int(getattr(self.token_calculator, "total_calls", 0) or 0) + 1
        except Exception:
            pass
        if not cands:
            return None
        choices = list(range(len(cands)))
        if self.allow_none:
            choices.append(None)
        return self.rng.choice(choices)

class DetailedLogger:
    def __init__(self, log_dir: str, name: str, enable_action_log: bool = True):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.main_logger = self._setup_logger(
            f"{name}_main",
            self.log_dir / f"{name}_main_{timestamp}.log"
        )  
        self.action_log_enabled = bool(enable_action_log)
        self.action_log_file = (self.log_dir / f"{name}_actions_{timestamp}.jsonl"
                                if self.action_log_enabled else None)
        self.eval_logger = self._setup_logger(
            f"{name}_eval",
            self.log_dir / f"{name}_eval_{timestamp}.log"
        )  
        self.stats_file = self.log_dir / f"{name}_stats_{timestamp}.json"
        self.stats = {
            "episodes": [],
            "evaluations": [],
            "action_distribution": Counter(),
            "training_curves": {
                "rewards": [],
                "accuracy": [],
                "steps": []
            }
        }

    def _sanitize_for_json(self, obj):
        import numpy as np
        import pandas as pd
        from datetime import datetime
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.datetime64,)):
            return str(pd.to_datetime(obj))
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (list, tuple, set)):
            return [self._sanitize_for_json(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): self._sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, pd.Series):
            return self._sanitize_for_json(obj.tolist())
        if isinstance(obj, pd.DataFrame):
            return self._sanitize_for_json(obj.to_dict(orient="records"))
        return obj

    def _setup_logger(self, name: str, log_file: Path) -> logging.Logger:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler = logging.FileHandler(log_file)
        handler.setFormatter(formatter)
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.addHandler(handler)
        console = logging.StreamHandler()
        console.setLevel(logging.WARNING)
        console.setFormatter(formatter)
        logger.addHandler(console)
        return logger

    def log_episode(self, episode_data: Dict):
        import json as _json
        clean_episode = self._sanitize_for_json(episode_data)
        self.stats["episodes"].append(clean_episode)
        if self.action_log_enabled and self.action_log_file is not None:
            with open(self.action_log_file, 'a') as f:
                _json.dump(clean_episode, f, ensure_ascii=False)
                f.write('\n')
        for action in clean_episode.get("actions", []):
            self.stats["action_distribution"][action["type"]] += 1

    def log_evaluation(self, eval_data: Dict):
        self.stats["evaluations"].append(eval_data)
        self.eval_logger.info(json.dumps(eval_data, indent=2))
        self.stats["training_curves"]["rewards"].append(eval_data["avg_reward"])
        self.stats["training_curves"]["accuracy"].append(eval_data["accuracy"])
        self.stats["training_curves"]["steps"].append(eval_data["step"])

    def save_stats(self):
        with open(self.stats_file, 'w') as f:
            json.dump(self._sanitize_for_json(self.stats), f, indent=2, ensure_ascii=False)

    def plot_training_curves(self, save_path: Optional[Path] = None):
        if not self.stats["training_curves"]["steps"]:
            return
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))
        axes[0].plot(
            self.stats["training_curves"]["steps"],
            self.stats["training_curves"]["rewards"],
            'b-', label='Average Reward'
        )
        axes[0].set_xlabel('Training Steps')
        axes[0].set_ylabel('Average Reward')
        axes[0].set_title('Training Progress - Reward')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        axes[1].plot(
            self.stats["training_curves"]["steps"],
            self.stats["training_curves"]["accuracy"],
            'g-', label='Accuracy'
        )
        axes[1].set_xlabel('Training Steps')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training Progress - Accuracy')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        else:
            plt.savefig(self.log_dir / 'training_curves.png', dpi=150)
        plt.close()                   
                         
def build_instances(df: pd.DataFrame) -> List[Dict]:
    groupby = (
        df.groupby("id_left")[["record_left", "record_right", "label"]]
        .apply(lambda x: x.to_dict("list"))
        .to_dict()
        .items()
    )
                   
           
    instances: List[Dict] = []
    for id_left, v in groupby:
        anchors = list({str(t) for t in v["record_left"]})
        assert len(anchors) == 1, f"Multiple anchors for id_left={id_left}: {anchors[:3]}"
        anchor = anchors[0]
        candidates = list(v["record_right"])
        assert len(candidates) == 10, f"Expect 10 candidates, got {len(candidates)} for id_left={id_left}"
        labels_raw = list(v["label"])
        labels = [1 if bool(x) else 0 for x in labels_raw]
        s = sum(labels)
        assert s in (0, 1), f"Expect ≤1 positive, got {s} for id_left={id_left}"
        instances.append({
            "id": id_left,
            "anchor": anchor,
            "candidates": candidates,
            "labels": labels,
        })
    return instances

def smart_balance_instances(
    instances: List[Dict],
    target_none_ratio: float = None,
    seed: int = 42
) -> List[Dict]:
    random.seed(seed)
    pos_instances = [i for i in instances if any(i["labels"])]
    none_instances = [i for i in instances if not any(i["labels"])]
    print(f"  Original: {len(pos_instances)} positive, {len(none_instances)} none")
    avg_n = np.mean([len(i["candidates"]) for i in instances]) if instances else 1.0
    if target_none_ratio is None:
        target_none_ratio = 1.0 / max(avg_n, 1.0)
    total_target = len(pos_instances) / (1 - target_none_ratio) if (1 - target_none_ratio) > 1e-6 else len(pos_instances)
    none_target = int(total_target * target_none_ratio)
                                           
    if len(none_instances) == 0:
        print("[WARN] smart_balance_instances: no NONE instances available; returning positive-only batch.")
    elif len(none_instances) > none_target:
        none_instances = random.sample(none_instances, none_target)
    elif len(none_instances) < none_target and len(none_instances) > 0:
        factor = none_target // len(none_instances)
        remainder = none_target % len(none_instances)
        none_instances = (none_instances * factor +
                          random.sample(none_instances, min(remainder, len(none_instances))))
    print(f"  Balanced: {len(pos_instances)} positive, {len(none_instances)} none")
    print(f"  None ratio: {len(none_instances)/(len(pos_instances)+len(none_instances)+1e-9):.3f} (target: {target_none_ratio:.3f})")
    balanced = pos_instances + none_instances
    random.shuffle(balanced)
    return balanced
        
class ExpertPolicy:              
    def __init__(self, env, embedding_model=None):
        self.env = env
        self.embedding_model = embedding_model
        self.randomness = 0.1           

    def get_similarity_scores(self, anchor: str, candidates: List[str]) -> np.ndarray:
        if not self.embedding_model:
            return np.zeros(len(candidates), dtype=np.float32)
        aL = self.env._compress_multi(self.env._get_embedding(anchor))
        sims = []
        for c in candidates:
            cL = self.env._compress_multi(self.env._get_embedding(c))
            s = float(np.mean([float(np.dot(ci, ai)) for ci, ai in zip(cL, aL)]))
            sims.append(s)
        return np.asarray(sims, dtype=np.float32)

    def _decide_action_index(self, idx: int) -> int:                                                 
        clamped = max(0, min(int(idx), self.env.n_decide_actions - 1))
        return (self.env.n_match_actions +
                self.env.n_compare_actions +
                self.env.n_select_actions +
                clamped)

    def _compare_action_for_pair(self, i: int, j: int) -> Optional[int]:                                  
        for idx, (ci, cj) in enumerate(self.env.compare_pairs):
            if (ci == i and cj == j) or (ci == j and cj == i):
                if idx < self.env.n_compare_actions:
                    return self.env.n_match_actions + idx
        return None

    def get_exploratory_action(self, state_info: Dict, step_count: int) -> int:
        n = state_info['n_candidates']
        used_match = state_info['used_match']
        for i in range(min(n, self.env.n_match_actions)):
            if used_match[i] == 0:
                return i
        if self.env.n_compare_actions > 0 and len(self.env.compare_pairs) > 0:
            return self.env.n_match_actions
        if self.env.n_select_actions > 0:
            return self.env.n_match_actions + self.env.n_compare_actions
        return self._decide_action_index(np.random.randint(max(1, n + 1)))
    
    def _choose_select_which(self, conf: np.ndarray, n: int, k_opts: List[int]) -> int:
        if not k_opts or n <= 0:
            return 0
        k_sorted = sorted(k_opts)
        max_c = float(np.max(conf[:n])) if n > 0 else 0.0
        second = float(np.partition(conf[:n], -2)[-2]) if n > 1 else -1.0
        gap = max_c - second                             

        if gap >= 0.60:
            target_k = k_sorted[0]                                               
        elif gap >= 0.30:
            target_k = k_sorted[min(1, len(k_sorted)-1)]
        elif gap >= 0.15:
            target_k = k_sorted[min(2, len(k_sorted)-1)]
        else:
            target_k = k_sorted[-1]                                                                         
        if target_k in k_opts:
            return int(k_opts.index(target_k))           
        return int(min(range(len(k_opts)), key=lambda i: abs(k_opts[i] - target_k)))
    
    def get_action(self, obs, step_count: int, state_info: Dict, instance: Dict) -> int:
        n = state_info['n_candidates']
        conf = state_info['confidence']
        used_match = state_info['used_match']
        if np.random.random() < self.randomness:
            return self.get_exploratory_action(state_info, step_count)
        if self.embedding_model and instance:
            anchor = instance['anchor']                                                                                         
            candidates = instance['candidates'][:n]
            sim_scores = self.get_similarity_scores(anchor, candidates)
        else:
            sim_scores = conf[:n]
        if step_count >= 2 and self.env.n_match_actions > 0:
            max_sim = np.max(sim_scores) if n > 0 else 0.0
            second_max = np.partition(sim_scores, -2)[-2] if n > 1 else 0.0
            if max_sim > 0.7 and (max_sim - second_max) > 0.3:
                best_idx = int(np.argmax(sim_scores))
                if used_match[best_idx] == 0:
                    return best_idx
                else:
                    return self._decide_action_index(best_idx)
        if n >= 2 and step_count < n and self.env.n_compare_actions > 0 and len(self.env.compare_pairs) > 0:
            top_k = min(3, n)
            top_indices = np.argsort(-sim_scores)[:top_k]
            if len(top_indices) >= 2:
                if abs(sim_scores[top_indices[0]] - sim_scores[top_indices[1]]) < 0.1:
                    i, j = int(top_indices[0]), int(top_indices[1])
                    act = self._compare_action_for_pair(i, j)
                    if act is not None:
                        return act
        optimal_steps = min(n // 2 + 2, 6)
        if n >= 5 and step_count == optimal_steps - 1:
            std_sim = float(np.std(sim_scores)) if n > 0 else 0.0
            if std_sim < 0.2:                                                                
                if self.env.n_select_actions > 0:
                    which = self._choose_select_which(conf, n, self.env.cfg.select_k_options)
                    return self.env.n_match_actions + self.env.n_compare_actions + int(which)
        if step_count >= optimal_steps:
            combined_score = 0.7 * sim_scores + 0.3 * conf[:n]
            best_idx = int(np.argmax(combined_score)) if n > 0 else 0
            if self.env.n_select_actions > 0 and n > 0 and combined_score[best_idx] > 0.4:
                which = self._choose_select_which(conf, n, self.env.cfg.select_k_options)
                return (self.env.n_match_actions + self.env.n_compare_actions + int(which))                                                          
            else:
                return self._decide_action_index(n)
        return self.get_exploratory_action(state_info, step_count)

  
class GlobalStepCounter:
    def __init__(self):
        self.steps = 0
    def increment(self, n=1):
        self.steps += n
    def get_steps(self):
        return self.steps
 
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

@dataclass
class EMEnvConfig:
    def __post_init__(self):
        assert 1 <= self.initial_n <= self.target_n <= self.MAX_N
        assert 0.0 <= self.shaping_coef <= 1.0
        assert all(v >= 0 for v in self.costs.values())
        assert self.reward_cost_lambda >= 0.0

    MAX_N: int = 10
    initial_n: int = 4
    target_n: int = 10
    topk_select: int = 4
                                
    select_k_options: List[int] = field(default_factory=lambda: [4])
                               
    match_alpha_hi: float = 0.3
    match_alpha_lo: float = 0.1
    match_margin: float = 0.2
    compare_gamma_hi: float = 0.2
    compare_gamma_lo: float = 0.08
    compare_margin: float = 0.15
    max_steps: int = 18

    costs: Dict[str, float] = field(default_factory=lambda: {
        "per_step": 0.0005,
        "matching": 0.002,
        "comparing": 0.002,
        "selecting": 0.005,
    })
                              
    reward_cost_lambda: float = 1.0

    use_shaping: bool = True
                                
    use_global_potential: bool = True
    shaping_coef: float = 0.5
    shaping_gamma: float = 0.99
    shaping_type: str = "margin"

    decide_min_steps: int = 3
    high_confidence_threshold: float = 0.7
    decide_min_conf: float = 0.3

    reward_correct: float = 15.0
    reward_incorrect: float = -5.0
    reward_no_decision: float = -5.0

    reward_correct_none: float = 10.0
    reward_incorrect_none: float = -0.0

    bonus_efficiency: float = 0.05
    bonus_good_action: float = 0.00

    repeat_action_penalty: float = -0.001

    curriculum_enabled: bool = True
    curriculum_schedule: List[Tuple[int, int]] = field(default_factory=lambda: [
        (0, 7), (30000, 8), (60000, 9), (100000, 10),
    ])

    use_expert_demos: bool = True
    expert_demo_prob_schedule: List[Tuple[int, float]] = field(default_factory=lambda: [
        (0, 0.3), (150000, 0.2), (200000, 0.1), (300000, 0.0)
    ])

    curriculum_balance_strategy: str = "smart"
    curriculum_ensure_positive_prob: float = 1.0

                                
    embed_noise_std: float = 0.01
    embed_dropout_p: float = 0.05
    embed_random_rotation: bool = True
    embed_rotation_resample_every: int = 1

                     
    emb_cache_capacity: int = 200_000
    emb_cache_path: Optional[str] = None
    eval_cache_warmup: bool = True
    eval_cache_bs: int = 512

                                
    embed_dim_in: int = 384
    embed_dim_out: int = 96
    proj_type: str = "random"
    num_projections: int = 3
    per_episode_center: bool = True
                                                 
    proj_seed: int = 42
    proj_path: Optional[str] = None
    use_action_history: bool = True
    action_history_len: int = 10
                                                                    
    shuffle_candidates: bool = True
    
                         
                      
                         
import gymnasium as gym
import numpy as np
from collections import deque, Counter
import pickle, atexit, time

class EMEnvOptimized(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        tools: Dict[str, object],
        instances: List[Dict],
        cfg: EMEnvConfig,
        embedding_model=None,
        training: bool = True,
        use_embeddings: bool = False,
        env_id: int = 0,
        global_step_counter: Optional[GlobalStepCounter] = None,
        logger: Optional[DetailedLogger] = None
    ):
        super().__init__()
        self.tools = tools
        self.instances = instances
        self.cfg = cfg
        self.rng = random.Random(env_id)
        self.embedding_model = embedding_model
        self.training = training
        self.use_embeddings = use_embeddings and embedding_model is not None

        self.fixed_eval_indices = None
        self._eval_ptr = 0

        self.env_id = env_id
        self.global_step_counter = global_step_counter
        self.logger = logger

                                         
        self._emb_cache = OrderedDict()
        self._emb_lock = threading.RLock()
        self._emb_cache_max = int(getattr(self.cfg, "emb_cache_capacity", 20000))
        self._emb_cache_path = getattr(self.cfg, "emb_cache_path", None)

        if self._emb_cache_path and os.path.exists(self._emb_cache_path):
            try:
                with open(self._emb_cache_path, "rb") as f:
                    data = pickle.load(f)
                    if isinstance(data, dict):
                        for k, v in data.items():
                            self._emb_cache[k] = v
                            if len(self._emb_cache) > self._emb_cache_max:
                                self._emb_cache.popitem(last=False)
                if hasattr(self, 'logger') and self.logger:
                    self.logger.main_logger.info(
                        f"Loaded embedding cache from {self._emb_cache_path} (size={len(self._emb_cache)})"
                    )
            except Exception as e:
                print(f"[WARN] Failed to load embedding cache from {self._emb_cache_path}: {e}")

                                                
                                                                      
                                                       
                                               
                                                 
                                
                                                                             
                                                        
                                                              
        self._proj_list: List[np.ndarray] = []
        if self.use_embeddings and (self.cfg.proj_type == "random"):
            K = max(1, int(self.cfg.num_projections))
            d_in = int(self.cfg.embed_dim_in)
            d_out = int(self.cfg.embed_dim_out)
                                                                                       
            loaded = False
            if getattr(self.cfg, "proj_path", None) and os.path.exists(self.cfg.proj_path):
                try:
                    data = np.load(self.cfg.proj_path)
                    keys = sorted([k for k in data.files if k.startswith("P")])
                    if keys:
                        for k in keys:
                            self._proj_list.append(data[k].astype(np.float32))
                        loaded = True
                except Exception as e:
                    print(f"[WARN] Failed to load projections from {self.cfg.proj_path}: {e}")
            if not loaded:
                rng = np.random.default_rng(int(getattr(self.cfg, "proj_seed", 42)))
                for i in range(K):
                    A = rng.normal(size=(d_in, d_out)).astype(np.float32)
                    Q, _ = np.linalg.qr(A, mode="reduced")
                    self._proj_list.append(Q.astype(np.float32))
                if getattr(self.cfg, "proj_path", None):
                    try:
                        np.savez(self.cfg.proj_path, **{f"P{i}": P for i, P in enumerate(self._proj_list)})
                    except Exception as e:
                        print(f"[WARN] Failed to save projections to {self.cfg.proj_path}: {e}")

        self.expert = ExpertPolicy(self, embedding_model=self.embedding_model) if cfg.use_expert_demos else None

        self.np_rng = np.random.default_rng(env_id)
        self._embed_rot: Optional[np.ndarray] = None
        self._local_mean: Optional[np.ndarray] = None

        self.episode_count = 0
        self.total_steps = 0
        self.episode_data = None

        self._ep_anchor_emb = None
        self._ep_cand_embs = None
                                                                          
        if getattr(self.cfg, "use_action_history", True):
            self.history_len = int(getattr(self.cfg, "action_history_len", 10))
        else:
            self.history_len = 0

        N = cfg.MAX_N
                                          
        obs_components = [N, N, N, 6, self.history_len * 4]
        if self.use_embeddings:
            obs_components.append(int(self.cfg.embed_dim_out) * 2)
        obs_size = sum(obs_components)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(obs_size,), dtype=np.float32)

        self.n_match_actions = N
        self.n_compare_actions = min(20, N * (N - 1) // 2)
        self.n_select_actions = max(1, len(self.cfg.select_k_options))
        self.n_decide_actions = N + 1
        total_actions = (self.n_match_actions + self.n_compare_actions +
                         self.n_select_actions + self.n_decide_actions)
        self.action_space = spaces.Discrete(total_actions)

        self._build_compare_pairs(N)
        self._reset_state()                             
                                                                              
    def _build_compare_pairs(self, _N_unused=None):
                                                                                            
        self.compare_pairs = []
        cur_n = int(getattr(self, "_n", 0) or 0)
        if cur_n <= 1:
            return
        conf = getattr(self, "_conf", None)
        best = 0
        if isinstance(conf, np.ndarray) and conf.size >= cur_n:
            best = int(np.argmax(conf[:cur_n]))
        for j in range(cur_n):
            if j == best:
                continue
            self.compare_pairs.append((best, j))
        self.compare_pairs = self.compare_pairs[: self.n_compare_actions]

    def _reset_state(self):
        self._cur = None
        self._n = 0
        self._conf = None
        self._used_match = None
        self._compare_count = None
        self._cost = 0.0
        self._step = 0
                                                
        hist_buf_len = max(1, self.history_len, 3)
        self._recent_actions = deque(maxlen=hist_buf_len)
        self._specific_action_count = Counter()
        self._action_history = []
        self._selected_indices = []

    def _get_current_n(self) -> int:
        if not self.training or not self.cfg.curriculum_enabled:
            return self.cfg.target_n
        if self.global_step_counter is None:
            return self.cfg.initial_n
        current_steps = self.global_step_counter.get_steps()
        for step_threshold, n_value in reversed(self.cfg.curriculum_schedule):
            if current_steps >= step_threshold:
                return min(n_value, self.cfg.target_n)
        return self.cfg.initial_n

    def _should_use_expert(self) -> bool:
        if not self.training or not self.cfg.use_expert_demos or self.expert is None:
            return False
        if self.global_step_counter is None:
            return self.rng.random() < 0.5
        current_steps = self.global_step_counter.get_steps()
        for step_threshold, prob in reversed(self.cfg.expert_demo_prob_schedule):
            if current_steps >= step_threshold:
                return self.rng.random() < prob
        return False

    def _select_candidates_smart(self, instance: Dict, target_n: int) -> Tuple[List[int], int]:
        all_candidates = instance["candidates"]
        all_labels = instance["labels"]
        total = len(all_candidates)
        if total <= target_n:
            return list(range(total)), total
        positive_indices = [i for i, label in enumerate(all_labels) if label]
        negative_indices = [i for i, label in enumerate(all_labels) if not label]
        selected_indices: List[int] = []
        if self.cfg.curriculum_balance_strategy == "smart":
            if positive_indices:
                if self.rng.random() < self.cfg.curriculum_ensure_positive_prob:
                    pos = self.rng.choice(positive_indices)
                    selected_indices.append(pos)
                    remaining = target_n - 1
                    if remaining > 0 and negative_indices:
                        selected_indices.extend(
                            self.rng.sample(negative_indices, min(remaining, len(negative_indices)))
                        )
                else:
                    selected_indices = self.rng.sample(
                        negative_indices, min(target_n, len(negative_indices))
                    )
            else:
                selected_indices = self.rng.sample(
                    negative_indices, min(target_n, len(negative_indices))
                )
        elif self.cfg.curriculum_balance_strategy == "random":
            selected_indices = self.rng.sample(range(total), target_n)
        else:
            selected_indices = list(range(target_n))
        if len(selected_indices) < target_n:
            pool = [i for i in range(total) if i not in selected_indices]
            need = min(target_n - len(selected_indices), len(pool))
            if need > 0:
                selected_indices.extend(self.rng.sample(pool, need))
        self.rng.shuffle(selected_indices)
        return selected_indices[:target_n], len(selected_indices)

    def action_masks(self) -> np.ndarray:
        if not hasattr(self, '_n') or self._n is None:
            return np.ones(self.action_space.n, dtype=bool)
        mask = np.ones(self.action_space.n, dtype=bool)
        for i in range(self.n_match_actions):
            if i >= self._n:
                mask[i] = False
            elif self._specific_action_count.get(f"MATCH_{i}", 0) >= 3:
                mask[i] = False

        cmp_start = self.n_match_actions
        for idx in range(self.n_compare_actions):
            if idx < len(self.compare_pairs):
                i, j = self.compare_pairs[idx]
                if i >= self._n or j >= self._n:
                    mask[cmp_start + idx] = False
                elif self._specific_action_count.get(f"COMPARE_{i}_{j}", 0) >= 3:
                    mask[cmp_start + idx] = False
            else:
                mask[cmp_start + idx] = False

        sel_used = sum(v for k, v in self._specific_action_count.items() if k.startswith("SELECT_"))
        sel_start = self.n_match_actions + self.n_compare_actions
        if sel_used >= 1:
            mask[sel_start : sel_start + self.n_select_actions] = False
 
        decide_start = self.n_match_actions + self.n_compare_actions + self.n_select_actions
        for i in range(self.n_decide_actions - 1):
            if i >= self._n:
                mask[decide_start + i] = False
        if self._step < self.cfg.decide_min_steps:
            mask[decide_start:] = False
                                                                               

        if self._step < self.cfg.decide_min_steps:
            mask[decide_start + self._n] = False
        if self._n > 0 and isinstance(self._conf, np.ndarray):
            max_conf = float(np.max(self._conf[:self._n]))
            if max_conf < self.cfg.decide_min_conf:
                mask[decide_start : decide_start + self._n] = False
        if not mask.any():
            candidates = []
            candidates.extend(range(min(self._n, self.n_match_actions)))
            cmp_len = min(len(self.compare_pairs), self.n_compare_actions)
            candidates.extend([cmp_start + i for i in range(cmp_len)])
            candidates.extend(range(sel_start, sel_start + self.n_select_actions))
            candidates.extend(range(decide_start, decide_start + self.n_decide_actions))
            for idx in candidates:
                if 0 <= idx < mask.shape[0]:
                    mask[idx] = True
                    break
            if not mask.any():
                mask[0] = True
        return mask

    def save_cache(self):
        path = getattr(self, "_emb_cache_path", None)
        if not path:
            return
        try:
            with open(path, "wb") as f:
                pickle.dump(self._emb_cache, f, protocol=4)
        except Exception as e:
            print(f"[WARN] Failed to save embedding cache to {path}: {e}")

    def reset(self, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        self.episode_count += 1
        if (not self.training) and (getattr(self, "fixed_eval_indices", None)):
            idx = int(self.fixed_eval_indices[self._eval_ptr % len(self.fixed_eval_indices)])
            self._eval_ptr += 1
            self._cur = self.instances[idx]
        else:
            self._cur = self.rng.choice(self.instances)
        target_n = self._get_current_n()
        if self.training and self.cfg.curriculum_enabled:
            self._selected_indices, self._n = self._select_candidates_smart(self._cur, target_n)
        else:
            total = len(self._cur["candidates"])
            self._n = min(total, target_n)
            self._selected_indices = list(range(self._n))

        if self.training and bool(getattr(self.cfg, "shuffle_candidates", False)):
            self.rng.shuffle(self._selected_indices)

        selected_candidates = [self._cur["candidates"][idx] for idx in self._selected_indices]
        selected_labels = [self._cur["labels"][idx] for idx in self._selected_indices]
        for _name in ('matching', 'comparing', 'selecting'):
            _tool = self.tools.get(_name)
            if _tool is not None and hasattr(_tool, 'set_context'):
                _tool.set_context(self._cur["anchor"], selected_candidates, selected_labels)
        if self._n < 2:
            self._n = min(len(self._cur["candidates"]), 2)
            self._selected_indices = list(range(self._n))
        N = self.cfg.MAX_N
        self._conf = np.zeros(N, dtype=np.float32)
        self._build_compare_pairs(self._n)
        self._used_match = np.zeros(N, dtype=np.float32)
        self._compare_count = np.zeros(N, dtype=np.float32)
        self._cost = 0.0
        self._step = 0
        self._recent_actions.clear()
        self._specific_action_count.clear()
        self._action_history = []

        if self.training and self.use_embeddings and self.cfg.embed_random_rotation:
            if (self.episode_count - 1) % max(1, self.cfg.embed_rotation_resample_every) == 0:
                A = self.np_rng.normal(size=(int(self.cfg.embed_dim_out), int(self.cfg.embed_dim_out)))
                Q, _ = np.linalg.qr(A)
                if np.linalg.det(Q) < 0:
                    Q[:, 0] = -Q[:, 0]
                self._embed_rot = Q.astype(np.float32)
        else:
            self._embed_rot = None

        if self.use_embeddings and self.embedding_model and self.cfg.per_episode_center:
            try:
                vecs = [self._get_embedding(self._cur["anchor"])]
                for idx in self._selected_indices:
                    vecs.append(self._get_embedding(self._cur["candidates"][idx]))
                self._local_mean = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
            except Exception:
                self._local_mean = None
        else:
            self._local_mean = None

        def _unit(x):
            x = x.astype(np.float32)
            return x / (np.linalg.norm(x) + 1e-12)

        if self.use_embeddings and self.embedding_model:
            a_full = self._get_embedding(self._cur["anchor"])
            a = self._compress_mean(a_full)
            self._ep_anchor_emb = self._perturb_embedding(a) if self.training else _unit(a)
            self._ep_cand_embs = []
            for idx in self._selected_indices:
                v_full = self._get_embedding(self._cur["candidates"][idx])
                v = self._compress_mean(v_full)
                self._ep_cand_embs.append(self._perturb_embedding(v) if self.training else _unit(v))
        else:
            self._ep_anchor_emb = None
            self._ep_cand_embs = None

        if self.use_embeddings and self.embedding_model and self._n > 0:
            if self._ep_anchor_emb is not None and self._ep_cand_embs is not None:
                sims = np.asarray([float(np.dot(ci, self._ep_anchor_emb)) for ci in self._ep_cand_embs[:self._n]], dtype=np.float32)
                sims = np.clip(sims + self.np_rng.normal(0.0, 0.02, size=sims.shape).astype(np.float32), -1.0, 1.0)
                self._conf[:self._n] = sims
            else:
                for i in range(self._n):
                    self._conf[i] = self.rng.uniform(-0.1, 0.1)
        else:
            for i in range(self._n):
                self._conf[i] = self.rng.uniform(-0.1, 0.1)

        raw_id = self._cur.get("id", f"unknown_{self.episode_count}")
        try:
            instance_id = int(raw_id)
        except Exception:
            instance_id = str(raw_id)
        selected_labels = [self._cur['labels'][idx] for idx in self._selected_indices]
        has_match = any(selected_labels)
        self.episode_data = {
            "episode_id": self.episode_count,
            "instance_id": instance_id,
            "n_candidates": self._n,
            "selected_indices": self._selected_indices,
            "has_match": has_match,
            "actions": [],
            "start_time": datetime.now().isoformat()
        }
        if self.logger:
            self.logger.main_logger.info(
                f"Episode {self.episode_count}: n={self._n}, has_match={has_match}, selected={self._selected_indices[:5]}..."
            )
        return self._obs(), {}

    def _obs(self):
        N = self.cfg.MAX_N
        features = []
        conf_padded = np.zeros(N, dtype=np.float32)
        conf_padded[:self._n] = self._conf[:self._n]
        features.append(conf_padded)
        used_match_padded = np.zeros(N, dtype=np.float32)
        used_match_padded[:self._n] = self._used_match[:self._n]
        features.append(used_match_padded)
        compare_padded = np.zeros(N, dtype=np.float32)
        compare_padded[:self._n] = np.minimum(self._compare_count[:self._n] / 3.0, 1.0)
        features.append(compare_padded)                           
            
        if self._n > 0:
            conf_view = self._conf[:self._n]
            max_conf = float(np.max(conf_view))
            mean_conf = float(np.mean(conf_view))
            std_conf = float(np.std(conf_view))
            if self._n > 1:
                top2 = np.partition(conf_view, -2)[-2:]
                gap_conf = float(top2.max() - top2.min())
            else:
                gap_conf = 0.0
        else:
            max_conf = mean_conf = std_conf = gap_conf = 0.0
        features.append([
            self._cost,
            self._step / float(self.cfg.max_steps),
            max_conf,
            mean_conf,
            std_conf,
            gap_conf,
        ])
                                                         
                                     
        if self.history_len > 0:
            hist = list(self._recent_actions)[-self.history_len:]
                                                                                 
            action_hist = np.zeros((self.history_len, 4), dtype=np.float32)
            start = max(0, self.history_len - len(hist))
            for t, action_type in enumerate(hist[-self.history_len:]):
                col = None
                if 'MATCH' in action_type:
                    col = 0
                elif 'COMPARE' in action_type:
                    col = 1
                elif 'SELECT' in action_type:
                    col = 2
                elif 'DECIDE' in action_type:
                    col = 3
                if (col is not None) and (start + t < action_hist.shape[0]):
                    action_hist[start + t, col] = 1.0
            features.append(action_hist.flatten())
        else:
            features.append(np.zeros((0,), dtype=np.float32))
        if self.use_embeddings and self.embedding_model:
            anchor_emb = self._ep_anchor_emb if self._ep_anchor_emb is not None else np.zeros(int(self.cfg.embed_dim_out), dtype=np.float32)
            if self._n > 0 and self._ep_cand_embs:
                best_idx = int(np.argmax(self._conf[:self._n]))
                best_emb = self._ep_cand_embs[best_idx]
            else:
                best_emb = np.zeros(int(self.cfg.embed_dim_out), dtype=np.float32)
            features.append(anchor_emb)
            features.append(best_emb)
        obs = np.concatenate([np.array(f).flatten() for f in features]).astype(np.float32)
        if self.training:
            obs += np.random.normal(0, 0.005, size=obs.shape).astype(np.float32)
        return obs

    def _potential(self, conf: np.ndarray, labels: List[bool]) -> float:
        c = np.array(conf[:self._n], dtype=np.float32)
        y = np.array(labels[:self._n], dtype=bool)
        if self.cfg.shaping_type == "rank":
            if y.any():
                true_idx = np.where(y)[0]
                best_true = true_idx[np.argmax(c[y])]
                order = np.argsort(-c)
                ranks = np.empty_like(order)
                ranks[order] = np.arange(1, len(c) + 1)
                rank_true = int(ranks[best_true])
                return - float(rank_true) / max(1, self._n)
            else:
                return - float(np.max(c) if c.size else 0.0)
        if y.any():
            conf_pos = float(np.max(c[y]))
            conf_neg = float(np.max(c[~y])) if (~y).any() else -1.0
            return conf_pos - conf_neg
        else:
            return - float(np.max(c) if c.size else 0.0)

    def _get_embedding(self, text: str) -> np.ndarray:
        v = None
        try:
            with self._emb_lock:
                v = self._emb_cache.get(text, None)
        except Exception:
            with self._emb_lock:
                if text in self._emb_cache:
                    v = self._emb_cache[text]
        if v is not None:
            try:
                with self._emb_lock:
                    self._emb_cache.move_to_end(text)
            except Exception:
                pass
            return v
        if self.embedding_model is None:
            return np.zeros(int(getattr(self.cfg, "embed_dim_in", 384)), dtype=np.float32)
        with torch.inference_mode():
            emb = self.embedding_model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0].astype("float32")
        with self._emb_lock:
            self._emb_cache[text] = emb
            try:
                if len(self._emb_cache) > self._emb_cache_max:
                    self._emb_cache.popitem(last=False)
            except Exception:
                pass
        if getattr(self, "_emb_cache_path", None) and (len(self._emb_cache) % 10000 == 0):
            try:
                with open(self._emb_cache_path, "wb") as f:
                    pickle.dump(self._emb_cache, f, protocol=4)
            except Exception:
                pass
        return emb

    def _compress_multi(self, x384: np.ndarray) -> list:
        x = x384.astype(np.float32)
        if self._local_mean is not None:
            x = x - self._local_mean
        outs = []
        if self._proj_list:
            for P in self._proj_list:
                y = x @ P
                y = y / (np.linalg.norm(y) + 1e-12)
                outs.append(y.astype(np.float32))
        else:
            y = x[: int(self.cfg.embed_dim_out)].astype(np.float32)
            y = y / (np.linalg.norm(y) + 1e-12)
            outs.append(y)
        return outs

    def _compress_mean(self, x384: np.ndarray) -> np.ndarray:
        outs = self._compress_multi(x384)
        if len(outs) == 1:
            return outs[0]
        y = np.mean(np.stack(outs, axis=0), axis=0)
        y = y / (np.linalg.norm(y) + 1e-12)
        return y.astype(np.float32)

    def _perturb_embedding(self, emb: np.ndarray) -> np.ndarray:
        x = emb.copy().astype(np.float32)
        if self.cfg.embed_dropout_p > 0.0:
            mask = self.np_rng.random(x.shape) >= self.cfg.embed_dropout_p
            x = x * mask.astype(np.float32)
        if self.cfg.embed_noise_std > 0.0:
            noise = self.np_rng.normal(loc=0.0, scale=self.cfg.embed_noise_std, size=x.shape).astype(np.float32)
            x = x + noise
        if self._embed_rot is not None:
            x = self._embed_rot @ x
        norm = np.linalg.norm(x) + 1e-12
        x = x / norm
        return x

    def _get_action_type(self, action: int) -> str:
        if action < self.n_match_actions:
            return f"MATCH_{action}"
        elif action < self.n_match_actions + self.n_compare_actions:
            idx = action - self.n_match_actions
            if idx < len(self.compare_pairs):
                i, j = self.compare_pairs[idx]
                return f"COMPARE_{i}_{j}"
            return "COMPARE_INVALID"
        elif action < self.n_match_actions + self.n_compare_actions + self.n_select_actions:

            which = action - (self.n_match_actions + self.n_compare_actions)
            if 0 <= which < len(self.cfg.select_k_options):
                k_val = int(self.cfg.select_k_options[which])
            else:
                k_val = int(self.cfg.topk_select)
            return f"SELECT_k{k_val}"
        else:
            return f"DECIDE_{action - self.n_match_actions - self.n_compare_actions - self.n_select_actions}"

    def step(self, action: int):
        orig_action = action
        self._step += 1
        self.total_steps += 1
        mask = self.action_masks()
        cost_lambda = float(getattr(self.cfg, "reward_cost_lambda", 1.0))
        illegal_penalty = 0.0
        if not (isinstance(action, (int, np.integer)) and 0 <= int(action) < self.action_space.n and mask[int(action)]):
            illegal_penalty = 0.1
            allowed = np.where(mask)[0]
            if allowed.size > 0:
                action = int(allowed[0])
            else:
                action = int(np.clip(int(action) if isinstance(action, (int, np.integer)) else 0, 0, self.action_space.n - 1))
        if self.global_step_counter:
            self.global_step_counter.increment()
        if self.training and self._should_use_expert():
            state_info = {
                'n_candidates': self._n,
                'confidence': self._conf.copy(),
                'used_match': self._used_match.copy(),
                'compare_count': self._compare_count.copy(),
            }
            instance_info = {
                'anchor': self._cur['anchor'],
                'candidates': [self._cur['candidates'][idx] for idx in self._selected_indices],
                'selected_indices': self._selected_indices
            }
            expert_action = self.expert.get_action(self._obs(), self._step, state_info, instance_info)
            mask2 = self.action_masks()
            if mask2[int(expert_action)]:
                action = int(expert_action)
        action_type = self._get_action_type(action)
        anchor = self._cur["anchor"]
        cands = [self._cur["candidates"][idx] for idx in self._selected_indices]
        labels = [self._cur["labels"][idx] for idx in self._selected_indices]
        self._recent_actions.append(action_type)
        self._specific_action_count[action_type] = self._specific_action_count.get(action_type, 0) + 1
        action_record = {
            "step": self._step,
            "action": int(action),
            "type": action_type,
            "orig_action": (int(orig_action) if isinstance(orig_action, (int, np.integer)) else orig_action),
            "used_fallback": bool(illegal_penalty > 0.0),
            "anchor": anchor,
            "candidates": [
                {
                    "local_idx": int(i),
                    "global_idx": int(self._selected_indices[i]),
                    "text": cands[i],
                    "label": bool(labels[i]),
                } for i in range(self._n)
            ],
            "confidence_before": self._conf[:self._n].tolist() if self._n > 0 else [],
            "used_match_before": self._used_match[:self._n].tolist() if self._n > 0 else [],
            "compare_count_before": self._compare_count[:self._n].tolist() if self._n > 0 else [],
            "cost_before": float(self._cost),
        }
        self._action_history.append(action_record)
        repeat_penalty = 0.0
        if len(self._recent_actions) >= 4 and len(set(list(self._recent_actions)[-3:])) == 1:
            repeat_penalty = self.cfg.repeat_action_penalty
        reward = -cost_lambda * self.cfg.costs["per_step"] + repeat_penalty - illegal_penalty
        terminated = False
        truncated = False
        info: Dict[str, Any] = {}

        use_global_shaping = self.cfg.use_shaping and getattr(self.cfg, "use_global_potential", True)
        phi_before = self._potential(self._conf, labels) if use_global_shaping else 0.0

        if action < self.n_match_actions:
            i = int(action)
            if i < self._n:
                score = float(self.tools["matching"].match(anchor, cands[i]))                 
    
                old_conf = self._conf[i]
                gap = abs(score - 0.5)
                alpha = self.cfg.match_alpha_hi if gap >= self.cfg.match_margin else self.cfg.match_alpha_lo
                self._conf[i] = (1.0 - alpha) * old_conf + alpha * (score * 2 - 1)
                if abs(self._conf[i] - old_conf) > 0.1:
                    reward += self.cfg.bonus_good_action
                self._used_match[i] = 1.0
                self._cost += self.cfg.costs["matching"]
                reward -= cost_lambda * self.cfg.costs["matching"]
                action_record["match"] = {
                    "candidate_local": int(i),
                    "candidate_global": int(self._selected_indices[i]),
                    "candidate_text": cands[i],
                    "score": float(score),
                    "old_conf": float(old_conf),
                    "new_conf": float(self._conf[i]),
                    "alpha": float(alpha),
                }
                if use_global_shaping:
                    phi_after = self._potential(self._conf, labels)
                    reward += self.cfg.shaping_coef * (self.cfg.shaping_gamma * phi_after - phi_before)
                self._build_compare_pairs(self._n)
            else:
                reward -= 0.05

        elif action < self.n_match_actions + self.n_compare_actions:
            compare_idx = int(action) - self.n_match_actions
            if compare_idx < len(self.compare_pairs):
                i, j = self.compare_pairs[compare_idx]
                if i < self._n and j < self._n:
                    cmp_out = self.tools["comparing"].cmp_pair(anchor, cands[i], cands[j])

                    if isinstance(cmp_out, (tuple, list)) and len(cmp_out) >= 2:
                        winner, q = int(cmp_out[0]), float(cmp_out[1])
                    else:
                                                                   
                        winner, q = int(cmp_out), 0.75           

                    delta = float(q) - 0.5
                    gamma = (self.cfg.compare_gamma_hi if abs(delta) >= self.cfg.compare_margin else self.cfg.compare_gamma_lo)
                    conf_before_i = float(self._conf[i])
                    conf_before_j = float(self._conf[j])
                    self._conf[i] += gamma * (1.0 if winner == 0 else -1.0) * abs(delta)
                    self._conf[j] -= gamma * (1.0 if winner == 0 else -1.0) * abs(delta)
 
                    self._conf = np.clip(self._conf, -1.0, 1.0)
                    if self._compare_count[i] == 0 or self._compare_count[j] == 0:
                        reward += self.cfg.bonus_good_action * 0.5
                    self._compare_count[i] += 1
                    self._compare_count[j] += 1
                    self._cost += self.cfg.costs["comparing"]
                    reward -= cost_lambda * self.cfg.costs["comparing"]
                    action_record["compare"] = {
                        "pair_local": [int(i), int(j)],
                        "pair_global": [int(self._selected_indices[i]), int(self._selected_indices[j])],
                        "texts": [cands[i], cands[j]],
                        "winner": int(winner),
                        "q": float(q),
                        "gamma": float(gamma),
                        "conf_before": [conf_before_i, conf_before_j],
                        "conf_after": [float(self._conf[i]), float(self._conf[j])],
                    }
                    if use_global_shaping:
                        phi_after = self._potential(self._conf, labels)
                        reward += self.cfg.shaping_coef * (self.cfg.shaping_gamma * phi_after - phi_before)
                    self._build_compare_pairs(self._n)
                else:
                    reward -= 0.02
            else:
                reward -= 0.02

        elif action < self.n_match_actions + self.n_compare_actions + self.n_select_actions:
            which = int(action) - (self.n_match_actions + self.n_compare_actions)
            k = min(int(self.cfg.select_k_options[which]) if which < len(self.cfg.select_k_options) else int(self.cfg.topk_select), self._n)
                                        
            if 0 <= which < len(self.cfg.select_k_options):
                k = int(self.cfg.select_k_options[which])
            else:
                k = int(self.cfg.topk_select)
            k = min(k, self._n)
            if k > 0:
                top_indices = np.argsort(-self._conf[:self._n])[:k]

                action_record["select_k"] = int(k)
                action_record["select_top_local"] = [int(i) for i in top_indices.tolist()]
                action_record["select_top_global"] = [int(self._selected_indices[int(i)]) for i in top_indices.tolist()]
                action_record["select_top_texts"] = [cands[int(i)] for i in top_indices.tolist()]
                action_record["select_top_labels"] = [bool(labels[int(i)]) for i in top_indices.tolist()]
                action_record["select_mode"] = ("random" if isinstance(self.tools.get("selecting"), RandomSelecting) else "model")
                sel = self.tools["selecting"].select(anchor, [cands[int(i)] for i in top_indices])

                self._cost += self.cfg.costs["selecting"]
                reward -= cost_lambda * self.cfg.costs["selecting"]
                action_record["select_raw"] = (None if sel is None else int(sel))
                sel_valid = (sel is not None) and (0 <= int(sel) < len(top_indices))
                if sel_valid:
                                                       
                    action_record["confidence_before_topk"] = [float(self._conf[int(i)]) for i in top_indices]

                                                               
                    selected_local_idx = int(sel)                    
                    selected_idx = int(top_indices[selected_local_idx])                    
                                                 
                    action_record["select_choice_local"] = selected_local_idx
                    action_record["select_choice_global"] = int(self._selected_indices[selected_idx])
                    action_record["select_choice_text"] = cands[selected_idx]
 
                    self._conf[selected_idx] = min(self._conf[selected_idx] + 0.3, 1.0)
                    for idx in top_indices:
                        if int(idx) != selected_idx:
                            self._conf[int(idx)] -= 0.1
                    reward += self.cfg.bonus_good_action
                else:
                    action_record["select_choice_local"] = None
                    action_record["select_choice_global"] = None
                    action_record["select_choice_text"] = None
                                                
                    for idx in top_indices:
                        self._conf[int(idx)] -= 0.05
                self._conf = np.clip(self._conf, -1.0, 1.0)
                action_record["select_top_conf_after"] = [float(self._conf[int(i)]) for i in top_indices]
                                                 
                if not any(labels):
                                                         
                    reward -= 0.10
                if self.cfg.use_shaping:
                    if use_global_shaping:
                        phi_after = self._potential(self._conf, labels)
                        reward += self.cfg.shaping_coef * (self.cfg.shaping_gamma * phi_after - phi_before)
                                                                           
                    lbl_k = np.array([labels[int(i)] for i in top_indices], dtype=bool)
                    conf_k_before = np.array(
                        action_record.get("confidence_before_topk",
                                          [float(self._conf[int(i)]) for i in top_indices]),
                        dtype=np.float32
                    )
                    conf_k_after = np.array([self._conf[int(i)] for i in top_indices], dtype=np.float32)
                    def _local_phi(c, y):
                        if y.any():
                            pos = float(np.max(c[y]))
                            neg = float(np.max(c[~y])) if (~y).any() else -1.0
                            return pos - neg
                        else:
                            return - float(np.max(c) if c.size else 0.0)
                    phi_k_before = _local_phi(conf_k_before, lbl_k)
                    phi_k_after  = _local_phi(conf_k_after, lbl_k)
                                                      
                    reward += 0.5 * self.cfg.shaping_coef * (self.cfg.shaping_gamma * phi_k_after - phi_k_before)

        else:
            reward += 0.1
            decide_idx = int(action) - (self.n_match_actions + self.n_compare_actions + self.n_select_actions)
            if self._step < self.cfg.decide_min_steps:
                reward -= 0.1
                info['early_decision'] = True
            terminated = True
            any_true = any(bool(x) for x in labels)
            if decide_idx < self._n:
                is_correct = bool(labels[decide_idx])
                if is_correct:
                    reward += self.cfg.reward_correct
                    if self._step >= self.cfg.decide_min_steps:
                        saved_steps = self.cfg.max_steps - self._step
                        reward += self.cfg.bonus_efficiency * saved_steps
                else:
                    reward += self.cfg.reward_incorrect
                    if not any_true:
                        reward += self.cfg.reward_incorrect
                info['is_correct'] = is_correct
                info['decision'] = 'select'
                info['y_true_has_match'] = any_true
                info['y_true_correct_indices'] = [i for i, lab in enumerate(labels) if bool(lab)]
                info['y_pred_decide_idx'] = int(decide_idx)       

            elif decide_idx == self._n:
                true_indices = [i for i, lab in enumerate(labels) if bool(lab)]
                is_correct = not any_true
                if is_correct:
                    if self._step >= self.cfg.decide_min_steps:
                        saved_steps = self.cfg.max_steps - self._step
                        reward += self.cfg.bonus_efficiency * saved_steps
                    reward += self.cfg.reward_correct_none
                else:
                    reward -= float(len(true_indices))
                    reward += self.cfg.reward_incorrect_none
                info['is_correct'] = is_correct
                info['decision'] = 'none'
                info['y_true_has_match'] = any_true
                info['y_true_correct_indices'] = [i for i, lab in enumerate(labels) if bool(lab)]
                info['y_pred_decide_idx'] = None
            else:
                reward -= 0.2
                info['is_correct'] = False
                info['decision'] = 'invalid'
                info['y_true_has_match'] = any_true
                info['y_true_correct_indices'] = [i for i, lab in enumerate(labels) if bool(lab)]
                info['y_pred_decide_idx'] = None
    
                try:
                    maxc = float(np.max(self._conf[:self._n])) if self._n > 0 else 0.0
                except Exception:
                    maxc = 0.0
                if (not any_true) and maxc < 0.2 and self._step >= self.cfg.decide_min_steps:
                    reward += 0.2
        if self._step >= self.cfg.max_steps and not terminated:
            terminated = True
            info['timeout'] = True
            if self._n > 0:
                best_idx = int(np.argmax(self._conf[:self._n]))
                if (self._conf[best_idx] >= self.cfg.high_confidence_threshold) and (self._used_match[best_idx] == 1.0):
                    decide_idx = best_idx
                else:
                    decide_idx = self._n
            else:
                decide_idx = self._n
            any_true = any(bool(x) for x in labels)
            if decide_idx < self._n:
                is_correct = bool(labels[decide_idx])
                if is_correct:
                    reward += self.cfg.reward_correct
                    if self._step >= self.cfg.decide_min_steps:
                        saved_steps = self.cfg.max_steps - self._step
                        reward += self.cfg.bonus_efficiency * saved_steps
                else:
                    reward += self.cfg.reward_incorrect
                    if not any_true:
                        reward += self.cfg.reward_incorrect
                info['is_correct'] = is_correct
                info['decision'] = 'select'
                info['y_true_has_match'] = any_true
                info['y_true_correct_indices'] = [i for i, lab in enumerate(labels) if bool(lab)]
                info['y_pred_decide_idx'] = int(decide_idx)
            else:
                is_correct = not any_true
                if is_correct:
                    reward += self.cfg.reward_correct_none
                else:
                    reward += self.cfg.reward_incorrect_none
                info['is_correct'] = is_correct
                info['decision'] = 'none'
                info['y_true_has_match'] = any_true
                info['y_true_correct_indices'] = [i for i, lab in enumerate(labels) if bool(lab)]
                info['y_pred_decide_idx'] = None

        action_record["confidence_after"] = self._conf[:self._n].tolist() if self._n > 0 else []
        action_record["used_match_after"] = self._used_match[:self._n].tolist() if self._n > 0 else []
        action_record["compare_count_after"] = self._compare_count[:self._n].tolist() if self._n > 0 else []
        action_record["cost_after"] = float(self._cost)
        action_record["illegal_penalty"] = float(illegal_penalty)
        action_record["repeat_penalty"] = float(repeat_penalty)
        try:
            before = np.array(action_record.get("confidence_before", []), dtype=float)
            after = np.array(action_record.get("confidence_after", []), dtype=float)
            if before.shape == after.shape and before.size > 0:
                action_record["confidence_delta"] = (after - before).tolist()
        except Exception:
            pass
        try:
            action_record["cost_delta"] = float(action_record["cost_after"] - action_record.get("cost_before", 0.0))
        except Exception:
            pass
        try:
            action_record["decision_info"] = {
                "decision": info.get("decision"),
                "is_correct": info.get("is_correct"),
                "y_true_has_match": info.get("y_true_has_match"),
                "y_true_correct_indices": info.get("y_true_correct_indices"),
                "y_pred_decide_idx": info.get("y_pred_decide_idx"),
                "timeout": bool(info.get("timeout", False)),
            }
        except Exception:
            action_record["decision_info"] = {}
        action_record["terminated"] = bool(terminated)
        action_record["truncated"] = bool(truncated)
        action_record["reward"] = reward
                                                                                 
        if terminated:
            spec = self._specific_action_count
            calls_match   = int(sum(v for k, v in spec.items() if k.startswith("MATCH_")))
            calls_compare = int(sum(v for k, v in spec.items() if k.startswith("COMPARE_")))
            calls_select  = int(sum(v for k, v in spec.items() if k.startswith("SELECT_")))
            info['calls'] = {
                'match': calls_match,
                'compare': calls_compare,
                'select': calls_select,
            }
            info['total_steps'] = int(self._step)
                                                          
            info['n_candidates'] = int(self._n)
            info['selected_indices_global'] = [int(self._selected_indices[i]) for i in range(self._n)]
        if terminated:
            self.episode_data["actions"] = self._action_history
            self.episode_data["total_reward"] = sum(a["reward"] for a in self._action_history)
            self.episode_data["final_decision"] = info.get('decision', 'unknown')
            self.episode_data["is_correct"] = info.get('is_correct', False)
            self.episode_data["total_steps"] = self._step
            self.episode_data["total_cost"] = self._cost
            self.episode_data["end_time"] = datetime.now().isoformat()
                                                                                 
            try:
                info['action_types_by_step'] = [a.get('type', '') for a in self._action_history]
            except Exception:
                info['action_types_by_step'] = []
            if self.logger:
                self.logger.log_episode(self.episode_data)
                self.logger.main_logger.info(
                    f"  Episode end: {info.get('decision', 'timeout')} - "
                    f"{'SUCCESS' if info.get('is_correct', False) else 'FAILURE'}"
                )
        return self._obs(), reward, terminated, truncated, info

def make_tools(args):
                                      
    match_model = args.match_model or args.model
    compare_model = args.compare_model or args.model
    select_model = args.select_model or args.model

    def _maybe_random_override(tools_dict: Dict[str, object]) -> Dict[str, object]:
                                       
        if getattr(args, "random_select_test", False) and getattr(args, "test_only", False):
            tools_dict["selecting"] = RandomSelecting(seed=args.seed)
            print("[Tools] select   -> RandomSelecting (test-only override)")
        return tools_dict

    want_flan = set([s.strip() for s in (args.use_flan_for or "").split(",") if s.strip()])
                                                        
    if "flan-t5" in (match_model or "").lower():
        want_flan.add("matching")
    if "flan-t5" in (compare_model or "").lower():
        want_flan.add("compare")
    if "flan-t5" in (select_model or "").lower():
        want_flan.add("select")

    if args.simulator:
                                                                                          
        if getattr(args, 'sim_select_only', False):
            print("Simulator mode (select-only calibrated). Matching/Comparing use real models.")
            tools = {}
                      
            if 'matching' in want_flan and MatchingFlanT5 is not None:
                tools['matching'] = MatchingFlanT5(model_name=match_model, load_in_8bit=args.flan_8bit)
                print(f"[Tools] matching -> Flan-T5: {match_model}")
            else:
                tools['matching'] = MatchingVLLM(model_name=match_model, base_url=args.base_url)
                print(f"[Tools] matching -> vLLM/OpenAI: {match_model}")

                       
            if 'compare' in want_flan and ComparingFlanT5 is not None:
                tools['comparing'] = ComparingFlanT5(model_name=compare_model, load_in_8bit=args.flan_8bit)
                print(f"[Tools] compare  -> Flan-T5: {compare_model}")
            else:
                tools['comparing'] = ComparingVLLM(model_name=compare_model, base_url=args.base_url)
                print(f"[Tools] compare  -> vLLM/OpenAI: {compare_model}")

            tools['selecting'] = CalibratedSimSelecting(
                hit_mean=args.sel_hit_mean, hit_std=args.sel_hit_std,
                fp_mean=args.sel_fp_mean,   fp_std=args.sel_fp_std,
                none_mean=args.sel_none_mean, none_std=args.sel_none_std,
                seed=args.seed,
            )
            print(f"[Tools] select   -> CalibratedSimSelecting "
                  f"(μ_hit={args.sel_hit_mean}, μ_fp={args.sel_fp_mean}, μ_none={args.sel_none_mean})")

            return _maybe_random_override(tools)

                                      
        if getattr(args, 'perfect_simulator', True):
                                                                   
            print("Using Simulator (Perfect for match/compare, Calibrated for select)")

            tools = {
                'matching': PerfectSimMatching(),
                'comparing': PerfectSimComparing(noise_std=0.0, left_bias=0.5),
                'selecting': CalibratedSimSelecting(
                    hit_mean=args.sel_hit_mean, hit_std=args.sel_hit_std,
                    fp_mean=args.sel_fp_mean,   fp_std=args.sel_fp_std,
                    none_mean=args.sel_none_mean, none_std=args.sel_none_std,
                    seed=args.seed,
                ),
            }
        else:
            print("Using Heuristic Simulator")
            tools = {
                'matching': SimMatching(noise_std=0.02),
                'comparing': SimComparing(noise_std=0.02, left_bias=0.55),
                'selecting': SimSelecting(thr_none=0.2),
            }
        return _maybe_random_override(tools)

    tools = {}
              
    if "matching" in want_flan and MatchingFlanT5 is not None:
        tools["matching"] = MatchingFlanT5(model_name=match_model, load_in_8bit=args.flan_8bit)
        print(f"[Tools] matching -> Flan-T5: {match_model}")
    else:
        tools["matching"] = MatchingVLLM(model_name=match_model, base_url=args.base_url)
        print(f"[Tools] matching -> vLLM/OpenAI: {match_model}")

               
    if "compare" in want_flan and ComparingFlanT5 is not None:
        tools["comparing"] = ComparingFlanT5(model_name=compare_model, load_in_8bit=args.flan_8bit)
        print(f"[Tools] compare  -> Flan-T5: {compare_model}")
    else:
        tools["comparing"] = ComparingVLLM(model_name=compare_model, base_url=args.base_url)
        print(f"[Tools] compare  -> vLLM/OpenAI: {compare_model}")

               
    if "select" in want_flan and SelectingFlanT5 is not None:
        tools["selecting"] = SelectingFlanT5(model_name=select_model, load_in_8bit=args.flan_8bit)
        print(f"[Tools] select   -> Flan-T5: {select_model}")
    elif '4o' in (select_model or "").lower():
        tools["selecting"] = SelectingOpenAI(model_name=select_model, base_url=args.base_url)
        print(f"[Tools] select   -> OpenAI: {select_model}")
    else:
        tools["selecting"] = SelectingVLLM(model_name=select_model, base_url=args.base_url)
        print(f"[Tools] select   -> vLLM/OpenAI: {select_model}")
  

    return _maybe_random_override(tools)

def make_masked_env(env_class, tools, instances, cfg, embedding_model,
                    training, use_embeddings, env_id, global_step_counter, logger=None):
                                                                                             
    if isinstance(tools.get('matching'), PerfectSimMatching):
                             
        comp = tools.get("comparing")
        noise_std = getattr(comp, "noise_std", 0.0)
        left_bias = getattr(comp, "left_bias", 0.5)

                                      
        sel_tmpl = tools.get("selecting")
        if isinstance(sel_tmpl, CalibratedSimSelecting):
            env_sel = CalibratedSimSelecting(
                hit_mean = sel_tmpl.hit_mean,
                hit_std  = sel_tmpl.hit_std,
                fp_mean  = sel_tmpl.fp_mean,
                fp_std   = sel_tmpl.fp_std,
                none_mean= sel_tmpl.none_mean,
                none_std = sel_tmpl.none_std,
                                                
                seed     = (getattr(cfg, "proj_seed", 42) + int(env_id))
            )
        else:
                                                        
            env_sel = CalibratedSimSelecting()

        env_tools = {
            "matching":  PerfectSimMatching(),
            "comparing": PerfectSimComparing(noise_std=noise_std, left_bias=left_bias),
            "selecting": env_sel,
        }
    else:
                                                                                             
        env_tools = {}
        for name, t in tools.items():
            if hasattr(t, "clone_for_env"):
                env_tools[name] = t.clone_for_env(env_id)
            elif isinstance(t, CalibratedSimSelecting):
                                  
                env_tools[name] = CalibratedSimSelecting(
                    hit_mean=t.hit_mean, hit_std=t.hit_std,
                    fp_mean=t.fp_mean,   fp_std=t.fp_std,
                    none_mean=t.none_mean, none_std=t.none_std,
                    seed=(getattr(cfg, "proj_seed", 42) + int(env_id))
                )
            elif isinstance(t, RandomSelecting):
                env_tools[name] = RandomSelecting(
                    allow_none=getattr(t, "allow_none", True),
                    seed=(getattr(cfg, "proj_seed", 42) + int(env_id))
                )
            else:
                try:
                    env_tools[name] = type(t)()
                except Exception as e:
                    raise RuntimeError(f"Tool '{name}' is not cloneable; add clone_for_env()") from e

    base_env = env_class(
        tools=env_tools,
        instances=instances,
        cfg=cfg,
        embedding_model=embedding_model,
        training=training,
        use_embeddings=use_embeddings,
        env_id=env_id,
        global_step_counter=global_step_counter,
        logger=logger
    )
    if MASKABLE_PPO_AVAILABLE:
        return ActionMasker(base_env, lambda env: env.action_masks())
    else:
        return base_env
                         
def _unwrap_env(env):
    e = env
    if hasattr(e, "venv"):
        e = e.venv
    if hasattr(e, "envs"):
        e = e.envs[0]
    while hasattr(e, "env"):
        e = e.env
    return e

class ImprovedCallback(BaseCallback):
    def __init__(
        self,
        eval_env,
        train_eval_env=None,
        eval_freq: int = 10_000,
        patience: int = 20,
        save_path: str = "models/best_model.zip",
        verbose: int = 1,
        user_logger=None,
        drop_threshold: float = 0.20,
        ent_schedule=None,
        eval_full_val: bool = True,
        eval_n_val: int = 500,
        eval_n_train: int = 200,
        eval_stratify: bool = True,
        min_delta: float = 0.005,
        consec_improve: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.train_eval_env = train_eval_env
        self.eval_every = int(eval_freq)
        self.next_eval = self.eval_every
        self.patience = patience
        self.save_path = save_path
        self.user_logger = user_logger

        self.best_score = -float("inf")
        self.best_accuracy = 0.0
        self.no_improvement_count = 0
        self.drop_threshold = drop_threshold
        self.ent_schedule = ent_schedule
        self.best_macro_f1 = 0.0

        self._best_obs_rms = None
        self._best_ret_rms = None
        self.eval_full_val = eval_full_val
        self.eval_n_val = int(eval_n_val)
        self.eval_n_train = int(eval_n_train)
        self.eval_stratify = bool(eval_stratify)
        self.min_delta = float(min_delta)
        self.consec_improve = int(consec_improve)
        self._improve_streak = 0

        self._fixed_idx_train = None
        self._fixed_idx_val = None

    def _build_fixed_indices(self, base_env, target_n=None):
        if not hasattr(base_env, "instances"):
            return None
        N = len(base_env.instances)
        if N == 0:
            return []
        has_match = []
        for inst in base_env.instances:
            lbls = inst.get("labels", [])
            has_match.append(any(bool(x) for x in lbls))
        idx_all = list(range(N))
        if self.eval_full_val:
            return idx_all
        K = min(int(target_n or N), N)
        if self.eval_stratify:
            pos = [i for i, hm in enumerate(has_match) if hm]
            neg = [i for i, hm in enumerate(has_match) if not hm]
            p = len(pos) / max(N, 1)
            n_pos = max(1, int(round(K * p)))
            n_neg = K - n_pos
            rng = random.Random(999)
            rng.shuffle(pos); rng.shuffle(neg)
            selected = pos[:n_pos] + neg[:n_neg]
            selected.sort()
            return selected
        else:
            rng = random.Random(999)
            rng.shuffle(idx_all)
            return sorted(idx_all[:K])

    def _run_eval(self, venv, fixed_indices=None):
        base_eval_env = _unwrap_env(venv)
        if fixed_indices is not None:
            base_eval_env.fixed_eval_indices = list(fixed_indices)
            base_eval_env._eval_ptr = 0
            n_episodes = len(base_eval_env.fixed_eval_indices)
        else:
            base_eval_env.fixed_eval_indices = None
            n_episodes = min(50, len(base_eval_env.instances)) if hasattr(base_eval_env, "instances") else 50

        reward_list, correct, total = [], 0, 0
        TP_id, FP_id, FN_id = 0, 0, 0
        TP_none, FP_none, FN_none = 0, 0, 0

        for _ in range(n_episodes):
            obs_vec = venv.reset()
            obs_in = obs_vec[0] if isinstance(obs_vec, np.ndarray) and obs_vec.ndim == 2 else obs_vec
            done, ep_reward = False, 0.0
            last_info = None
            while not done:
                use_masks = MASKABLE_PPO_AVAILABLE and hasattr(base_eval_env, "action_masks")
                if use_masks:
                    masks = base_eval_env.action_masks()
                    if isinstance(masks, np.ndarray) and masks.ndim == 2:
                        masks = masks[0]
                    action, _ = self.model.predict(obs_in, deterministic=True, action_masks=masks)
                else:
                    action, _ = self.model.predict(obs_in, deterministic=True)
                obs_vec, rewards_vec, dones_vec, infos_vec = venv.step([int(action)])
                ep_reward += float(rewards_vec[0])
                done = bool(dones_vec[0])
                obs_in = obs_vec[0] if isinstance(obs_vec, np.ndarray) and obs_vec.ndim == 2 else obs_vec
                if done:
                    info0 = infos_vec[0] if isinstance(infos_vec, (list, tuple)) else infos_vec
                    last_info = info0
                    if isinstance(info0, dict) and ("is_correct" in info0):
                        total += 1
                        if info0["is_correct"]:
                            correct += 1
            reward_list.append(ep_reward)
            if isinstance(last_info, dict):
                decision = last_info.get("decision", None)
                pred_idx = last_info.get("y_pred_decide_idx", None)
                has_match = bool(last_info.get("y_true_has_match", False))
                true_set = set(last_info.get("y_true_correct_indices", []))
                if decision == "select":
                    if (pred_idx is not None) and (pred_idx in true_set):
                        TP_id += 1
                    else:
                        FP_id += 1
                if has_match and not (decision == "select" and (pred_idx in true_set if pred_idx is not None else False)):
                    FN_id += 1
                if decision == "none" and (not has_match):
                    TP_none += 1
                if decision == "none" and has_match:
                    FP_none += 1
                if decision != "none" and (not has_match):
                    FN_none += 1

        def _safe_div(a, b): return a / b if b > 0 else 0.0
        prec_id = _safe_div(TP_id, TP_id + FP_id)
        rec_id  = _safe_div(TP_id, TP_id + FN_id)
        f1_id   = _safe_div(2*prec_id*rec_id, prec_id + rec_id) if (prec_id + rec_id) > 0 else 0.0
        prec_none = _safe_div(TP_none, TP_none + FP_none)
        rec_none  = _safe_div(TP_none, TP_none + FN_none)
        f1_none   = _safe_div(2*prec_none*rec_none, prec_none + rec_none) if (prec_none + rec_none) > 0 else 0.0
        macro_f1 = (f1_id + f1_none) / 2.0
        avg_reward = float(np.mean(reward_list)) if reward_list else 0.0
        accuracy = correct / max(total, 1)
        metrics = dict(
            f1_id=f1_id, f1_none=f1_none, macro_f1=macro_f1,
            prec_id=prec_id, rec_id=rec_id,
            prec_none=prec_none, rec_none=rec_none,
            TP_id=TP_id, FP_id=FP_id, FN_id=FN_id,
            TP_none=TP_none, FP_none=FP_none, FN_none=FN_none,
            total_episodes=total
        )
        return avg_reward, accuracy, metrics

    def _save_best_vecnorm(self):
        train_vec = self.model.get_env()
        if isinstance(train_vec, VecNormalize):
            if getattr(train_vec, "norm_obs", False) and hasattr(train_vec, "obs_rms"):
                self._best_obs_rms = deepcopy(train_vec.obs_rms)
            else:
                self._best_obs_rms = None
            self._best_ret_rms = deepcopy(getattr(train_vec, "ret_rms", None))

    def _restore_best_vecnorm(self):
        train_vec = self.model.get_env()
        if isinstance(train_vec, VecNormalize):
            if getattr(train_vec, "norm_obs", False) and (self._best_obs_rms is not None):
                train_vec.obs_rms = deepcopy(self._best_obs_rms)
            if self._best_ret_rms is not None:
                train_vec.ret_rms = deepcopy(self._best_ret_rms)

    def _set_lr(self, new_lr: float):
        opt = self.model.policy.optimizer
        for g in opt.param_groups:
            g["lr"] = new_lr

    def _do_eval_once(self) -> bool:
        train_vec = self.model.get_env()
        if isinstance(train_vec, VecNormalize) and getattr(train_vec, "norm_obs", False) and hasattr(train_vec, "obs_rms"):
            self.eval_env.obs_rms = deepcopy(train_vec.obs_rms)
            if self.train_eval_env is not None:
                self.train_eval_env.obs_rms = deepcopy(train_vec.obs_rms)

        if self._fixed_idx_val is None:
            base_val_env = _unwrap_env(self.eval_env)
            self._fixed_idx_val = self._build_fixed_indices(
                base_val_env, target_n=(self.eval_n_val if not self.eval_full_val else None)
            )
        if (self.train_eval_env is not None) and (self._fixed_idx_train is None):
            base_train_env = _unwrap_env(self.train_eval_env)
            self._fixed_idx_train = self._build_fixed_indices(
                base_train_env, target_n=self.eval_n_train
            )

        print(f"\n{'='*60}")
        print(f"Evaluation at step {self.num_timesteps}", flush=True)

        train_avg, train_acc, train_m = (0.0, 0.0, {})
        if self.train_eval_env is not None:
            train_avg, train_acc, train_m = self._run_eval(self.train_eval_env, self._fixed_idx_train)
            print(
                f"  Train   -> AvgR: {train_avg:.3f}, Acc: {train_acc:.3f}, "
                f"F1_id: {train_m.get('f1_id',0):.3f}, F1_none: {train_m.get('f1_none',0):.3f}, "
                f"MacroF1: {train_m.get('macro_f1',0):.3f}",
                flush=True
            )

        val_avg, val_acc, val_m = self._run_eval(self.eval_env, self._fixed_idx_val)
        print(
            f"  Val     -> AvgR: {val_avg:.3f}, Acc: {val_acc:.3f}, "
            f"F1_id: {val_m.get('f1_id',0):.3f}, F1_none: {val_m.get('f1_none',0):.3f}, "
            f"MacroF1: {val_m.get('macro_f1',0):.3f}",
            flush=True
        )

        if self.user_logger is not None:
            self.user_logger.log_evaluation(
                {
                    "step": int(self.num_timesteps),
                    "train_avg_reward": train_avg,
                    "train_accuracy": train_acc,
                    "avg_reward": val_avg,
                    "accuracy": val_acc,
                    "train_f1_id": train_m.get("f1_id", 0.0),
                    "train_f1_none": train_m.get("f1_none", 0.0),
                    "train_macro_f1": train_m.get("macro_f1", 0.0),
                    "val_f1_id": val_m.get("f1_id", 0.0),
                    "val_f1_none": val_m.get("f1_none", 0.0),
                    "val_macro_f1": val_m.get("macro_f1", 0.0),
                }
            )

        self.logger.record("eval/val_accuracy", val_acc)
        self.logger.record("eval/val_avg_reward", val_avg)
        self.logger.record("eval/train_accuracy", train_acc)
        self.logger.record("eval/train_avg_reward", train_avg)
        self.logger.record("eval/val_f1_id", val_m.get("f1_id", 0.0))
        self.logger.record("eval/val_f1_none", val_m.get("f1_none", 0.0))
        self.logger.record("eval/val_macro_f1", val_m.get("macro_f1", 0.0))
        self.logger.record("eval/train_f1_id", train_m.get("f1_id", 0.0))
        self.logger.record("eval/train_f1_none", train_m.get("f1_none", 0.0))
        self.logger.record("eval/train_macro_f1", train_m.get("macro_f1", 0.0))
        self.logger.dump(self.num_timesteps)

        score = val_m.get("macro_f1", val_acc)
        partial_improve = score > (self.best_score + self.min_delta)
        if partial_improve:
            self._improve_streak += 1
        else:
            self._improve_streak = 0
        improved = self._improve_streak >= self.consec_improve
        if improved:
            self.best_score = score
            self.best_accuracy = val_acc
            self.best_macro_f1 = val_m.get("macro_f1", 0.0)
            self.no_improvement_count = 0
            self.model.save(self.save_path)
            self._save_best_vecnorm()
            print("New best model saved", flush=True)
                                                                            
            try:
                model_dir = Path(self.save_path).parent
                                                              
                train_vec = self.model.get_env()
                if isinstance(train_vec, VecNormalize):
                    vec_path = model_dir / "vec_normalize.pkl"
                    train_vec.save(str(vec_path))
                                                                           
                base_env = _unwrap_env(self.model.get_env())
                proj_src = getattr(getattr(base_env, "cfg", object()), "proj_path", None)
                dest_proj = model_dir / "random_projections.npz"
                if proj_src and os.path.exists(proj_src):
                    shutil.copyfile(proj_src, dest_proj)
                else:
                    P_list = getattr(base_env, "_proj_list", None)
                    if P_list:
                        np.savez(dest_proj, **{f"P{i}": P for i, P in enumerate(P_list)})
                print("Saved VecNormalize + projections next to best model.", flush=True)
            except Exception as e:
                print(f"Failed to persist VecNormalize/projections: {e}", flush=True)
        else:
            if partial_improve:
                pass
            else:
                self.no_improvement_count += 1
            if self.no_improvement_count >= self.patience:
                print("Early stopping! Maybe saved the best model already...", flush=True)
                print(f"{'='*60}\n", flush=True)
                return False

        if self.ent_schedule is not None:
            total = max(1, getattr(self.model, "_total_timesteps", 0))
            progress_remaining = max(0.0, 1.0 - (self.num_timesteps / float(total))) if total > 0 else 1.0
            new_ent = float(self.ent_schedule(progress_remaining))
            if getattr(self.model, "ent_coef", None) is None or abs(self.model.ent_coef - new_ent) > 1e-9:
                self.model.ent_coef = new_ent
                try:
                    self.logger.record("train/ent_coef", new_ent)
                except Exception:
                    pass

        print(f"{'='*60}\n", flush=True)
        return True

    def _on_step(self) -> bool:
                                         
        try:
            if self.num_timesteps < 100_000:
                if getattr(self.model, "target_kl", None) is not None and self.model.target_kl < 0.08:
                    self.model.target_kl = 0.08
            else:
                if getattr(self.model, "target_kl", None) is not None and self.model.target_kl > 0.04:
                    self.model.target_kl = 0.04
        except Exception:
            pass
        if self.num_timesteps < self.next_eval:
            return True
        keep_training = self._do_eval_once()
        self.next_eval += self.eval_every

        last_eval = self.user_logger.stats["evaluations"][-1] if self.user_logger and self.user_logger.stats["evaluations"] else None
        if last_eval:
            val_acc  = float(last_eval.get("accuracy", 0.0))
            val_mf1  = float(last_eval.get("val_macro_f1", 0.0))
            acc_drop  = val_acc <  self.best_accuracy * (1 - self.drop_threshold)
            mf1_drop  = val_mf1 <  self.best_macro_f1 * (1 - self.drop_threshold)
            if acc_drop or mf1_drop:
                reason = []
                if acc_drop: reason.append("ACC")
                if mf1_drop: reason.append("MACRO_F1")
                print(
                    "Metric drop detected [" + "/".join(reason) + "]: "
                    f"acc {val_acc:.3f}/{self.best_accuracy:.3f}, "
                    f"macroF1 {val_mf1:.3f}/{self.best_macro_f1:.3f} "
                    f"(threshold {self.drop_threshold:.0%})"
                )
                print("   Reverting to best model, restoring VecNormalize stats, lowering LR.")
                self.model.set_parameters(self.save_path)
                self._restore_best_vecnorm()
                cur_lr = self.model.policy.optimizer.param_groups[0]["lr"]
                self._set_lr(max(1e-5, float(cur_lr) * 0.5))
        return keep_training

                         
                
                         
def warmup_embedding_cache_texts(embedding_model, texts, cache_path: str, batch_size: int = 512):
                                                                                   
    if embedding_model is None or not texts:
        return 0
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    cache = {}
    total = len(texts)
    st = time.time()
    for i in range(0, total, batch_size):
        batch = texts[i:i+batch_size]
        with torch.inference_mode():
            embs = embedding_model.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
        for t, e in zip(batch, embs):
            cache[t] = e.astype("float32")
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f, protocol=4)
    print(f"[Warmup] Embedded {total} texts in {time.time()-st:.1f}s and saved to {cache_path}")
    return total
                
def main():
    parser = argparse.ArgumentParser(description="Optimized PPO Training for Entity Matching")
    parser.add_argument("--train_file", type=str, default="data/llm4em/abt-buy.csv")
    parser.add_argument("--test_file", type=str, default="data/llm4em/amazon-google.csv")
    parser.add_argument("--model", type=str, default="ISTA-DASLab/gemma-3-12b-it-GPTQ-4b-128g")
    parser.add_argument("--match_model", type=str, default=None, help="for matching: google/flan-t5-xl")
    parser.add_argument("--compare_model", type=str, default=None, help="for compare:google/flan-t5-xl")
    parser.add_argument("--select_model", type=str, default=None, help="for select:")
    parser.add_argument("--use_flan_for", type=str, default="", help="matching,compare")
    parser.add_argument("--flan_8bit", action="store_true", help="")
    parser.add_argument("--sim_select_only", action="store_true", help="only keep select as PerfectSimSelecting in simulator mode; matching/compare per non-simulator config (can use Flan-T5)")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--total_timesteps", type=int, default=500000)
    parser.add_argument("--eval_freq", type=int, default=10000)
    parser.add_argument("--emb_cache_capacity", type=int, default=200000)
    parser.add_argument("--emb_cache_path", type=str, default=None)
    parser.add_argument("--eval_cache_warmup", action="store_true", default=True)
    parser.add_argument("--no_eval_cache_warmup", action="store_true",
                        help="don't use embedding cache warmup")
    parser.add_argument("--eval_cache_bs", type=int, default=512)
    parser.add_argument("--eval_full_val", action="store_true", default=True)
    parser.add_argument("--eval_n_val", type=int, default=500)
    parser.add_argument("--eval_n_train", type=int, default=200)
    parser.add_argument("--eval_stratify", action="store_true", default=True)
    parser.add_argument("--min_delta", type=float, default=0.005)
    parser.add_argument("--consec_improve", type=int, default=2)
    parser.add_argument("--action_history_len", type=int, default=10, help="number of recent actions to encode as one-hot (MATCH/COMPARE/SELECT/DECIDE)")
    parser.add_argument("--select_k_options", type=str, default="4",help="set of k options for SELECT action, use comma to separate, e.g., 3,4,5,10")
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--n_steps", type=int, default=512)
                                                      
    parser.add_argument("--sel_hit_mean", type=float, default=0.90,
                        help="have true positive rate, for simulator SELECT action")
    parser.add_argument("--sel_hit_std", type=float, default=0.04,
                        help="have true positive rate, for simulator SELECT action")
    parser.add_argument("--sel_fp_mean", type=float, default=0.08,
                        help="Misselection probability baseline mean (scaled with k as 1 - (1-p)^(k-1))")
    parser.add_argument("--sel_fp_std", type=float, default=0.04,
                        help="Misselection probability baseline std")
    parser.add_argument("--sel_none_mean", type=float, default=0.85,
                        help="NONE sample rejection probability mean")
    parser.add_argument("--sel_none_std", type=float, default=0.05,
                        help="NONE sample rejection probability std")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--learning_rate_end", type=float, default=None)
    parser.add_argument("--no_shaping", action="store_true")
    parser.add_argument("--reward_cost_lambda", type=float, default=1.0,
                        help="Cost item reward weight λ")
    parser.add_argument("--shaping_coef", type=float, default=0.3)
    parser.add_argument("--shaping_gamma", type=float, default=0.99)
    parser.add_argument("--shaping_type", type=str, default="margin", choices=["margin", "rank"])
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    parser.add_argument("--simulator", action="store_true")
    parser.add_argument("--perfect_simulator", action="store_true", default=True)
    parser.add_argument("--use_embeddings", action="store_true")
    parser.add_argument("--use_curriculum", action="store_true")
    parser.add_argument("--use_expert", action="store_true")
    parser.add_argument("--shuffle_candidates", dest="shuffle_candidates", action="store_true", default=True,
                        help="During training, the candidate order is randomly shuffled for each episode (reduces position bias, enabled by default).")
    parser.add_argument("--no_shuffle_candidates", dest="shuffle_candidates", action="store_false",
                        help="At the end of each episode during training, the candidate order is randomly shuffled.")
    parser.add_argument("--balance_none", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("--load_model", type=str, help="Load model path")
    parser.add_argument("--random_select_test", action="store_true",
                        help="only for --test_only: select uses pure random selector (no real model loaded)")
    parser.add_argument("--curriculum_strategy", type=str, default="smart", choices=["none", "random", "smart"])
    parser.add_argument("--ensure_positive_prob", type=float, default=1.0)
    parser.add_argument("--proj_path", type=str, default=None, help="path/to/random_projections.npz")
    parser.add_argument("--proj_seed", type=int, default=42, help="path/to/random_projections.npz")
    parser.add_argument("--drop_threshold", type=float, default=0.15)
                                                     
                                                                                             
    parser.add_argument("--price_in_matching", type=str, default="0,0",
                        help="USD per 1K tokens for matching input price range: min,max")
    parser.add_argument("--price_out_matching", type=str, default="0,0",
                        help="USD per 1K tokens for matching output price range: min,max")
    parser.add_argument("--price_in_comparing", type=str, default="0,0",
                        help="USD per 1K tokens for comparing input price range: min,max")
    parser.add_argument("--price_out_comparing", type=str, default="0,0",
                        help="USD per 1K tokens for comparing output price range: min,max")
    parser.add_argument("--price_in_selecting", type=str, default="0,0",
                        help="USD per 1K tokens for selecting input price range: min,max")
    parser.add_argument("--price_out_selecting", type=str, default="0,0",
                        help="USD per 1K tokens for selecting output price range: min,max")
    parser.add_argument("--no_test_vis", action="store_true",
                        help="disable test-only visualization log")
    parser.add_argument("--no_run_logs", action="store_true",
                        help="disable runs/ppo/logs 与 runs/ppo/tensorboard")
    args = parser.parse_args()
                       
    if getattr(args, "no_eval_cache_warmup", False):
        args.eval_cache_warmup = False
    k_opts = [int(x) for x in args.select_k_options.replace(" ", "").split(",") if x]

    random.seed(args.seed)
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id += f"_{Path(args.train_file).stem}"
    run_id += f"_seed{args.seed}_bs{args.batch_size}_lr{args.learning_rate}"

    run_dir = Path("runs") / "ppo" / run_id
    tb_dir = run_dir / "tensorboard"
    mdl_dir = run_dir / "models"
    log_dir = run_dir / "logs"
    mdl_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_run_logs:
        for d in (tb_dir, log_dir):
            d.mkdir(parents=True, exist_ok=True)

    if args.emb_cache_path is None:
        args.emb_cache_path = str(run_dir / "embed_cache.pkl")
                                             
    if args.proj_path is None:
        args.proj_path = str(run_dir / "random_projections.npz")

    _config = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
               for k, v in vars(args).items()}
    _config.update({"run_id": run_id})
    with open(run_dir / "config.json", "w", encoding="utf-8") as _f:
        json.dump(_config, _f, indent=2, ensure_ascii=False)

    if not args.no_run_logs:
        try:
            from torch.utils.tensorboard import SummaryWriter as _TBWriter
            _hp_writer = _TBWriter(str((tb_dir / "hparams")))
            _hp_writer.add_hparams(_config, {"hp/placeholder": 0.0})
            _hp_writer.close()
        except Exception as _e:
            print("WARN: failed to log hparams to TensorBoard:", _e)

    print("simulator:", args.simulator)
    print("use_embeddings:", args.use_embeddings)
    print("use_curriculum:", args.use_curriculum)
    print("use_expert:", args.use_expert)
    print("balance_none:", args.balance_none)
    print("curriculum_strategy:", args.curriculum_strategy)
    print("ensure_positive_prob:", args.ensure_positive_prob)
    print("seed:", args.seed)
    print("test_only:", args.test_only)
    print("reward_cost_lambda:", args.reward_cost_lambda)

    print("\n" + "="*60)
    print("Optimized PPO Training with Action Masking")
    print("="*60)
    print(f"Device: {args.device}")
    print(f"MaskablePPO available: {MASKABLE_PPO_AVAILABLE}")

    detail_logger = None
    if not args.no_run_logs:
        detail_logger = DetailedLogger(str(log_dir), "em_rl", enable_action_log=bool(args.test_only))

    embedding_model = None
    if args.use_embeddings and SentenceTransformer:
        print("\nLoading embedding model...")
        embed_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device=embed_device)
        print(f"✔ Embedding model loaded")

    print(f"\nLoading data from: {args.train_file}")
    train_df = pd.read_csv(args.train_file)
    train_instances_full = build_instances(train_df)

    if args.balance_none:
        print("Balancing instances...")
        train_instances_full = smart_balance_instances(train_instances_full, seed=args.seed)

    split_idx = int(len(train_instances_full) * 0.85)
    train_instances = train_instances_full[:split_idx]
    val_instances = train_instances_full[split_idx:]

    print(f"  Training instances: {len(train_instances)}")
    print(f"  Validation instances: {len(val_instances)}")

    if args.use_embeddings and args.eval_cache_warmup and embedding_model:
        print("\nWarming up embedding cache for evaluation...")
        texts = []
        for inst in val_instances:
            texts.append(inst["anchor"])
            texts.extend(inst["candidates"])
        for inst in train_instances[: min(len(train_instances), 10000)]:
            texts.append(inst["anchor"])
            texts.extend(inst["candidates"])
        warmup_embedding_cache_texts(embedding_model, texts, args.emb_cache_path, batch_size=args.eval_cache_bs)

    if args.test_only:
        assert args.load_model, "--test_only 需要 --load_model 指向最优模型路径"

        print(f"\nLoading test data from: {args.test_file}")
        test_df = pd.read_csv(args.test_file)
        test_instances = build_instances(test_df)
        print(f"  Test instances: {len(test_instances)}")

                                       
        _model_dir = Path(args.load_model).parent
        _proj = _model_dir / "random_projections.npz"
        if _proj.exists():
            args.proj_path = str(_proj)
            print(f"[Proj] Reusing projection from {_proj}")
        else:
            print(f"[Proj] Not found at {_proj}, keep current proj_path={args.proj_path}")

        tools = make_tools(args)

        embedding_model = None
        if args.use_embeddings and SentenceTransformer:
            embed_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device=embed_device)

                                             
        if args.use_embeddings and args.eval_cache_warmup and embedding_model:
            texts = []
            for inst in test_instances:
                texts.append(inst["anchor"])
                texts.extend(inst["candidates"])
            texts = list(dict.fromkeys(texts))      
            warmup_embedding_cache_texts(embedding_model, texts, args.emb_cache_path, batch_size=args.eval_cache_bs)

        cfg = EMEnvConfig(
            emb_cache_capacity=args.emb_cache_capacity,
            emb_cache_path=args.emb_cache_path,
            eval_cache_warmup=args.eval_cache_warmup,
            eval_cache_bs=args.eval_cache_bs,
            proj_path=args.proj_path,
            proj_seed=args.proj_seed,
            curriculum_enabled=False,
            use_expert_demos=False,
            use_shaping=(not args.no_shaping),
            reward_cost_lambda=args.reward_cost_lambda,
            shaping_coef=args.shaping_coef,
            shaping_gamma=args.shaping_gamma,
            shaping_type=args.shaping_type,
            action_history_len=args.action_history_len,
            select_k_options=k_opts,
            shuffle_candidates=bool(getattr(args, "shuffle_candidates", True)),
        )

        def make_test_env():
            return make_masked_env(
                EMEnvOptimized, tools, test_instances, cfg,
                embedding_model, False, args.use_embeddings,
                args.seed + 10000, None, detail_logger
            )

        venv = DummyVecEnv([make_test_env])

        vec_path = str(_model_dir / "vec_normalize.pkl")
        if os.path.exists(vec_path):
            venv = VecNormalize.load(vec_path, venv)
            venv.training = False
            venv.norm_reward = False
            venv.norm_obs = False
            print(f"Loaded VecNormalize stats from {vec_path}")
        else:
            print("WARNING: VecNormalize stats not found; running without normalization.")

        model = MaskablePPO.load(args.load_model, env=venv, device=args.device)
        print(f"Loaded policy from: {args.load_model}")

                    
        base_env = _unwrap_env(venv)
        base_env.fixed_eval_indices = list(range(len(test_instances)))
        base_env._eval_ptr = 0

        def _safe_div(a, b): return a / b if b > 0 else 0.0

        n_episodes = len(test_instances)
        reward_list = []
        TP_id = FP_id = FN_id = TP_none = FP_none = FN_none = correct = total = 0
        total_match_calls = total_compare_calls = total_select_calls = total_steps_sum = 0
        pair_TP = pair_FP = pair_FN = pair_TN = 0
                                         
        episodes_for_viz = []

        for _ in range(n_episodes):
            obs = venv.reset()
                                
            obs_in = obs[0] if isinstance(obs, np.ndarray) and obs.ndim == 2 else obs

            done, ep_reward = False, 0.0
            last_info = None
            while not done:
                if MASKABLE_PPO_AVAILABLE and hasattr(base_env, "action_masks"):
                    masks = base_env.action_masks()
                                                          
                    if isinstance(masks, np.ndarray) and masks.ndim == 2:
                        masks = masks[0]
                    action, _ = model.predict(obs_in, deterministic=True, action_masks=masks)
                else:
                    action, _ = model.predict(obs_in, deterministic=True)

                obs, reward, dones, infos = venv.step([int(action)])
                ep_reward += float(reward[0])
                done = bool(dones[0])
                last_info = infos[0]
                            
                obs_in = obs[0] if isinstance(obs, np.ndarray) and obs.ndim == 2 else obs

            reward_list.append(ep_reward)
            if isinstance(last_info, dict) and ("is_correct" in last_info):
                total += 1
                if last_info["is_correct"]:
                    correct += 1

            decision = last_info.get("decision", None)
            pred_idx = last_info.get("y_pred_decide_idx", None)
            has_match = bool(last_info.get("y_true_has_match", False))
            true_set = set(last_info.get("y_true_correct_indices", []))

                                 
            calls = last_info.get("calls", None) if isinstance(last_info, dict) else None
            if calls is not None:
                total_match_calls   += int(calls.get("match", 0))
                total_compare_calls += int(calls.get("compare", 0))
                total_select_calls  += int(calls.get("select", 0))
            total_steps_sum += int(last_info.get("total_steps", 0)) if isinstance(last_info, dict) else 0

            if decision == "select":
                if (pred_idx is not None) and (pred_idx in true_set):
                    TP_id += 1
                else:
                    FP_id += 1
            if has_match and not (decision == "select" and (pred_idx is not None and pred_idx in true_set)):
                FN_id += 1
            if decision == "none" and (not has_match):
                TP_none += 1
            if decision == "none" and has_match:
                FP_none += 1
            if decision != "none" and (not has_match):
                FN_none += 1

            n = int(last_info.get("n_candidates", 0))
            if n == 0:
                n = int(getattr(base_env, "_n", 0))

            pred_set = set([int(pred_idx)]) if (decision == "select" and pred_idx is not None) else set()
            for i in range(n):
                is_true = (i in true_set)
                is_pred = (i in pred_set)
                if is_true and is_pred:
                    pair_TP += 1
                elif is_true and not is_pred:
                    pair_FN += 1
                elif (not is_true) and is_pred:
                    pair_FP += 1
                else:
                    pair_TN += 1

                                                 
            try:
                calls = last_info.get("calls", {}) if isinstance(last_info, dict) else {}
                n_local = int(last_info.get("n_candidates", getattr(base_env, "_n", 0) or 0))
                sel_glob = last_info.get("selected_indices_global", list(range(n_local)))
                true_local = last_info.get("y_true_correct_indices", []) or []
                true_global = [int(sel_glob[i]) for i in true_local if 0 <= int(i) < len(sel_glob)]
                episodes_for_viz.append({
                    "is_correct": bool(last_info.get("is_correct", False)),
                    "decision": last_info.get("decision", None),
                    "has_match": bool(last_info.get("y_true_has_match", False)),
                    "pred_idx": (None if last_info.get("y_pred_decide_idx", None) is None else int(last_info.get("y_pred_decide_idx"))),
                    "true_global": true_global,
                    "n_candidates": int(n_local),
                    "calls": {
                        "matching": int(calls.get("match", 0)),
                        "comparing": int(calls.get("compare", 0)),
                        "selecting": int(calls.get("select", 0)),
                    },
                    "total_steps": int(last_info.get("total_steps", 0)),
                    "action_types_by_step": list(last_info.get("action_types_by_step", [])),
                })
            except Exception:
                pass

        prec_id = _safe_div(TP_id, TP_id + FP_id)
        rec_id  = _safe_div(TP_id, TP_id + FN_id)
        f1_id   = _safe_div(2 * prec_id * rec_id, prec_id + rec_id) if (prec_id + rec_id) > 0 else 0.0
        prec_none = _safe_div(TP_none, TP_none + FP_none)
        rec_none  = _safe_div(TP_none, TP_none + FN_none)
        f1_none   = _safe_div(2 * prec_none * rec_none, prec_none + rec_none) if (prec_none + rec_none) > 0 else 0.0
        macro_f1 = (f1_id + f1_none) / 2.0
        avg_reward = float(np.mean(reward_list)) if reward_list else 0.0
        acc = correct / max(1, total)
        pair_prec = _safe_div(pair_TP, pair_TP + pair_FP)
        pair_rec  = _safe_div(pair_TP, pair_TP + pair_FN)
        pair_f1   = _safe_div(2 * pair_prec * pair_rec, pair_prec + pair_rec)
        avg_match   = total_match_calls   / max(1, n_episodes)
        avg_compare = total_compare_calls / max(1, n_episodes)
        avg_select  = total_select_calls  / max(1, n_episodes)
        avg_steps   = total_steps_sum     / max(1, n_episodes)

        print("\n===== TEST RESULTS =====")
        print(f"Episodes     : {total}")
        print(f"Avg Reward   : {avg_reward:.3f}")
        print(f"Accuracy     : {acc:.3f}")
        print(f"F1_id        : {f1_id:.3f}")
        print(f"F1_none      : {f1_none:.3f}")
        print(f"Macro-F1     : {macro_f1:.3f}")
        print(f"Avg Calls    : MATCH={avg_match:.2f}, COMPARE={avg_compare:.2f}, SELECT={avg_select:.2f}")
        print(f"Avg Steps    : {avg_steps:.2f}")
        print(f"Pair F1      : {pair_f1:.4f} (P={pair_prec:.4f}, R={pair_rec:.4f})")
        print("========================\n")

                                               
        def _parse_price_range(s: str) -> tuple:
            try:
                parts = [float(x) for x in (s or "0,0").split(",")]
                if len(parts) == 1:
                    return (parts[0], parts[0])
                return (min(parts[0], parts[1]), max(parts[0], parts[1]))
            except Exception:
                return (0.0, 0.0)

                                                               
        match_tool   = getattr(base_env, "tools", {}).get("matching")
        compare_tool = getattr(base_env, "tools", {}).get("comparing")
        select_tool  = getattr(base_env, "tools", {}).get("selecting")

        def _get_usage(tool):
            tc = getattr(tool, "token_calculator", None)
            if tc is None:
                return (0, 0)
                                                  
            pt = getattr(tc, "total_prompt_tokens", getattr(tc, "_prompt_tokens", 0))
            ct = getattr(tc, "total_completion_tokens", getattr(tc, "_completion_tokens", 0))
            print(f"[Usage] Tool {getattr(tool, 'name', str(tool))}: prompt_tokens={pt}, completion_tokens={ct}")
            try:
                return (int(pt), int(ct))
            except Exception:
                return (int(pt or 0), int(ct or 0))

        def _get_calls(tool):
            tc = getattr(tool, "token_calculator", None)
            if tc is None:
                return 0
            try:
                return int(getattr(tc, "total_calls", 0) or 0)
            except Exception:
                return 0

        usage = {
            "matching": _get_usage(match_tool),
            "comparing": _get_usage(compare_tool),
            "selecting": _get_usage(select_tool),
        }

        price_in = {
            "matching": _parse_price_range(args.price_in_matching),
            "comparing": _parse_price_range(args.price_in_comparing),
            "selecting": _parse_price_range(args.price_in_selecting),
        }
        price_out = {
            "matching": _parse_price_range(args.price_out_matching),
            "comparing": _parse_price_range(args.price_out_comparing),
            "selecting": _parse_price_range(args.price_out_selecting),
        }

        def _cost_range(prompt_tokens: int, completion_tokens: int, p_in: tuple, p_out: tuple) -> tuple:
                                             
            pt_1k = prompt_tokens / 1000.0
            ct_1k = completion_tokens / 1000.0
            cmin = pt_1k * p_in[0] + ct_1k * p_out[0]
            cmax = pt_1k * p_in[1] + ct_1k * p_out[1]
            return (cmin, cmax)

                                          
        cost_details = {}
        total_min = total_max = 0.0
        for k in ("matching", "comparing", "selecting"):
            pt, ctkn = usage[k]
            cmin, cmax = _cost_range(pt, ctkn, price_in[k], price_out[k])
            cost_details[k] = (cmin, cmax, pt, ctkn)
            total_min += cmin
            total_max += cmax

        print("Token usage (prompt/completion) and cost estimate:")
        for k in ("matching", "comparing", "selecting"):
            cmin, cmax, pt, ctkn = cost_details[k]
            pi = price_in[k]
            po = price_out[k]
            print(
                f"  {k:9s}: prompt={pt} tok, completion={ctkn} tok | "
                f"price_in={pi[0]:.4f}-{pi[1]:.4f}/1K, price_out={po[0]:.4f}-{po[1]:.4f}/1K | "
                f"cost={cmin:.4f} ~ {cmax:.4f} USD"
            )
        print(f"  TOTAL   : cost={total_min:.4f} ~ {total_max:.4f} USD\n")

                                                                                
        if not getattr(args, "no_test_vis", False):
            from pathlib import Path as _Path
            import json as _json
            import numpy as _np
            import matplotlib.pyplot as _plt
        
            ds_name = _Path(args.test_file).stem
            out_root = _Path("results/test_vis_gpt_20b")
            (out_root / "raw").mkdir(parents=True, exist_ok=True)
            (out_root / "charts").mkdir(parents=True, exist_ok=True)

                                                               
            episodes = list(episodes_for_viz)

                                                                           
            totals = {
                "matching": {
                    "pt": usage["matching"][0],
                    "ct": usage["matching"][1],
                    "calls": _get_calls(match_tool),
                },
                "comparing": {
                    "pt": usage["comparing"][0],
                    "ct": usage["comparing"][1],
                    "calls": _get_calls(compare_tool),
                },
                "selecting": {
                    "pt": usage["selecting"][0],
                    "ct": usage["selecting"][1],
                    "calls": _get_calls(select_tool),
                },
            }
            avg_tok_per_call = {}
            for k, v in totals.items():
                c = max(1, int(v.get("calls", 0)))
                avg_tok_per_call[k] = {
                    "pt": float(v.get("pt", 0)) / c,
                    "ct": float(v.get("ct", 0)) / c,
                }

                                                    
            p_in_mid = {k: 0.5 * (price_in[k][0] + price_in[k][1]) for k in price_in}
            p_out_mid = {k: 0.5 * (price_out[k][0] + price_out[k][1]) for k in price_out}

                                                     
            for ep in episodes:
                est_pt = 0.0
                est_ct = 0.0
                est_cost = 0.0
                for k in ("matching", "comparing", "selecting"):
                    cnt = int(ep["calls"].get(k, 0))
                    ptc = avg_tok_per_call[k]["pt"] * cnt
                    ctc = avg_tok_per_call[k]["ct"] * cnt
                    est_pt += ptc
                    est_ct += ctc
                    est_cost += (ptc / 1000.0) * p_in_mid[k] + (ctc / 1000.0) * p_out_mid[k]
                ep["est_prompt_tokens"] = float(est_pt)
                ep["est_completion_tokens"] = float(est_ct)
                ep["est_usd_cost"] = float(est_cost)

                                                                    
            raw_path = out_root / "raw" / f"{ds_name}.json"
            with open(raw_path, "w") as f:
                _json.dump({
                    "dataset": ds_name,
                    "episodes": episodes,
                    "avg_tok_per_call": avg_tok_per_call,
                    "prices_mid": {"in": p_in_mid, "out": p_out_mid},
                }, f, ensure_ascii=False, indent=2)

                                                 
            def _macro_f1_from_subset(eps):
                TP_id = FP_id = FN_id = TP_none = FP_none = FN_none = 0
                for e in eps:
                    decision = e.get("decision")
                    ok = bool(e.get("is_correct", False))
                    has_m = bool(e.get("has_match", False))
                    if decision == "select":
                        if ok:
                            TP_id += 1
                        else:
                            FP_id += 1
                    if has_m and not (decision == "select" and ok):
                        FN_id += 1
                    if decision == "none" and (not has_m):
                        TP_none += 1
                    if decision == "none" and has_m:
                        FP_none += 1
                    if decision != "none" and (not has_m):
                        FN_none += 1
                def sd(a,b):
                    return (a/ b) if b>0 else 0.0
                prec_id = sd(TP_id, TP_id + FP_id)
                rec_id  = sd(TP_id, TP_id + FN_id)
                f1_id   = (2*prec_id*rec_id/(prec_id+rec_id)) if (prec_id+rec_id)>0 else 0.0
                prec_n  = sd(TP_none, TP_none + FP_none)
                rec_n   = sd(TP_none, TP_none + FN_none)
                f1_n    = (2*prec_n*rec_n/(prec_n+rec_n)) if (prec_n+rec_n)>0 else 0.0
                return (f1_id + f1_n) / 2.0

                                     
            costs = _np.array([e.get("est_usd_cost", 0.0) for e in episodes], dtype=float)
            if costs.size == 0:
                budgets = []
                f1s = []
            else:
                qs = _np.linspace(0.0, 100.0, 21)
                thrs = _np.percentile(costs, qs)
                budgets = []
                f1s = []
                for thr in thrs:
                    subset = [e for e in episodes if e.get("est_usd_cost", 0.0) <= float(thr) + 1e-12]
                    if subset:
                        budgets.append(float(thr))
                        f1s.append(float(_macro_f1_from_subset(subset)))
                                           
                if not f1s:
                    budgets = [0.0]
                    f1s = [float(_macro_f1_from_subset(episodes))]

            _plt.figure(figsize=(6.5, 4.0))
            _plt.plot(budgets, f1s, marker='o', lw=2)
            _plt.xlabel('Budget (USD, estimated)')
            _plt.ylabel('Macro-F1')
            _plt.title(f'F1–@Budget Pareto: {ds_name}')
            _plt.grid(True, alpha=0.3)
            _plt.tight_layout()
            _plt.savefig(out_root / "charts" / f"f1_budget_{ds_name}.png", dpi=150)
            _plt.close()

                                                          
            pos_to_outcomes = {}
            for e in episodes:
                if not e.get("has_match", False):
                    continue
                tg = e.get("true_global", [])
                if not tg:
                    continue
                pos = int(tg[0])                   
                pos_to_outcomes.setdefault(pos, []).append(1.0 if e.get("is_correct", False) else 0.0)
            if pos_to_outcomes:
                xs = sorted(pos_to_outcomes.keys())
                ys = [float(_np.mean(pos_to_outcomes[x])) for x in xs]
            else:
                xs, ys = [], []
            _plt.figure(figsize=(7, 3.2))
            _plt.plot(xs, ys, marker='s')
            _plt.ylim(0, 1.0)
            _plt.xlabel('Positive Position (0-based)')
            _plt.ylabel('Success Rate')
            _plt.title(f'Position Sensitivity: {ds_name}')
            _plt.grid(True, alpha=0.3)
            _plt.tight_layout()
            _plt.savefig(out_root / "charts" / f"pos_sensitivity_{ds_name}.png", dpi=150)
            _plt.close()

                                     
                                                         
            act_map = {"MATCH":0, "COMPARE":1, "SELECT":2, "DECIDE":3}
            max_steps_seen = max([len(e.get("action_types_by_step", [])) for e in episodes] or [0])
            counts = _np.zeros((max_steps_seen, 4), dtype=float)
            denom  = _np.zeros((max_steps_seen,), dtype=float)
            for e in episodes:
                acts = e.get("action_types_by_step", [])
                for t, a in enumerate(acts):
                    denom[t] += 1.0
                    key = 3
                    if isinstance(a, str):
                        if a.startswith('MATCH'):
                            key = 0
                        elif a.startswith('COMPARE'):
                            key = 1
                        elif a.startswith('SELECT'):
                            key = 2
                        elif a.startswith('DECIDE'):
                            key = 3
                    counts[t, key] += 1.0
            freq = counts.copy()
            for t in range(max_steps_seen):
                if denom[t] > 0:
                    freq[t, :] /= denom[t]
            _plt.figure(figsize=(6.5, 3.8))
            _plt.imshow(freq.T, aspect='auto', cmap='viridis', interpolation='nearest', vmin=0, vmax=1)
            _plt.yticks([0,1,2,3], ['MATCH','COMPARE','SELECT','DECIDE'])
            _plt.xlabel('Step')
            _plt.title(f'Policy Behavior Heatmap: {ds_name}')
            _plt.colorbar(label='Frequency')
            _plt.tight_layout()
            _plt.savefig(out_root / "charts" / f"policy_heatmap_{ds_name}.png", dpi=150)
            _plt.close()

                                                                           
            try:
                import glob as _glob
                all_raw = sorted(_glob.glob(str(out_root / "raw" / "*.json")))
                all_eps = []
                for p in all_raw:
                    with open(p, "r") as f:
                        data = _json.load(f)
                        all_eps.extend(data.get("episodes", []))

                if all_eps:
                                        
                    costs_all = _np.array([e.get("est_usd_cost", 0.0) for e in all_eps], dtype=float)
                    qs = _np.linspace(0.0, 100.0, 21)
                    thrs = _np.percentile(costs_all, qs) if costs_all.size > 0 else _np.array([0.0])
                    budgets = []
                    f1s = []
                    for thr in thrs:
                        subset = [e for e in all_eps if e.get("est_usd_cost", 0.0) <= float(thr) + 1e-12]
                        if subset:
                            budgets.append(float(thr))
                            f1s.append(float(_macro_f1_from_subset(subset)))
                    _plt.figure(figsize=(6.5, 4.0))
                    _plt.plot(budgets, f1s, marker='o', lw=2)
                    _plt.xlabel('Budget (USD, estimated)')
                    _plt.ylabel('Macro-F1')
                    _plt.title('F1–@Budget Pareto: Overall')
                    _plt.grid(True, alpha=0.3)
                    _plt.tight_layout()
                    _plt.savefig(out_root / "charts" / "f1_budget_overall.png", dpi=150)
                    _plt.close()

                                                  
                    pos_to_out = {}
                    for e in all_eps:
                        if not e.get("has_match", False):
                            continue
                        tg = e.get("true_global", [])
                        if not tg:
                            continue
                        pos = int(tg[0])
                        pos_to_out.setdefault(pos, []).append(1.0 if e.get("is_correct", False) else 0.0)
                    xs = sorted(pos_to_out.keys())
                    ys = [float(_np.mean(pos_to_out[x])) for x in xs] if xs else []
                    _plt.figure(figsize=(7, 3.2))
                    _plt.plot(xs, ys, marker='s')
                    _plt.ylim(0, 1.0)
                    _plt.xlabel('Positive Position (0-based)')
                    _plt.ylabel('Success Rate')
                    _plt.title('Position Sensitivity: Overall')
                    _plt.grid(True, alpha=0.3)
                    _plt.tight_layout()
                    _plt.savefig(out_root / "charts" / "pos_sensitivity_overall.png", dpi=150)
                    _plt.close()

                                     
                    max_steps_seen = max([len(e.get("action_types_by_step", [])) for e in all_eps] or [0])
                    counts = _np.zeros((max_steps_seen, 4), dtype=float)
                    denom  = _np.zeros((max_steps_seen,), dtype=float)
                    for e in all_eps:
                        acts = e.get("action_types_by_step", [])
                        for t, a in enumerate(acts):
                            denom[t] += 1.0
                            key = 3
                            if isinstance(a, str):
                                if a.startswith('MATCH'):
                                    key = 0
                                elif a.startswith('COMPARE'):
                                    key = 1
                                elif a.startswith('SELECT'):
                                    key = 2
                                elif a.startswith('DECIDE'):
                                    key = 3
                            counts[t, key] += 1.0
                    freq = counts.copy()
                    for t in range(max_steps_seen):
                        if denom[t] > 0:
                            freq[t, :] /= denom[t]
                    _plt.figure(figsize=(6.5, 3.8))
                    _plt.imshow(freq.T, aspect='auto', cmap='viridis', interpolation='nearest', vmin=0, vmax=1)
                    _plt.yticks([0,1,2,3], ['MATCH','COMPARE','SELECT','DECIDE'])
                    _plt.xlabel('Step')
                    _plt.title('Policy Behavior Heatmap: Overall')
                    _plt.colorbar(label='Frequency')
                    _plt.tight_layout()
                    _plt.savefig(out_root / "charts" / "policy_heatmap_overall.png", dpi=150)
                    _plt.close()
            except Exception as _agg_e:
                print(f"[WARN] Overall aggregation failed: {_agg_e}")

                                              
            try:
                with open(out_root / "README.txt", "w") as f:
                    f.write("Per-dataset charts are saved as: f1_budget_<ds>.png, pos_sensitivity_<ds>.png, policy_heatmap_<ds>.png\n")
                    f.write("Overall charts: f1_budget_overall.png, pos_sensitivity_overall.png, policy_heatmap_overall.png\n")
            except Exception:
                pass

            

        return

    print(f"\nCreating tools (simulator={args.simulator})...")
    tools = make_tools(args)
    global_step_counter = GlobalStepCounter()
                                            
    if args.load_model:
        _model_dir = Path(args.load_model).parent
        _proj = _model_dir / "random_projections.npz"
        if _proj.exists():
            args.proj_path = str(_proj)
            print(f"[Proj] Reusing projection from {_proj}")
        else:
            print(f"[Proj] Not found at {_proj}, keep current proj_path={args.proj_path}")

    cfg = EMEnvConfig(
        emb_cache_capacity=args.emb_cache_capacity,
        emb_cache_path=args.emb_cache_path,
        eval_cache_warmup=args.eval_cache_warmup,
        eval_cache_bs=args.eval_cache_bs,
        proj_path=args.proj_path,
        proj_seed=args.proj_seed,
        curriculum_enabled=args.use_curriculum,
        use_expert_demos=args.use_expert,
        curriculum_balance_strategy=args.curriculum_strategy,
        curriculum_ensure_positive_prob=args.ensure_positive_prob,
        use_shaping=(not args.no_shaping),
        reward_cost_lambda=args.reward_cost_lambda,
        shaping_coef=args.shaping_coef,
        shaping_gamma=args.shaping_gamma,
        shaping_type=args.shaping_type,
        action_history_len=args.action_history_len,
        select_k_options=k_opts,   
        shuffle_candidates=bool(getattr(args, "shuffle_candidates", True)),
    )
    print(f"\nConfiguration:")
    print(f"  Curriculum: {cfg.curriculum_enabled}")
    print(f"  Expert demos: {cfg.use_expert_demos}")
    print(f"  Curriculum strategy: {cfg.curriculum_balance_strategy}")
    print(f"  Ensure positive prob: {cfg.curriculum_ensure_positive_prob}")
    print(f"  Initial candidates: {cfg.initial_n}")
    print(f"  Target candidates: {cfg.target_n}")
    print("  Use shaping: ", "Yes" if cfg.use_shaping else "No")

    def linear_schedule(start: float, end: float):
        return lambda progress_remaining: end + (start - end) * progress_remaining

    start_lr = args.learning_rate
    end_lr   = args.learning_rate_end or max(start_lr * 0.4, 1e-5)
    lr_sched = linear_schedule(start_lr, end_lr)
    ent_init   = 0.05
    ent_sched  = linear_schedule(0.05, 0.01)

    def env_fn(env_id):
        return make_masked_env(
            EMEnvOptimized, tools, train_instances, cfg,
            embedding_model, True, args.use_embeddings,
            env_id, global_step_counter, detail_logger
        )

    print(f"\nCreating {args.n_envs} parallel environments with normalization...")
    base_envs = make_vec_env(lambda: env_fn(random.randint(0, 10**9)),
                             n_envs=args.n_envs, vec_env_cls=DummyVecEnv)

                                            
    env = None
    if args.load_model:
        model_dir = Path(args.load_model).parent
        vec_path = model_dir / "vec_normalize.pkl"
        if vec_path.exists():
            env = VecNormalize.load(str(vec_path), base_envs)
            env.training = True
            env.norm_reward = False
            env.norm_obs = False
            print(f"[VecNormalize] restored from {vec_path}")
        else:
            print(f"[VecNormalize] NOT found at {vec_path}; creating fresh stats.")
    if env is None:
        env = VecNormalize(
            base_envs,
            norm_obs=False,
            norm_reward=False,
            clip_obs=10.0,
            clip_reward=10.0,
            gamma=0.99
        )

    def make_eval_env():
        return make_masked_env(
            EMEnvOptimized, tools, val_instances, cfg,
            embedding_model, False, args.use_embeddings,
            999, global_step_counter, None
        )
    eval_env = DummyVecEnv([make_eval_env])
    eval_env = VecNormalize(
        eval_env,
        norm_obs=False,
        norm_reward=False,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )
    try:
        base_e = _unwrap_env(eval_env)
        atexit.register(base_e.save_cache)
    except Exception:
        pass
    eval_env.training = False
    if getattr(env, "norm_obs", False) and hasattr(env, "obs_rms"):
        eval_env.obs_rms = deepcopy(env.obs_rms)

    def make_train_eval_env():
        return make_masked_env(
            EMEnvOptimized, tools, train_instances, cfg,
            embedding_model, False, args.use_embeddings,
            1001, global_step_counter, None
        )
    train_eval = DummyVecEnv([make_train_eval_env])
    train_eval = VecNormalize(
        train_eval,
        norm_obs=False,
        norm_reward=False,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )
    try:
        base_te = _unwrap_env(train_eval)
        atexit.register(base_te.save_cache)
    except Exception:
        pass
    train_eval.training = False
    if getattr(env, "norm_obs", False) and hasattr(env, "obs_rms"):
        train_eval.obs_rms = deepcopy(env.obs_rms)

    print("\nInitializing MaskablePPO model...")
    policy_kwargs = {
        "net_arch": dict(pi=[768,384,192], vf=[512, 256, 128]),
        "activation_fn": nn.ReLU,
        "share_features_extractor": False,
        "optimizer_class": torch.optim.AdamW,
        "optimizer_kwargs": dict(weight_decay=1e-4)
    }

    tb_root = None if args.no_run_logs else str(tb_dir.parent)
    model = MaskablePPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=args.seed,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        learning_rate=lr_sched,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.15,
        clip_range_vf=None,
        ent_coef=ent_init,
        vf_coef=0.6,
        max_grad_norm=0.5,
        target_kl=0.08,
        device=args.device,
        tensorboard_log=tb_root,
        policy_kwargs=policy_kwargs
    )

    if args.load_model:
        print(f"Loading model from: {args.load_model}")
                                                     
        model = MaskablePPO.load(args.load_model, env=env, device=args.device)
                                           
        try:
            model.target_kl = 0.08
        except Exception:
            pass
                                                    
        model.learning_rate = lr_sched
        model.lr_schedule = lr_sched
    callback = ImprovedCallback(
        eval_env,
        train_eval_env=train_eval,
        eval_freq=args.eval_freq,
        patience=args.patience,
        save_path=str(mdl_dir / "best_model.zip"),
        user_logger=detail_logger,
        drop_threshold=args.drop_threshold,
        ent_schedule=ent_sched,
    )

    print(f"\n{'='*60}")
    print("Starting Training")
    print(f"{'='*60}")
    print(f"Total timesteps: {args.total_timesteps}")
    print(f"n_envs: {args.n_envs}")
    print(f"n_steps: {args.n_steps}")
    print(f"batch_size: {args.batch_size}")
    print(f"learning_rate: {args.learning_rate}")
    if not args.no_run_logs:
        print(f"TensorBoard: tensorboard --logdir runs/ppo")
    else:
        print("TensorBoard logging: disabled (--no_run_logs)")
    print(f"{'='*60}\n")

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callback,
        progress_bar=True,
        log_interval=1,
        tb_log_name=(run_id if not args.no_run_logs else None)
    )

    print("\n✅ Training completed!")
    print(f"Best model saved to: {callback.save_path}")

    env.save(str(mdl_dir / "vec_normalize.pkl"))
    if detail_logger is not None:
        detail_logger.save_stats()
        detail_logger.plot_training_curves()

    print(f"Normalization statistics saved to: {mdl_dir / 'vec_normalize.pkl'}")
    if detail_logger is not None:
        print(f"Training logs and curves saved to: {log_dir}")

if __name__ == "__main__":
    main()
