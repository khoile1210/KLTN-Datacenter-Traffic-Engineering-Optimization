"""
ml_engine.routing — Adaptive Multi-Path Routing via Edge-Aware GAT + PPO (WP06).

Pure-PyTorch implementation designed for zero-shot topology generalization across
Clos / Spine-Leaf SDN topologies (no raw DPID features, dynamic candidate uplink scoring).
"""

from ml_engine.routing.reward_functions import (
    DEFAULT_REWARD_WEIGHTS,
    jains_fairness_index,
    compute_multi_objective_reward,
)
from ml_engine.routing.gat_model import EdgeAwareGAT, EdgeAwareGATLayer
from ml_engine.routing.ppo_agent import (
    GatPpoActorCritic,
    PPOAgent,
    PPOHyperParams,
)
from ml_engine.routing.dcn_env import DCNGymEnv

__all__ = [
    "DEFAULT_REWARD_WEIGHTS",
    "jains_fairness_index",
    "compute_multi_objective_reward",
    "EdgeAwareGAT",
    "EdgeAwareGATLayer",
    "GatPpoActorCritic",
    "PPOAgent",
    "PPOHyperParams",
    "DCNGymEnv",
]
