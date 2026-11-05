"""The scripted opponents every LLM evaluator plays against.

Three baselines, one interface: something with `action(env, player, legal, state) -> int`
(an index into `env.legal_actions()`), plus an optional `record(player, obs, index)` for the
agents that carry per-game history, and an optional `reset(env)` for a new game.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

import sys
from pathlib import Path

ISMCTS_DIR = Path(__file__).resolve().parent.parent / "ismcts"
if str(ISMCTS_DIR) not in sys.path:
    sys.path.insert(0, str(ISMCTS_DIR))


class HeuristicBaseline:
    """The rule-based bot, played identically on all three seats it controls."""

    def __init__(self, seed: int) -> None:
        from heuristic_agent import HeuristicAgent
        self._agent = HeuristicAgent(seed=seed)

    def action(self, env, player: int, legal: Sequence, state) -> int:
        return legal.index(self._agent.act(env, player))


class RandomBaseline:
    """A uniform random legal move."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def action(self, env, player: int, legal: Sequence, state) -> int:
        return self._rng.randrange(len(legal))


class ISMCTSBaseline:
    """The trained net with the ISMCTS search in front of it (the strong baseline)."""

    def __init__(self, checkpoint: str, *, n_iter: int, value_target: Optional[str],
                 max_history_len: int = 32, device: str = "cpu") -> None:
        import torch

        torch.set_num_threads(1)
        from history import HistoryTracker
        from network import CuarentaNet
        from network_ismcts_1 import NetworkISMCTS

        self._rng = random.Random(0)
        self._ismcts = NetworkISMCTS
        self._HistoryTracker = HistoryTracker
        self._net = CuarentaNet.from_checkpoint(checkpoint, value_target=value_target)
        self._net.eval()
        self._n_iter = n_iter
        self._max_history_len = max_history_len
        self._device = device
        self._searcher = None
        self._tracker = None

    def reset(self, env) -> None:
        """A new game: a new tracker (its history is per game) and a seeded determinization RNG."""
        self._tracker = self._HistoryTracker(env)
        self._searcher = self._ismcts(
            env, self._net, self._tracker,
            n_iter=self._n_iter,
            max_history_len=self._max_history_len,
            leaf_value_mode="net",
            max_rollout_len=512,
            rng=random.Random(self._rng.randrange(2 ** 31)),
            dirichlet_eps=0.0,        # greedy evaluation: no exploration noise
            device=self._device,
        )

    def record(self, player: int, obs: dict, action_index: int) -> None:
        """Feed every turn to the search's history, whoever played it."""
        if self._tracker is not None:
            self._tracker.record(player, obs, action_index)

    def action(self, env, player: int, legal: Sequence, state) -> int:
        visits = self._searcher.search(root_player=player)
        if sum(visits.values()) == 0:
            return self._rng.randrange(len(legal))
        return max(visits, key=visits.get)


def build_baseline(kind: str, seed: int, *, ismcts_checkpoint: Optional[str] = None,
                   n_iter: int = 200, value_target: Optional[str] = None) -> object:
    """One opponent object per game; `--opponent` picks which."""
    if kind == "random":
        return RandomBaseline(seed)
    if kind == "heuristic":
        return HeuristicBaseline(seed)
    if kind == "ismcts":
        if not ismcts_checkpoint:
            raise ValueError("--opponent ismcts needs --ismcts-checkpoint")
        return ISMCTSBaseline(ismcts_checkpoint, n_iter=n_iter, value_target=value_target)
    raise ValueError(f"unknown opponent {kind!r}")
