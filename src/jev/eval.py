#!/usr/bin/env python3
"""
Benchmark the JevAgent against the three baselines that exist in this repo.

WHAT THIS MEASURES
------------------
One LLM player (`src/jev/agent.py`, the "jev" System One model) against a scripted
opponent, in complete games of cuarenta:

  --opponent random     a uniform random legal move. The floor: anything that loses to
                        this is not playing the game. Captures are mandatory, so it does
                        take cards it happens to be able to take.
  --opponent heuristic  the rule-based bot every other number in this project is measured
                        against (caida, limpia, biggest capture, random placement).
  --opponent ismcts     the trained CuarentaNet with its information-set search in front
                        of it — the strong baseline, and the bar the engine that ships has
                        to clear.

SEATS AND THE PAIRED DESIGN
---------------------------
The LLM plays a TEAM (seats 0+2 or 1+3, the same convention as every other ISMCTS
harness); the other three seats are played by the baseline. Each deal is played TWICE with
the teams swapped, so the two games share a shuffle and only the side controls differ —
Cuarenta deals decide a lot, and pairing is the cheapest way to see a real difference
through the noise. Metrics are reported from the LLM's point of view (`_for` / `_against`).

The alternation also cancels the first-team edge: a net-vs-itself mirror in this harness
sits at ~52% for team 0, so an unpaired 50% is not "even".

WHAT EACH GAME LEAVES BEHIND
----------------------------
Winner, both scores, both returns (the dense env reward, with the +1/card +2/caida
+2/limpia +carton +WIN_BONUS decomposition asserted, as in the other evaluators), caidas,
limpias, plies, wall-clock, and the LLM's own counters: model calls, tokens, and how often
an answer had to fall back to probabilities (a formatting failure, not a rules one). A
game that raises (an API error, the call budget running out) is reported as failed instead
of silently dropped.

COST
----
One call per turn the LLM's team owns, so a game is ~50-70 calls and `--games` multiplies
that. The runner prints its estimate up front and `--max-calls` aborts the run rather than
burning through a budget unattended. Games are sequential by default; `--concurrency N`
overlaps them (one HTTP client per game), which helps latency but raises the rate.

Usage:
    uv run src/jev/eval.py --games 4                          # vs the heuristic bot
    uv run src/jev/eval.py --games 8 --opponent random
    uv run src/jev/eval.py --games 8 --opponent ismcts \\
        --ismcts-checkpoint checkpoints-return/best_heuristic.pt --value-target return
    uv run src/jev/eval.py --games 4 --decision card --concurrency 2 --json jev.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
JEV_DIR = REPO_ROOT / "src" / "jev"
ISMCTS_DIR = REPO_ROOT / "src" / "ismcts"
for _path in (JEV_DIR, ISMCTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agent import JevAgent  # noqa: E402  (after the path shim: it imports the game core)


# ---------------------------------------------------------------------------
# Baselines: one callable each, returning an index into env.legal_actions()
# ---------------------------------------------------------------------------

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
                 max_history_len: int, device: str) -> None:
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
        """A new game: new tracker (its history is per game) and a seeded determinization RNG."""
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


def build_baseline(kind: str, seed: int, args) -> object:
    """One opponent object per game; `--opponent` picks which."""
    if kind == "random":
        return RandomBaseline(seed)
    if kind == "heuristic":
        return HeuristicBaseline(seed)
    if kind == "ismcts":
        return ISMCTSBaseline(args.ismcts_checkpoint, n_iter=args.n_iter,
                              value_target=args.value_target,
                              max_history_len=32, device="cpu")
    raise ValueError(f"unknown opponent {kind!r}")


# ---------------------------------------------------------------------------
# One game
# ---------------------------------------------------------------------------

class BudgetExceeded(RuntimeError):
    """The run's model-call budget ran out; the game stops instead of overspending."""


async def play_game(task: dict, args, budget: "CallBudget") -> dict:
    """Play one game: the LLM on `jev_team`, the baseline on the other team."""
    from env import WIN_BONUS, CuarentaEnv, TEAMS
    from utils import PointsReasons, has_reason

    seed = task["seed"]
    jev_team = task["jev_team"]
    baseline_team = 1 - jev_team

    env = CuarentaEnv(seed=seed)
    env.reset(seed=seed)
    baseline = build_baseline(args.opponent, seed * 2 + 1, args)
    if hasattr(baseline, "reset"):
        baseline.reset(env)

    returns = [0.0, 0.0]
    caidas = [0, 0]
    limpias = [0, 0]
    captures = [0, 0]
    carton = [0, 0]
    plies = 0
    started = time.perf_counter()

    async with JevAgent(
        model=args.model,
        timeout=args.timeout,
        decision=args.decision,
        n_determinizations=args.determinizations,
        rng_seed=seed,
    ) as jev:
        while not env.state.done:
            player = int(env.state.current_player)
            obs = env.observe(player)
            legal = env.legal_actions()

            if TEAMS[player] == jev_team:
                budget.spend()                     # counts before the call, not after
                index = await jev.play_turn(env)
            else:
                index = baseline.action(env, player, legal, env.state)

            # The ISMCTS search reads the whole public history, so every turn is recorded,
            # including the ones the LLM played.
            if hasattr(baseline, "record"):
                baseline.record(player, obs, index)

            # What the env is about to apply is exactly `legal[index]`, which is where the
            # +1-per-captured-card term of the reward comes from.
            played = legal[index]
            _obs, reward, _done, _truncated, info = env.step(index)

            team = TEAMS[player]
            returns[team] += float(reward)
            if played.capture:
                captures[team] += len(played.capture)
            # caida and limpia are mutually exclusive in the env's own reward (if/elif).
            reasons = info.get("reasons") or []
            if has_reason(reasons, PointsReasons.CAIDA):
                caidas[team] += 1
            elif has_reason(reasons, PointsReasons.LIMPIA):
                limpias[team] += 1
            # The carton is paid to the acting team on the move that ends a deal.
            carton[team] += int(info.get("carton_points") or 0)
            plies += 1

        winner = env.state.winner
        calls, tok_in, tok_out = jev.calls, jev.tokens_in, jev.tokens_out
        fallbacks, last_error = jev.fallbacks, jev.last_error

    if winner is None:
        raise RuntimeError("the game did not finish")

    # The harness must count what the env paid: +1 per captured card, +2 caida, +2 limpia,
    # the carton points and WIN_BONUS for the win, exactly.
    for team in (0, 1):
        won = 1 if winner == team else 0
        expected = (captures[team] + 2 * caidas[team] + 2 * limpias[team]
                    + carton[team] + WIN_BONUS * won)
        if abs(returns[team] - expected) > 1e-6:
            raise AssertionError(
                f"seed {seed}: team {team} accumulated return {returns[team]} but "
                f"captures + 2*caidas + 2*limpias + carton + WIN_BONUS*won = {expected}")

    return {
        "seed": seed,
        "jev_team": jev_team,
        "winner": winner,
        "jev_won": 1 if winner == jev_team else 0,
        "score_for": int(env.state.scores[jev_team]),
        "score_against": int(env.state.scores[baseline_team]),
        "return_for": returns[jev_team],
        "return_against": returns[baseline_team],
        "caidas_for": caidas[jev_team],
        "caidas_against": caidas[baseline_team],
        "limpias_for": limpias[jev_team],
        "limpias_against": limpias[baseline_team],
        "plies": plies,
        "seconds": time.perf_counter() - started,
        "calls": calls,
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "fallbacks": fallbacks,
        "last_error": last_error,
    }


class CallBudget:
    """A cap on total model calls across the run, shared by every game in the loop."""

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        self.used = 0

    def spend(self) -> None:
        self.used += 1
        if self.limit and self.used > self.limit:
            raise BudgetExceeded(f"model-call budget of {self.limit} exhausted")


async def run_game(task: dict, args, budget: CallBudget, semaphore: asyncio.Semaphore) -> dict:
    """One game behind the concurrency semaphore, with failures kept as rows."""
    async with semaphore:
        try:
            return await play_game(task, args, budget)
        except BudgetExceeded as exc:            # stop spending, keep what finished
            return {"seed": task["seed"], "jev_team": task["jev_team"],
                    "error": f"BudgetExceeded: {exc}"}
        except Exception as exc:                 # keep the other games running
            return {"seed": task["seed"], "jev_team": task["jev_team"],
                    "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else float("nan")


def win_interval(successes: int, n: int):
    """(rate, se, lo, hi) for a win rate, with the interval clamped to [0, 1]."""
    rate = successes / n if n else float("nan")
    se = float(np.sqrt(max(rate * (1.0 - rate), 1e-9) / n)) if n else float("nan")
    return rate, se, max(0.0, rate - 1.96 * se), min(1.0, rate + 1.96 * se)


def report(rows: List[dict], args, elapsed: float) -> None:
    ok = [r for r in rows if "error" not in r]
    failed = [r for r in rows if "error" in r]

    line = "=" * 72
    print(f"\n{line}")
    print(f"JevAgent (LLM) vs {args.opponent}")
    print(f"games: {len(ok)} played" + (f", {len(failed)} FAILED" if failed else "")
          + f"   |   model {args.model or 'SDK default'}, decision {args.decision}, "
            f"{args.determinizations} determinization(s)" + (
                f", {args.n_iter} sims/move" if args.opponent == "ismcts" else ""))
    print(line)

    if not ok:
        print("no games completed")
        for row in failed[:5]:
            print(f"  seed {row['seed']} (LLM on team {row['jev_team']}) failed: {row['error']}")
        return

    wins = sum(r["jev_won"] for r in ok)
    n = len(ok)
    rate, se, lo, hi = win_interval(wins, n)

    # With the teams alternating, an even match is 50%: only an interval clear of it is a
    # result. The games are few by LLM standards, so this line is expected to be wide.
    verdict = ("LLM is ahead" if lo > 0.5 else
               f"{args.opponent} is ahead" if hi < 0.5 else
               "no clear difference (the interval covers 50%)")

    print(f"LLM win rate:  {rate:6.1%}  ({wins}/{n}, ±{se:.1%} se, 95% CI {lo:.1%}..{hi:.1%})")
    print(f"{args.opponent} win rate: {1 - rate:6.1%}")
    print(f"  -> {verdict}")
    print()
    print(f"{'':22s}{'LLM':>10}{args.opponent:>10}")
    for label, key in (("avg score", "score"), ("avg return", "return"),
                       ("avg caídas", "caidas"), ("avg limpias", "limpias")):
        print(f"  {label:20s}{mean([r[key + '_for'] for r in ok]):>10.2f}"
              f"{mean([r[key + '_against'] for r in ok]):>10.2f}")
    print(f"  {'avg plies':20s}{mean([r['plies'] for r in ok]):>10.1f}{'':>10}")
    print(f"  {'avg seconds/game':20s}{mean([r['seconds'] for r in ok]):>10.1f}{'':>10}")

    print()
    for team in (0, 1):
        subset = [r for r in ok if r["jev_team"] == team]
        if subset:
            print(f"  LLM on team {team} ({len(subset):3d} games): "
                  f"{mean([r['jev_won'] for r in subset]):.1%} won")

    # Per deal: did the sides split it, or did one win both games?
    by_seed: Dict[int, List[dict]] = {}
    for r in ok:
        by_seed.setdefault(r["seed"], []).append(r)
    pairs = [rs for rs in by_seed.values() if len(rs) == 2]
    if pairs:
        sweeps = sum(1 for rs in pairs if sum(x["jev_won"] for x in rs) == 2)
        splits = sum(1 for rs in pairs if sum(x["jev_won"] for x in rs) == 1)
        shutouts = sum(1 for rs in pairs if sum(x["jev_won"] for x in rs) == 0)
        print(f"  paired deals ({len(pairs)}): LLM swept {sweeps}, split {splits}, "
              f"lost both {shutouts}")

    print()
    print(f"  model calls   {sum(r['calls'] for r in ok)}"
          f"   tokens {sum(r['tokens_in'] for r in ok)} in / "
          f"{sum(r['tokens_out'] for r in ok)} out"
          f"   formatting fallbacks {sum(r['fallbacks'] for r in ok)}")

    if failed:
        print()
        for row in failed[:5]:
            print(f"  seed {row['seed']} (LLM on team {row['jev_team']}) failed: {row['error']}")
        if len(failed) > 5:
            print(f"  ... and {len(failed) - 5} more")

    print(f"\ntotal time: {elapsed:.1f}s")
    print(line)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the JevAgent against random / heuristic / ISMCTS opponents.")
    parser.add_argument("--opponent", type=str, default="heuristic",
                        choices=["random", "heuristic", "ismcts"],
                        help="who plays the three seats the LLM does not (default heuristic)")
    parser.add_argument("--games", type=int, default=4,
                        help="number of games (default 4); each deal is played twice, once "
                             "per team assignment, so keep this even")
    parser.add_argument("--seed-base", type=int, default=800_000,
                        help="deal i uses seed seed_base + i (default 800000, which does "
                             "not overlap the trainers' evaluation seeds)")
    parser.add_argument("--ismcts-checkpoint", type=str,
                        default=str(REPO_ROOT / "checkpoints" / "best.pt"),
                        help="CuarentaNet checkpoint for --opponent ismcts")
    parser.add_argument("--value-target", type=str, default=None, choices=["win", "return"],
                        help="value target the ISMCTS checkpoint was trained with; default "
                             "reads it from the checkpoint's sidecar")
    parser.add_argument("--n-iter", type=int, default=200,
                        help="ISMCTS simulations per move for --opponent ismcts (default 200)")
    parser.add_argument("--model", type=str, default=None,
                        help="System One model name (default: the SDK's, i.e. TYPESAFE_DEFAULT_MODEL "
                             "or jev-latest)")
    parser.add_argument("--decision", type=str, default="action", choices=["action", "card"],
                        help="'action' asks for the whole move (default); 'card' asks only "
                             "which card, and the capture is resolved by the rules")
    parser.add_argument("--determinizations", type=int, default=2,
                        help="sampled hidden-hand guesses shown to the model (0 disables)")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="seconds per model call (default 30)")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="games run in parallel, each with its own model client (default 1)")
    parser.add_argument("--max-calls", type=int, default=500,
                        help="abort the run after this many model calls (default 500); 0 "
                             "means no cap")
    parser.add_argument("--json", type=str, default=None,
                        help="write the per-game rows to this JSON file")
    args = parser.parse_args()

    if args.opponent == "ismcts":
        if not Path(args.ismcts_checkpoint).exists():
            raise SystemExit(f"ISMCTS checkpoint not found: {args.ismcts_checkpoint}")

    # PAIRED DESIGN: each deal is played twice, once with the LLM on each team.
    tasks = [{"seed": args.seed_base + i // 2, "jev_team": i % 2} for i in range(args.games)]
    per_game_calls = 60                          # ~half the plies of a ~120-ply game
    print(f"JevAgent vs {args.opponent}: {len(tasks)} games, "
          f"{args.concurrency} in parallel; about {per_game_calls * len(tasks)} model "
          f"calls expected (cap {args.max_calls or 'none'})")

    budget = CallBudget(args.max_calls)
    started = time.perf_counter()

    async def run_all() -> List[dict]:
        semaphore = asyncio.Semaphore(max(1, args.concurrency))
        return list(await asyncio.gather(
            *(run_game(task, args, budget, semaphore) for task in tasks)))

    rows = asyncio.run(run_all())
    elapsed = time.perf_counter() - started
    report(rows, args, elapsed)

    if args.json:
        out = Path(args.json)
        out.write_text(json.dumps({"args": vars(args), "rows": rows}, indent=2))
        print(f"per-game rows -> {out}")


if __name__ == "__main__":
    main()
