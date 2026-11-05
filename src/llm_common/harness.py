"""One benchmark implementation for every LLM agent.

The game loop, the paired-seat design, the call budget and the report live here so a new
agent (`src/jev`, `src/llm`, and whatever comes next) only has to say how to make itself:

    run(args, make_agent, label="LLMAgent")

`make_agent(seed)` returns an async context manager exposing `play_turn(env) -> int` and
the counters `calls`, `tokens_in`, `tokens_out`, `fallbacks`.

WHAT THE RUN MEASURES
---------------------
The agent plays a TEAM (seats 0+2 or 1+3, the convention of every ISMCTS harness); the
other three seats are played by the baseline. Each deal is played TWICE with the teams
swapped, so the pair shares a shuffle and only the side controls differ — Cuarenta deals
decide a lot, and pairing is the cheapest way to see a real difference through the noise.
The alternation also cancels the first-team edge (~52% for team 0 in this harness).

Every game's reward decomposition is asserted exactly (+1 per captured card, +2 caida,
+2 limpia, the carton points, WIN_BONUS for the win), so a counting bug is a failed game
rather than a wrong number.

The report also carries the transport counters: model calls, input/output tokens and the
CACHED share of the input (`prompt_tokens_details.cached_tokens`), which is what decides
how much a turn really costs when the system prompt is long and stable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from llm_common.baselines import build_baseline


class CallBudget:
    """A cap on total model calls across the run, shared by every game in the loop."""

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        self.used = 0

    def spend(self) -> None:
        self.used += 1
        if self.limit and self.used > self.limit:
            raise BudgetExceeded(f"model-call budget of {self.limit} exhausted")


class BudgetExceeded(RuntimeError):
    """The run's model-call budget ran out; the game stops instead of overspending."""


def paired_tasks(games: int, seed_base: int) -> List[dict]:
    """Games in pairs: deal i is played twice, once with the agent on each team."""
    return [{"seed": seed_base + i // 2, "team": i % 2} for i in range(games)]


async def play_game(task: dict, make_agent: Callable, args, budget: CallBudget) -> dict:
    """Play one game: the agent on `task['team']`, the baseline on the other team."""
    from env import WIN_BONUS, CuarentaEnv, TEAMS
    from utils import PointsReasons, has_reason

    seed = task["seed"]
    agent_team = task["team"]
    baseline_team = 1 - agent_team

    env = CuarentaEnv(seed=seed)
    env.reset(seed=seed)
    baseline = build_baseline(args.opponent, seed * 2 + 1,
                              ismcts_checkpoint=args.ismcts_checkpoint,
                              n_iter=args.n_iter, value_target=args.value_target)
    if hasattr(baseline, "reset"):
        baseline.reset(env)

    returns = [0.0, 0.0]
    caidas = [0, 0]
    limpias = [0, 0]
    captures = [0, 0]
    carton = [0, 0]
    plies = 0
    started = time.perf_counter()

    async with make_agent(seed) as agent:
        while not env.state.done:
            player = int(env.state.current_player)
            obs = env.observe(player)
            legal = env.legal_actions()

            if TEAMS[player] == agent_team:
                budget.spend()                     # counts before the call, not after
                index = await agent.play_turn(env)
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
        calls = getattr(agent, "calls", 0)
        tokens_in = getattr(agent, "tokens_in", 0)
        tokens_out = getattr(agent, "tokens_out", 0)
        tokens_cached = getattr(agent, "tokens_cached", 0)
        tokens_cache_written = getattr(agent, "tokens_cache_written", 0)
        fallbacks = getattr(agent, "fallbacks", 0)
        retries = getattr(agent, "retries", 0)
        last_error = getattr(agent, "last_error", None)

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
        "team": agent_team,
        "winner": winner,
        "won": 1 if winner == agent_team else 0,
        "score_for": int(env.state.scores[agent_team]),
        "score_against": int(env.state.scores[baseline_team]),
        "return_for": returns[agent_team],
        "return_against": returns[baseline_team],
        "caidas_for": caidas[agent_team],
        "caidas_against": caidas[baseline_team],
        "limpias_for": limpias[agent_team],
        "limpias_against": limpias[baseline_team],
        "plies": plies,
        "seconds": time.perf_counter() - started,
        "calls": calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens_cached": tokens_cached,
        "tokens_cache_written": tokens_cache_written,
        "fallbacks": fallbacks,
        "retries": retries,
        "last_error": last_error,
    }


async def run_game(task: dict, make_agent: Callable, args,
                   budget: CallBudget, semaphore: asyncio.Semaphore) -> dict:
    """One game behind the concurrency semaphore, with failures kept as rows."""
    async with semaphore:
        try:
            return await play_game(task, make_agent, args, budget)
        except BudgetExceeded as exc:            # stop spending, keep what finished
            return {"seed": task["seed"], "team": task["team"],
                    "error": f"BudgetExceeded: {exc}"}
        except Exception as exc:                 # keep the other games running
            return {"seed": task["seed"], "team": task["team"],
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


def report(rows: List[dict], args, elapsed: float, label: str) -> None:
    """Print one run: win rate with its interval, the metrics behind it, and the counters."""
    ok = [r for r in rows if "error" not in r]
    failed = [r for r in rows if "error" in r]
    model = getattr(args, "model", None) or "provider default"

    line = "=" * 72
    print(f"\n{line}")
    print(f"{label} vs {args.opponent}")
    print(f"games: {len(ok)} played" + (f", {len(failed)} FAILED" if failed else "")
          + f"   |   model {model}, decision {args.decision}, "
            f"{args.determinizations} determinization(s)" + (
                f", {args.n_iter} sims/move" if args.opponent == "ismcts" else ""))
    print(line)

    if not ok:
        print("no games completed")
        for row in failed[:5]:
            print(f"  seed {row['seed']} (agent on team {row['team']}) failed: {row['error']}")
        return

    wins = sum(r["won"] for r in ok)
    n = len(ok)
    rate, se, lo, hi = win_interval(wins, n)

    # With the teams alternating, an even match is 50%: only an interval clear of it is a
    # result. LLM runs are few by design, so this line is expected to be wide.
    verdict = (f"{label} is ahead" if lo > 0.5 else
               f"{args.opponent} is ahead" if hi < 0.5 else
               "no clear difference (the interval covers 50%)")

    print(f"{label} win rate: {rate:6.1%}  ({wins}/{n}, ±{se:.1%} se, "
          f"95% CI {lo:.1%}..{hi:.1%})")
    print(f"{args.opponent} win rate: {1 - rate:6.1%}")
    print(f"  -> {verdict}")
    print()
    print(f"{'':22s}{label:>10}{args.opponent:>10}")
    for label_, key in (("avg score", "score"), ("avg return", "return"),
                        ("avg caídas", "caidas"), ("avg limpias", "limpias")):
        print(f"  {label_:20s}{mean([r[key + '_for'] for r in ok]):>10.2f}"
              f"{mean([r[key + '_against'] for r in ok]):>10.2f}")
    print(f"  {'avg plies':20s}{mean([r['plies'] for r in ok]):>10.1f}{'':>10}")
    print(f"  {'avg seconds/game':20s}{mean([r['seconds'] for r in ok]):>10.1f}{'':>10}")

    print()
    for team in (0, 1):
        subset = [r for r in ok if r["team"] == team]
        if subset:
            print(f"  {label} on team {team} ({len(subset):3d} games): "
                  f"{mean([r['won'] for r in subset]):.1%} won")

    # Per deal: did the sides split it, or did one win both games?
    by_seed: Dict[int, List[dict]] = {}
    for r in ok:
        by_seed.setdefault(r["seed"], []).append(r)
    pairs = [rs for rs in by_seed.values() if len(rs) == 2]
    if pairs:
        sweeps = sum(1 for rs in pairs if sum(x["won"] for x in rs) == 2)
        splits = sum(1 for rs in pairs if sum(x["won"] for x in rs) == 1)
        shutouts = sum(1 for rs in pairs if sum(x["won"] for x in rs) == 0)
        print(f"  paired deals ({len(pairs)}): {label} swept {sweeps}, split {splits}, "
              f"lost both {shutouts}")

    # Token accounting, including the CACHED share of the input: with a long, stable system
    # prompt the cache is what makes a turn cheap, and providers bill it differently, so it
    # is worth seeing next to the totals rather than buried in a dashboard.
    total_in = sum(r["tokens_in"] for r in ok)
    total_out = sum(r["tokens_out"] for r in ok)
    total_cached = sum(r.get("tokens_cached", 0) for r in ok)
    total_written = sum(r.get("tokens_cache_written", 0) for r in ok)
    cached_share = f", {total_cached / total_in:.0%} of input" if total_in else ""
    written = f"{total_written} written" if total_written else "nothing written"
    print()
    print(f"  model calls   {sum(r['calls'] for r in ok)}"
          f"   tokens {total_in} in / {total_out} out"
          f"   cache {total_cached} read ({written}){cached_share}"
          f"   formatting fallbacks {sum(r['fallbacks'] for r in ok)}"
          f" (after {sum(r.get('retries', 0) for r in ok)} retries)")
    print(f"  per game      {mean([r['calls'] for r in ok]):.1f} calls, "
          f"{mean([r['tokens_in'] for r in ok]):.0f} in, "
          f"{mean([r['tokens_out'] for r in ok]):.0f} out, "
          f"{mean([r.get('tokens_cached', 0) for r in ok]):.0f} cached")

    if failed:
        print()
        for row in failed[:5]:
            print(f"  seed {row['seed']} (agent on team {row['team']}) failed: {row['error']}")
        if len(failed) > 5:
            print(f"  ... and {len(failed) - 5} more")

    print(f"\ntotal time: {elapsed:.1f}s")
    print(line)


# ---------------------------------------------------------------------------
# The shared CLI
# ---------------------------------------------------------------------------

def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Every LLM evaluator takes these; the entry point adds its own model/transport flags."""
    parser.add_argument("--opponent", type=str, default="heuristic",
                        choices=["random", "heuristic", "ismcts"],
                        help="who plays the three seats the agent does not (default heuristic)")
    parser.add_argument("--games", type=int, default=4,
                        help="number of games (default 4); each deal is played twice, once "
                             "per team assignment, so keep this even")
    parser.add_argument("--seed-base", type=int, default=800_000,
                        help="deal i uses seed seed_base + i (default 800000, which does "
                             "not overlap the trainers' evaluation seeds)")
    parser.add_argument("--ismcts-checkpoint", type=str,
                        default=str(Path(__file__).resolve().parent.parent / "checkpoints" / "best.pt"),
                        help="CuarentaNet checkpoint for --opponent ismcts")
    parser.add_argument("--value-target", type=str, default=None, choices=["win", "return"],
                        help="value target the ISMCTS checkpoint was trained with; default "
                             "reads it from the checkpoint's sidecar")
    parser.add_argument("--n-iter", type=int, default=200,
                        help="ISMCTS simulations per move for --opponent ismcts (default 200)")
    parser.add_argument("--decision", type=str, default="action", choices=["action", "card"],
                        help="'action' asks for the whole move (default); 'card' asks only "
                             "which card, and the capture is resolved by the rules")
    parser.add_argument("--determinizations", type=int, default=2,
                        help="sampled hidden-hand guesses shown to the model (0 disables)")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="games run in parallel, each with its own model client (default 1)")
    parser.add_argument("--max-calls", type=int, default=500,
                        help="abort the run after this many model calls (default 500); 0 "
                             "means no cap")
    parser.add_argument("--json", type=str, default=None,
                        help="write the per-game rows to this JSON file")


def run(args, make_agent: Callable, label: str) -> None:
    """Run the benchmark end to end: validate, play the paired games, report, write JSON."""
    if args.opponent == "ismcts" and not Path(args.ismcts_checkpoint).exists():
        raise SystemExit(f"ISMCTS checkpoint not found: {args.ismcts_checkpoint}")

    tasks = paired_tasks(args.games, args.seed_base)
    print(f"{label} vs {args.opponent}: {len(tasks)} games, {args.concurrency} in "
          f"parallel; about {60 * len(tasks)} model calls expected "
          f"(cap {args.max_calls or 'none'})")

    budget = CallBudget(args.max_calls)
    started = time.perf_counter()

    async def run_all() -> List[dict]:
        semaphore = asyncio.Semaphore(max(1, args.concurrency))
        return list(await asyncio.gather(
            *(run_game(task, make_agent, args, budget, semaphore) for task in tasks)))

    rows = asyncio.run(run_all())
    elapsed = time.perf_counter() - started
    report(rows, args, elapsed, label)

    if args.json:
        out = Path(args.json)
        out.write_text(json.dumps({"args": vars(args), "rows": rows}, indent=2))
        print(f"per-game rows -> {out}")
