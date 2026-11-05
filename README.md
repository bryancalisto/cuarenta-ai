# 🃏 Cuarenta AI

<br>
<p align="center">
  <img src="images/thumbnail.png" alt="The deployed game: playing cuarenta against the engine in the browser" style="width: 60%;" />
</p>

<br>

## TL;DR

I built an AI engine for the cuarenta game. The engine consists of a neural network trained by self-play reinforcement learning that plays **with search**: an Information Set Monte Carlo Tree Search ([ISMCTS](https://arxiv.org/html/2407.21178v1)) samples hidden-card worlds consistent with what the acting player knows, searches them, and aggregates the outcome from multiple simulations. The same network guides the search (the policy) and evaluates its leaves (the value) in an [AlphaGo](https://deepmind.google/research/alphago/) inspired style. Against a handwritten heuristic-based player (that plays like a human that knows the rules and takes advantage of rewarding actions, but does not have very good memory of past turns), the raw policy on its own is a coin flip (49.0% ±3.5% over 200 games), while the same weights played with the search reach 77.5% ±3.5% over 200 games (72.0% at 128 search simulations). The engine is also shipped as a playable game: a Go service that runs the exported model (ONNX), and a SvelteKit UI where you can play against it. The two experiments that did **not** work so well are as informative as the one that did: a ReBeL-style solver, and a policy with no search at all trained with PPO. After the initial experiments I also built LLM-based agents with [jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) and OpenAI's [GPT 4o mini](https://developers.openai.com/api/docs/models/gpt-4o-mini). The ISMCTS agent was superior.

<br>

**All the models played against the heuristic agent and against each other** head to head, except the LLM-based agents; I tested these later in less games (limited budget in my LLM APIs' accounts 🤣):

<br>
<div align="center">

| match | result | winner |
| --- | --- | --- |
| **ISMCTS + network** vs Heuristic | **77**–23 (±4.2% se)  | **ISMCTS** |
| ReBel vs Heuristic | **54**–46 (±4.98% se) | No clear winner |
| Searchless PPO vs Heuristic | 48–**52** (±4.99% se) | No clear winner |
| Jev vs **Heuristic** | 30–**70** (±8.4% se) | **Heuristic** |
| **GPT 4o mini** vs Heuristic | **68**–32 (±9.9% se) | **GPT 4o mini** |
| **ISMCTS + network** vs searchless PPO | **72**–28 (±4.48% se) | **ISMCTS** |
| **ISMCTS + network** vs ReBeL | **63**–37 (±4.82% se) | **ISMCTS** |
| Searchless PPO vs ReBeL | **54**–46 (±4.98% se) | No clear winner |
| Jev vs **ISMCTS + network** | 3–**97** (±3.3% se) | **ISMCTS** |
| GPT 4o mini vs **ISMCTS + network** | 20–**80** (±12.6% se) | **ISMCTS** |

<br>
</div>

Read a **write-up** that includes an overall analysis of this project in my website [https://einecomadreja.xyz/factory/cuarenta-ai](https://einecomadreja.xyz/factory/cuarenta-ai).


Play **against the AI** in [https://cuarenta.einecomadreja.xyz](https://cuarenta.einecomadreja.xyz).
