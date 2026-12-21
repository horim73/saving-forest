# Deciding

![The decision graph and its rules](images/decisions.png)

After every finished piece of work the robot asks one question: what next? The answer comes from a small graph that runs on [Graph-as-Policy](https://github.com/graph-robots/graph-as-policy) (GaP).

GaP is the framework. It defines what a graph looks like, checks it and runs it. The graph, the rules and the tools below were written for this project. GaP can also let a language model write a graph and improve it in simulation. That part is not used here.

- [`deciding/graph/workflow.json`](../deciding/graph/workflow.json) is the graph: which step follows which outcome.
- [`deciding/graph/scripts/choose.py`](../deciding/graph/scripts/choose.py) is the decision, about eighty lines of Python with fixed rules. No learning, no language model.
- [`deciding/tools.py`](../deciding/tools.py) has the seven tools the graph may call.
- [`deciding/mission.py`](../deciding/mission.py) carries them out.

| Tool | What it does |
|---|---|
| `forest.options` | lists everything that could be done next, with distance, slope and time |
| `forest.goto_scan` | walks to one place and looks around |
| `forest.approach_can` | walks up to one can |
| `forest.grasp_store` | picks it up and puts it in the bin |
| `forest.return_home` | walks to the station |
| `forest.unload` | empties the bin |
| `forest.finish` | ends the mission |

## The rules, in order

1. The bin is full: go home.
2. The nearest can on gentle ground (up to 1.85°). A can that blocks the way to another one counts as a little closer.
3. The nearest can on steeper ground (up to 4°).
4. The nearest place that would show new ground.
5. A can on very steep ground, only with an empty bin.
6. Nothing left: go home, unload, finish.

Only options that fit the remaining time are considered. Within each slope band, confirmed cans are preferred over cans that need another look. With cans on board, routes longer than 30 m wait for the next trip; this also applies to exploration viewpoints.

These are rules of thumb. They pick one next step at a time and never plan all the trips together. Collecting everything on the shortest way with a bin of limited size is a hard problem of its own (the capacitated vehicle routing problem), and this code does not solve it.

If the robot goes home although something is still on its list, the log says why: `bin_full`, `too_far_with_a_load`, `too_steep_with_a_load` or `not_enough_time`. `nothing_left_to_do` means that the list was empty.

## Who is in charge

The graph picks the task. It never moves a joint. Each tool runs a complete, guarded piece of work and answers with one word. After a safety stop every tool refuses to do more, so the graph cannot continue.

## Why a graph

Every decision is written down with the rule that made it. When the robot goes home with three cans, `decisions.jsonl` says why. That makes it possible to inspect a decision without inferring the rule from the robot’s movements.

## Learning the decisions

Development records describe reinforcement learning (PPO) experiments for this step, in fast models without physics that only counted time, distance and risk. In the test closest to the real robot, one can per trip, the learned policy was not better than a planner that looks ahead with the same model. Learning helped only when the model of the walking times was wrong, and correcting the model helped more. So the mission uses fixed rules. The learned policies and evaluation records are not part of this repository, so those comparisons cannot be reproduced here.
