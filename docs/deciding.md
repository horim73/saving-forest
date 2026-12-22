# Deciding

![The decision graph and its rules](images/decisions.png)

After finishing a task, the robot has to choose what to do next. The answer comes from a small graph that runs on [Graph-as-Policy](https://github.com/graph-robots/graph-as-policy) (GaP).

GaP is the framework. It defines what a graph looks like, checks it and runs it. The graph, the rules and the tools below were written for this project. GaP can also let a language model write a graph and improve it in simulation. That part is not used here.

- [`deciding/graph/workflow.json`](../deciding/graph/workflow.json) is the graph: which step follows which outcome.
- [`deciding/graph/scripts/choose.py`](../deciding/graph/scripts/choose.py) contains about eighty lines of fixed decision rules. It uses neither learning nor a language model during the mission.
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
2. Collect the nearest can on gentle ground (up to 1.85°). A can that blocks the way to another one counts as a little closer.
3. Collect the nearest can on steeper ground (up to 4°).
4. Visit the nearest place that would show new ground.
5. Try a can on very steep ground, only with an empty bin.
6. Nothing left: go home, unload, finish.

Only options that fit the remaining time are considered. Within each slope band, confirmed cans are preferred over cans that need another look. With cans on board, routes longer than about 30 m wait for the next trip (route lengths are rounded to 0.1 m before the comparison); this also applies to exploration viewpoints.

These are rules of thumb. They pick one next step at a time and never plan all the trips together. Finding the shortest set of trips with limited carrying capacity leads to the capacitated vehicle routing problem. The code here uses the rules above rather than solving that problem.

If the robot goes home with work still on its list, the rule that sends it home is `bin_full`, `too_far_with_a_load`, `too_steep_with_a_load` or `not_enough_time`. `nothing_left_to_do` means that no can was left on the list and no remaining viewpoint would show enough new ground (at least 1 m²) to be worth a visit.

## Who is in charge

The graph chooses tasks; the walking, grasping and unloading tools control the movements and check their safety. Each tool returns an outcome that determines the next step in the graph. After a safety stop, the tools refuse further work, so the graph cannot continue.

## Why a graph

`decisions.jsonl` records the sequence of tool calls the graph made, with their arguments and outcomes. The call before each choice returns what the graph saw: the cans on board, whether the bin was full, whether the robot was at the cabin and the time left. Read these records alongside the rules above to follow what the robot did. The graph’s own trace keeps the name of the rule behind each choice: in the run’s `graph/node_data/decide_sg.choose/iters/` folder, each `output.json` has it under `why`, for example `bin_full` when the robot went home with four cans. If the robot heads home with three cans, you can check which rule sent it home instead of guessing from the route it took.

## Learning the decisions

Development records describe reinforcement learning (PPO) experiments for choosing tasks. These used fast models that tracked time, distance and risk without simulating physics.

In the reported test closest to the robot’s behavior, with one can per trip, the learned policy did not beat a planner that looked ahead using the same model. In those tests, learning helped only when the walking-time model was wrong, but correcting that model helped more. The mission uses fixed rules. The learned policies and evaluation records are not included, so those comparisons cannot be reproduced from this repository.
