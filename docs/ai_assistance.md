# How AI was used

I directed this project, and AI coding assistants wrote most of its code. The roles below distinguish project direction, implementation and the work reused from other researchers.

| | |
|---|---|
| **Me (Edward Song)** | Chose the goal, the kind of robot, BinWalker as the starting point and Graph-as-Policy for the decisions. Set the rules for the work, approved the experiments and their budgets, judged the results, and decided what to try next and when to stop. Wrote the original README. Claude drafted technical corrections; Codex later reviewed and edited the README and documentation. |
| **Claude (Anthropic)** | The main developer and research assistant. Wrote most of the code, the tests and the pages in this folder, ran most of the simulations and the training, looked for the causes of failures, and reorganized and checked the code for this repository. |
| **ChatGPT and Codex (OpenAI)** | Helped with strategy, planning, early robot simulation work, reviews of individual steps, and the documentation review and revision. |
| **IBM Bob** | Independent read-only audits of the early forest work. |

## How the work was organized

Every larger step started with a written request: what would be tested, how many simulated runs it needed and what would count as a success. Experiments ran only inside a request I had approved. Each result and each decision went into a log, failures included. That log and the recorded runs are kept outside this repository.

## What it means for you

- **The code was tested, but not all of it was reviewed line by line by a person.** The tests in [`tests/`](../tests/) and the comparison in [Running it](running.md#the-same-mission-again) provide evidence for specific behaviors; they do not validate every claim or establish a general success rate. [Limits](limits.md) lists what they don't cover.
- **Parts by other people are listed separately.** BinWalker and Graph-as-Policy are not AI output from this project. See [`THIRD_PARTY.md`](../THIRD_PARTY.md).
- **No language model runs during a mission.** The robot's decisions come from the fixed rules in [`choose.py`](../deciding/graph/scripts/choose.py), and the same situation always gives the same choice.
- **The two walking networks are not language models.** They are small neural networks trained with reinforcement learning ([Walking](walking.md)).
