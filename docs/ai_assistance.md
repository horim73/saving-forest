# How AI was used

AI assistants contributed substantially to writing code and running experiments, and also helped edit the documentation. I stayed involved from the original idea onward. I explored approaches, made technical decisions, evaluated results and identified problems to investigate next.

No language model runs during a mission. The robot follows [fixed decision rules](../deciding/graph/scripts/choose.py) and uses the two walking networks described in [Walking](walking.md). Work from BinWalker, Graph-as-Policy and other projects is credited in [`THIRD_PARTY.md`](../THIRD_PARTY.md).

Not all of the code was reviewed line by line by a person. The [tests](../tests/) and [recorded mission comparison](running.md#the-same-mission-again) show what has been checked. [Limits](limits.md) explains what those checks leave open.
