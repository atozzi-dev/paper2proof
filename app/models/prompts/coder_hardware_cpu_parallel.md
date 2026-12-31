---
role: coder
version: "1"
output_schema: null
---
without it, the full run executes on CPU, where the seeds run at the same time, each on its own machine with nearly the whole budget, and must stop training by `$P2P_SEED_DEADLINE`
