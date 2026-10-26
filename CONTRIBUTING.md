# Contributing

Start short-lived branches from current main using `Name-content` (hyphens), with team prefixes ke, zhonghan or yanpei; examples: `yanpei-mnist-baseline`, `ke-reverse-kd`, `ke-tckd-loss`, `zhonghan-dkd-loss`, `ke-training-loop-fix`, `zhonghan-experiment-protocol`. Commit regularly and push your branch. Accumulate related small edits on the same branch; open one PR when a coherent task is ready, rather than a PR for every commit, and request at least one teammate review. Tests must pass before merging. No direct experimental pushes to main. See docs/git_workflow.md for commands.

## Ownership
YYP leads experiments/mnist. Ke leads experiments/reverse_kd and CIFAR-100 component ablations. DZH leads CIFAR-100 baselines, classical KD and full DKD. Ke + DZH coordinate experiments/dkd; reduced_data is shared. Shared src and configs changes need affected owners' review; ownership is a coordination convention, not an access restriction.

## Humans and AI
Read existing code before editing; keep scope small and explain necessary refactors. Coordinate shared signature changes. Avoid editing teammates' experimental scripts without an explicit reason. Never delete results/checkpoints or commit secrets, datasets or large artifacts. Disclose all changes to splits, seeds, metrics, configs and teacher/student data access. Check objective definitions before editing KD/DKD. Agents should name intended files for broad edits. Review AI-generated diffs yourself, run relevant tests and summarize all modified files. Never force-push, reset shared branches or bypass protection without explicit authorization.

First-day exercise: each teammate creates a separate docs branch, adds their implementation plan in their experiment README, runs tests, opens a PR, and reviews another teammate's PR. Merge one at a time and synchronize main afterward.
