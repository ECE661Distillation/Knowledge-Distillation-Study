# Contributing

Use one persistent development branch per member: `ke-dev`, `zhonghan-dev`, `yanpei-dev`; `main` remains the stable shared version. Reuse your branch across tasks. Commit/push regularly, and open one PR for a completed stage rather than every small edit. While a PR is open, pushes update it: finish that stage before starting unrelated work. Require one teammate review and relevant passing tests. Merge with **Create a merge commit**, retain the development branch, then fetch/merge origin/main into it and continue. Do not squash/rebase these persistent branches or delete them after merging. No direct experimental pushes to main. Extra task branches are optional only when independent work needs isolation. See docs/git_workflow.md for commands.

## Ownership

Current setup implementation assignments and single-editor file boundaries are specified in [team execution plan](docs/team_execution_plan.md). For this phase zhonghan owns shared training/loss/teacher/split implementation, ke reviews/integrates and owns reverse KD, and yanpei owns MNIST. This supplements the research responsibilities below.
YYP leads experiments/mnist. Ke leads experiments/reverse_kd and CIFAR-100 component ablations. DZH leads CIFAR-100 baselines, classical KD and full DKD. Ke + DZH coordinate experiments/dkd; reduced_data is shared. Shared src and configs changes need affected owners' review; ownership is a coordination convention, not an access restriction.

## Humans and AI
Read existing code before editing; keep scope small and explain necessary refactors. Coordinate shared signature changes. Avoid editing teammates' experimental scripts without an explicit reason. Never delete results/checkpoints or commit secrets, datasets or large artifacts. Disclose all changes to splits, seeds, metrics, configs and teacher/student data access. Check objective definitions before editing KD/DKD. Agents should name intended files for broad edits. Review AI-generated diffs yourself, run relevant tests and summarize all modified files. Never force-push, reset shared branches or bypass protection without explicit authorization.

First-day exercise: each teammate uses their own persistent development branch, adds their implementation plan in their experiment README, runs tests, opens a PR, and reviews another teammate's PR. Merge one at a time and synchronize main afterward.
