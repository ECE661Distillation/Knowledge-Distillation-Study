# Coding agent instructions

Inspect repository structure, relevant code and git status before editing. Identify intended files before broad changes. Preserve existing work and make the smallest useful changes; justify any unrelated refactoring.

Do not silently change shared signatures. Avoid other members' experiment files unless necessary and explicitly justified. Follow ownership in CONTRIBUTING.md. Never delete results or checkpoints.

Explicitly disclose changes to splits, seeds, metrics, configs and teacher/student data access. Check intended KD/DKD mathematical definitions before changing objectives; do not infer coefficient conventions. Do not present placeholders as implemented features.

Run relevant tests, inspect the diff and summarize every modified file. Never force-push, reset shared branches, bypass protections or merge main without explicit authorization. Never commit secrets, credentials, datasets, generated logs or large checkpoints. Default to the member’s existing persistent development branch (ke-dev, zhonghan-dev or yanpei-dev). Do not create a branch or PR for each small edit; accumulate related edits and use reviewed PRs for completed stages. Retain development branches and merge PRs with merge commits.

Keep interim plans, debug logs and generated validation reports under ignored outputs/ by default. Consolidate essential usage, architecture choices and compatibility notes into the existing experiment README; do not create a document or result snapshot for each work session. Summarize validation in PR descriptions rather than committing every report.
