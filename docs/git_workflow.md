# Git workflow for the team

Clone creates your local copy; a branch isolates a change; a commit saves a local snapshot; push uploads it; pull fetches and integrates remote updates. A PR proposes a branch for review; merge integrates an approved PR. Keep main stable and use persistent ke-dev, zhonghan-dev and yanpei-dev branches. Create yours once, then reuse it across tasks.

```sh
git clone https://github.com/ECE661Distillation/Knowledge-Distillation-Study.git
cd Knowledge-Distillation-Study
git switch main
git pull --ff-only origin main
# First time only; later use git switch yanpei-dev
git switch -c yanpei-dev
# edit files, then inspect
git status
git diff
git add path/to/intended-file
git commit -m "Add MNIST experiment plan"
git push -u origin yanpei-dev
```
Open GitHub → Compare & pull request, describe changes/tests, request a teammate review. Reviewer reads diff, checks scientific protocol and tests, then approves or requests changes. Accumulate related commits; open a PR when a stage is ready. Further pushes update an open PR. After one approval and passing tests, select Create a merge commit on GitHub. Do not squash/rebase or delete the persistent branch; synchronize it with main after each merge and continue there.

After a merge:
```sh
git switch main
git pull --ff-only origin main
```
Update an active branch (commit your own work first):
```sh
git fetch origin
git switch yanpei-dev
git merge origin/main
```
For conflicts, `git status` lists files. Open each, discuss intended behavior with the owner, replace conflict markers with correct combined content, then `git add <file>` and `git commit`. Run tests and push. Use `git merge --abort` to abandon an in-progress merge if uncertain. Never resolve a conflict by blindly accepting one side.

Recover mistakes: `git restore --staged <file>` unstages while keeping edits. Before discarding edits, copy them somewhere safe; `git restore <file>` permanently discards uncommitted edits in that file. Undo a shared commit with `git revert <commit>` on your development branch and submit it for review. If work was made on main but is uncommitted, switch to your own development branch if Git permits it; if blocked, ask for help preserving the changes. For committed mistakes on main, ask a teammate to help preserve them on a feature branch; do not reset or force-push shared branches. Never commit credentials; if exposed, revoke them immediately.

GitHub Desktop alternatives: Clone repository → Current Branch/New Branch → select intended changed files → Commit → Publish branch → Create Pull Request. Fetch origin/Pull updates synchronizes main. Branch → Merge into current branch updates your development branch. Conflicts still require inspecting the intended content.

Optional editor aid: [Git Graph by mhutchie](https://marketplace.visualstudio.com/items?itemName=mhutchie.git-graph), extension ID mhutchie.git-graph. Open Git Graph: View Git Graph to inspect branches/diffs; fetch first. Select the ece661-kd Python interpreter for running code.

## Main protection (verify in GitHub)
Target: Settings → Rules → Rulesets → New branch ruleset → name main-review → Enforcement Active → target default branch or main → require pull request, 1 approval, block force pushes/deletions, and require status check `tests` after its first successful workflow run. Allow required merge methods; avoid admin bypass when feasible. Save and verify the rule is Active. Private repository plan limits may prevent enforcement; then retain the same workflow by team agreement. The recorded setup result follows; verify current settings in GitHub.

Setup attempt: GitHub rejected enabling main protection with HTTP 403: this private repository requires a plan upgrade or public visibility. No protection is active from this setup; keep the repository private and use teammate review by agreement. The owner can upgrade and follow the steps above later.

CI setup record (2026-10-26): workflow activation was blocked by the OAuth workflow scope. The template is [github-actions-tests.yml.example](github-actions-tests.yml.example). An authorized member can copy it to .github/workflows/tests.yml and submit a PR; until activated and passing, use local checks. No repository visibility or subscription was changed.
