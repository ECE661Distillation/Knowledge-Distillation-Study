# Setup validation

Created shared supervised smoke implementation, provisional YAML research templates, ownership and AI rules, workflow tutorial, experiment protocol, ignored artifact directories, PR template and CI.

Local verification: Python 3.11.15, torch 2.14.1, torchvision 0.29.1; 3 pytest tests passed. Synthetic smoke ran forward/backward, evaluation and exact checkpoint parameter round trip on CPU. MPS reported available; no MPS research training was tested. Ignore checks passed for datasets, checkpoints, outputs and virtual environment. No real datasets downloaded and no research model trained.

GitHub main protection attempt returned 403 because the private repository plan does not support it. No visibility or subscription changes made. Main contains only an empty initial commit; setup is delivered separately for review.

Each teammate: clone after setup PR is merged, follow README environment setup and run smoke/tests. First-day exercise is in CONTRIBUTING.md. Next agree splits and objective definitions, implement loss unit tests and CIFAR model factories, then datasets and teacher-aware shared training. Original proposal and instructor PDFs were not available.

CI activation pending: the current GitHub OAuth credential lacks workflow scope. The workflow is preserved at docs/github-actions-tests.yml.example. With an authorized credential, copy it to .github/workflows/tests.yml and commit it in a PR; until then tests must be run locally.
