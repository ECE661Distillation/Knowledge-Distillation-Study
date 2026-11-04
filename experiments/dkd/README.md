# CIFAR-100 / DKD

DZH owns CE teacher/student baselines, KD and full DKD; Ke owns component ablations. Both reuse shared src/configs.

Start with the [final plan](../../docs/final_plan.md) for DZH-01/02/03/04 and NK-03/04, deadlines, dependencies and acceptance criteria. Then read the [CIFAR-100 guide](../../docs/cifar100.md) for configuration, objectives, commands and teacher handoff.

The pipeline already implements CE/KD/full DKD and component objectives. Next deliver a validated full-run teacher, paired CE/KD/DKD across three agreed student seeds, and TCKD-only/NCKD-only using the same teacher, split and full-DKD recipe. Component ablations first use one matching seed, then add repeats if capacity permits. DZH supplies the teacher/core runs and final-evaluation interface; Ke supplies the component runs. Each supplies final metrics, provenance, figures and presentation content to YYP.

At the audited baseline, formal configs remain provisional and no formal CIFAR-100 result summary is committed. Training waits for joint protocol confirmation; this plan does not change configuration status. Final test evaluation is a pending implementation task, not an option of the existing training CLI.
