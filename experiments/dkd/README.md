# CIFAR-100 / DKD

DZH owns CE teacher/student baselines, KD and full DKD; Ke owns component ablations. Both reuse shared src/configs.

Start with the [CIFAR-100 guide](../../docs/cifar100.md) for config status, loss definitions, entry points, teacher handoff and evidence. Formal training remains stopped pending joint protocol approval; bounded development checks are separate.

DZH's [week-two handoff](../../docs/cifar100.md#第二周dzh-与-nk-的对接) aligns
CE, NK's Table 1 KD control and Full DKD, and provides a recipient-side teacher
verification command. Formal configuration agreement, complete teacher/baseline
training and actual teacher sharing remain pending; development timing runs are
not formal results. NK's component candidates remain in PR #9 until reviewed.
