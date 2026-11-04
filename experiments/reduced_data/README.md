# Reduced student data — optional final-stage extension

No research pipeline is implemented. The current CIFAR baseline validator rejects student_fraction or teacher_fraction other than 1.0; changing YAML alone cannot run this experiment.

**YYP-05 / P2** in the [final plan](../../docs/final_plan.md) is coordinated by YYP, with DZH/NK reviewing CIFAR interfaces and teacher access. Decide by 11/10 whether core results and remaining capacity permit it; otherwise mark DEFERRED and describe it as future work.

If activated, implement orchestration using shared src: separate validation first, select a reproducible 50% subset only from the training portion, keep that exact subset across CE/KD/DKD, and retain the teacher's 100% training-portion access. Record both access manifests/hashes, seeds, optimization-step differences and final evaluation provenance. Do not introduce validation/test access or bypass the baseline guard without a reviewed implementation. See [experiment protocol](../../docs/experiment_protocol.md) and [ownership](../../CONTRIBUTING.md).
