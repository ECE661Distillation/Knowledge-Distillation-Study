"""Non-research TPU parity, checkpoint replay and two-epoch CE/KD/DKD timing.

Run only on an explicitly approved single-chip allocation. The teacher is trained
for two pilot batches and must never be shared as a research teacher. This script
does not provision resources or change any formal candidate configuration.
"""
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import torch
import yaml

from scripts.run_cifar100 import run, _synchronize
from src.checkpoint import save_training_state, load_training_state
from src.losses.objective import StudentObjective
from src.models import resnet8x4, resnet32x4
from src.provenance import training_code_digest
from src.train import train_epoch
from src.utils import choose_device, load_config, seed_everything


def parity(device, output):
    """Fixed tolerances selected before hardware measurements; no auto relaxation."""
    generator = torch.Generator().manual_seed(19)
    student = torch.randn(4, 100, generator=generator)
    teacher = torch.randn(4, 100, generator=generator)
    labels = torch.tensor([0, 17, 55, 99])
    methods = {
        "ce": {"name": "ce", "ce_weight": 1.0},
        "kd": load_config("configs/cifar100/kd_table1_candidate.yaml")["loss"],
        "dkd": load_config("configs/cifar100/dkd_reference.yaml")["loss"],
    }
    for name, weights in (("tckd", (1.0, 0.0)), ("nckd", (0.0, 1.0))):
        methods[name] = {"name": name, "ce_weight": 1.0, "tckd_weight": weights[0],
                         "nckd_weight": weights[1], "temperature": 4.0, "warmup_epochs": 20}
    losses = {}
    for name, config in methods.items():
        results = []
        for target_device in (torch.device("cpu"), device):
            s = student.to(target_device).detach().requires_grad_(True)
            t = teacher.to(target_device).detach().requires_grad_(True)
            objective = StudentObjective(config)
            objective.begin_epoch(20)
            loss = (objective.supervised(s, labels.to(target_device)) if name == "ce"
                    else objective.distill(s, t, labels.to(target_device)))
            loss.backward()
            assert t.grad is None
            results.append((loss.detach().cpu(), s.grad.cpu()))
        for cpu, tpu in zip(*results):
            torch.testing.assert_close(tpu, cpu, rtol=2e-4, atol=2e-5)
        losses[name] = {"cpu": results[0][0].item(), "tpu": results[1][0].item(),
                        "gradient_max_abs_error": (results[0][1] - results[1][1]).abs().max().item()}
    images = torch.randn(4, 3, 32, 32, generator=generator)
    models = {}
    for factory in (resnet8x4, resnet32x4):
        cpu = factory().eval()
        tpu = copy.deepcopy(cpu).to(device).eval()
        with torch.no_grad():
            reference, actual = cpu(images), tpu(images.to(device)).cpu()
        torch.testing.assert_close(actual, reference, rtol=1e-3, atol=1e-4)
        models[factory.__name__] = {"forward_max_abs_error": (actual - reference).abs().max().item()}
        if factory is resnet8x4:
            cpu.train()
            tpu.train()
            torch.nn.functional.cross_entropy(cpu(images), labels).backward()
            torch.nn.functional.cross_entropy(tpu(images.to(device)), labels.to(device)).backward()
            maximum = 0.0
            for (_, left), (_, right) in zip(cpu.named_parameters(), tpu.named_parameters()):
                right_gradient = right.grad.cpu()
                torch.testing.assert_close(right_gradient, left.grad, rtol=1e-3, atol=1e-4)
                maximum = max(maximum, (right_gradient - left.grad).abs().max().item())
            models[factory.__name__]["gradient_max_abs_error"] = maximum
            # A TPU kernel can match the training output and gradients while
            # leaving BatchNorm buffers unchanged for evaluation.
            tpu_buffers = dict(tpu.named_buffers())
            for name, reference_buffer in cpu.named_buffers():
                torch.testing.assert_close(
                    tpu_buffers[name].cpu(), reference_buffer, rtol=1e-4, atol=1e-5, msg=name
                )
            cpu.eval()
            tpu.eval()
            with torch.no_grad():
                torch.testing.assert_close(
                    tpu(images.to(device)).cpu(), cpu(images), rtol=1e-3, atol=1e-4
                )
            models[factory.__name__]["post_training_batchnorm_buffers"] = len(tpu_buffers)
        del cpu, tpu

    model = torch.nn.Linear(4, 100).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loader_generator = torch.Generator().manual_seed(42)
    inputs = torch.randn(4, 4, generator=generator)
    batch = [(inputs, labels)]
    train_epoch(model, batch, optimizer, torch.nn.CrossEntropyLoss(), device)
    checkpoint = output / "replay.pt"
    identity = {"role": "student", "config": {"purpose": "development", "device": "tpu"}}
    save_training_state(checkpoint, model, optimizer, None, loader_generator, **identity, epoch=1)
    random_reference = torch.rand(8, device=device).cpu()
    train_epoch(model, batch, optimizer, torch.nn.CrossEntropyLoss(), device)
    expected = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    restored = torch.nn.Linear(4, 100).to(device)
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.05, momentum=0.9)
    load_training_state(checkpoint, restored, restored_optimizer, None, loader_generator, expected=identity)
    assert torch.equal(random_reference, torch.rand(8, device=device).cpu())
    train_epoch(restored, batch, restored_optimizer, torch.nn.CrossEntropyLoss(), device)
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value.cpu(), expected[key], rtol=1e-6, atol=1e-7)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert all(value.device.type == "cpu" for value in payload["model"].values())
    return {"losses": losses, "models": models, "tpu_rng_replay": True,
            "checkpoint_replay": True, "checkpoint_model_on_cpu": True,
            "loss_rtol": 2e-4, "loss_atol": 2e-5, "model_rtol": 1e-3, "model_atol": 1e-4}


def check(output, data_root, download=False, *, benchmark=True):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    device = choose_device("tpu")
    seed_everything(42)
    torch.set_num_threads(2)
    report = {"purpose": "course_tpu_development_trial", "is_research_result": False,
              "test_set_used": False, "torch": str(torch.__version__),
              "torch_tpu": importlib.metadata.version("torch_tpu"),
              "python": platform.python_version(), "platform": platform.platform(),
              "training_code_sha256": training_code_digest(),
              "float32_matmul_precision": torch.get_float32_matmul_precision(),
              "automatic_mixed_precision": False, "device": str(device), "benchmarks": {}}

    def save():
        path = output / "report.tmp"
        path.write_text(json.dumps(report, indent=2))
        os.replace(path, output / "report.json")

    def config_file(name, config):
        path = output / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return path

    try:
        report["parity"] = parity(device, output)
        save()
        print("TPU parity, student gradients and checkpoint/RNG replay passed.", flush=True)
        teacher_config = load_config("configs/cifar100/tpu_smoke.yaml")
        teacher_config["dataset"]["root"] = str(Path(data_root).resolve())
        teacher_config["output_directory"] = str(output / "runs")
        teacher_output = run(config_file("teacher-pilot", teacher_config), "teacher", download=download)
        manifest_path = teacher_output / "teacher_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        report["teacher_source"] = "two_batch_pilot_only_not_validated_for_research"
        report["split_sha256"] = manifest["split_sha256"]
        assert manifest["split_sha256"] == "f0008f524affef214421f01b87c5fe122e39ddda464dd5ef12977f22b7177e78"
        for method, source in (("ce", "baseline_agreed_s42"), ("kd", "kd_table1_candidate"),
                               ("dkd", "dkd_reference")):
            config = load_config(f"configs/cifar100/{source}.yaml")
            config.update(status="provisional", purpose="development" if benchmark else "pilot",
                          device="tpu", output_directory=str(output / "runs"))
            config["dataset"]["root"] = teacher_config["dataset"]["root"]
            config["training"]["epochs"] = 2 if benchmark else 1
            if not benchmark:
                config["pilot"] = {"train_batches": 2, "validation_batches": 2}
            if method != "ce":
                config.update(teacher_checkpoint=manifest["checkpoint_path"],
                              teacher_manifest=str(manifest_path), allow_unvalidated_teacher=True)
            _synchronize(device)
            started = time.perf_counter()
            run_output = run(config_file(f"student-{method}", config), "student")
            _synchronize(device)
            elapsed = time.perf_counter() - started
            rows = [json.loads(line) for line in (run_output / "metrics.jsonl").read_text().splitlines()]
            record = {"output": str(run_output), "wall_seconds": elapsed, "epochs": rows}
            if benchmark:
                assert all(row["training_examples"] == 45000 and row["validation_examples"] == 5000 for row in rows)
                startup = max(0, elapsed - sum(row["epoch_seconds"] for row in rows))
                projection = startup + rows[0]["epoch_seconds"] + 239 * rows[1]["epoch_seconds"]
                record.update(projected_240_epoch_hours=projection / 3600,
                              projected_flex_start_usd=projection / 3600 * 1.35)
            report["benchmarks"][method] = record
            save()
        report["status"] = "passed"
        report["limitations"] = ("Two development epochs per student method; first-use compilation and second-epoch "
                                  "timing do not guarantee sustained runtime. KD/DKD teacher is an unvalidated "
                                  "two-batch pilot, suitable for timing only. No formal accuracy conclusions.")
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save()
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New directory in persistent group storage")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--smoke-only", action="store_true", help="Only two batches per method; no runtime projection")
    args = parser.parse_args()
    check(args.output, args.data_root, args.download, benchmark=not args.smoke_only)
