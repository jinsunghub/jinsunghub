"""Read-only backup validation and complete-state continuation helpers."""
import hashlib
import json
from pathlib import Path
import random
import shutil


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_backup(recovery_root):
    root = Path(recovery_root).resolve()
    manifest = read(root / "transfer-manifest.json")
    require(manifest.get("state") == "transfer_verified", "Invalid transfer manifest")
    require(manifest.get("latest_update") == 5500, "Expected last update 5500")
    require(manifest.get("best_update") == 2200, "Expected preserved best update 2200")
    required = {f"paused_backup/{kind}/{name}" for kind in ("last_checkpoint", "best_checkpoint")
                for name in ("checkpoint.json", "model.safetensors", "training_state.pt",
                             "rl_agent_config.json", "encoder/config.json",
                             "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")}
    required.update("paused_backup/" + name for name in
                    ("best-model.json", "backup-receipt.json", "updates.jsonl", "validation-metrics.jsonl"))
    found = set()
    seen = set()
    for item in manifest["files"]:
        name = item["file"].replace("\\", "/")
        require(name not in seen, "Duplicate transfer path: " + name)
        seen.add(name)
        if not name.startswith("paused_backup/"):
            continue
        path = (root / name).resolve()
        require(path.is_relative_to(root / "paused_backup"), "Unsafe backup path")
        require(path.is_file(), "Missing backup file: " + name)
        require(path.stat().st_size == item["bytes"], "Wrong size: " + name)
        print("VERIFY_BACKUP", name, flush=True)
        require(digest(path) == item["sha256"], "Wrong hash: " + name)
        found.add(name)
    require(required.issubset(found), "Transfer lacks required backup assets")
    backup = root / "paused_backup"
    last = read(backup / "last_checkpoint/checkpoint.json")
    best = read(backup / "best_checkpoint/checkpoint.json")
    require(last["update"] == 5500 and best["update"] == 2200, "Wrong checkpoint updates")
    require(last["sha256"] == digest(backup / "last_checkpoint/model.safetensors"), "Last weight mismatch")
    require(best["sha256"] == digest(backup / "best_checkpoint/model.safetensors"), "Best weight mismatch")
    require(read(backup / "best-model.json")["sha256"] == best["sha256"], "Best metadata mismatch")
    return last, best


def validate_state(state, protocol, audit, last):
    required = {"update", "next_global_record", "seed", "world_size", "global_batch",
                "optimizer", "scheduler", "python_rng", "torch_cpu_rng", "torch_cuda_rng",
                "option_rng", "training", "data_sha256", "metrics"}
    require(required.issubset(state), "Incomplete training state")
    require(state["update"] == last["update"] == 5500, "Wrong state update")
    require(state["next_global_record"] == 5500 * 96, "Wrong next record offset")
    require(state["world_size"] == 1 and state["global_batch"] == 96, "Batch/world size changed")
    require(state["seed"] == protocol["seed"], "Seed changed")
    require(state["training"] == protocol["training"], "Training configuration changed")
    require(state["data_sha256"] == audit["train_sha256"], "Training data changed")
    require(protocol["total_updates"] == protocol["schedule_total_updates"] == 16667, "Schedule changed")
    schedule = state["scheduler"]
    require(schedule["T_max"] == 16667 and schedule["last_epoch"] == 5500, "Wrong saved scheduler position")
    require(schedule["eta_min"] == protocol["training"]["min_lr"], "Minimum learning rate changed")
    groups = state["optimizer"]["param_groups"]
    require(len(groups) == 2 and len(schedule["_last_lr"]) == 2, "Wrong optimizer groups")
    require(all(abs(g["lr"] - lr) < 1e-15 for g, lr in zip(groups, schedule["_last_lr"])),
            "Optimizer and scheduler rates disagree")
    require(state["metrics"] == last["metrics"], "State/checkpoint metrics disagree")
    return state["update"]


def restore_states(torch, optimizer, scheduler, option_rng, state):
    # Construct scheduler first, then load scheduler and optimizer state.
    scheduler.load_state_dict(state["scheduler"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_cpu_rng"])
    torch.cuda.set_rng_state(state["torch_cuda_rng"], device=0)
    option_rng.setstate(state["option_rng"])
    require(all(abs(g["lr"] - lr) < 1e-15 for g, lr in
                zip(optimizer.param_groups, state["scheduler"]["_last_lr"])), "Learning rates not restored")


def carry_history(backup, run, update):
    """Carry only committed history; do not duplicate update 0 or future records."""
    before = None
    for name in ("updates.jsonl", "validation-metrics.jsonl"):
        previous = -1
        with (Path(backup) / name).open(encoding="utf-8-sig") as source, \
                (Path(run) / name).open("x", encoding="utf-8") as target:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                number = row["update"]
                require(isinstance(number, int) and number > previous, "Non-increasing history: " + name)
                previous = number
                if number <= update:
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if name == "validation-metrics.jsonl" and number == 0:
                        before = row
    require(before is not None, "Missing original validation baseline")
    return before


def preserve_best(backup, run, best):
    from_path = Path(backup) / "best_checkpoint"
    to_path = Path(run) / "best_checkpoint"
    shutil.copytree(from_path, to_path)
    require(digest(to_path / "model.safetensors") == best["sha256"], "Copied best model hash mismatch")
    record = dict(best, path=str(to_path))
    (to_path / "checkpoint.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
