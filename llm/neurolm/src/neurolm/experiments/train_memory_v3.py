"""State-carrying memory curriculum with frozen cortex and language anchoring."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from ..checkpoint import load_model
from ..stateful import forward_chunk
from .memory_v3_data import make_cases, training_batch
from .memory_v3_eval import evaluate_memory, language_ppl, reply_ppl


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--model-state", type=Path, help="State-only best_model.pt; evaluation only")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    parser.add_argument("--stage-steps", type=int, default=240)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--eval-count", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--memory-fraction", type=float, default=0.40)
    parser.add_argument("--replay-weight", type=float, default=0.5)
    parser.add_argument("--distill-weight", type=float, default=0.25)
    parser.add_argument("--language-tolerance", type=float, default=0.10)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-split", choices=("dev", "test"), default="dev")
    parser.add_argument("--value-partition", choices=("range", "checksum"), default="range")
    parser.add_argument("--shuffle-facts", action="store_true")
    parser.add_argument("--near-fraction", type=float, default=0)
    parser.add_argument("--length-replay", type=float, default=0)
    parser.add_argument("--memory-tolerance", type=float, default=0.25)
    args = parser.parse_args()
    integers = [args.steps, args.batch_size, args.chunk_size, args.stage_steps,
                args.eval_every, args.save_every, args.eval_count, *args.lengths]
    if min(integers) < 1 or args.batch_size % 2 or args.eval_count % 6:
        parser.error("Positive arguments, even batch size and eval-count divisible by six are required")
    if not 0 < args.memory_fraction < 1 or args.lr <= 0:
        parser.error("Invalid memory fraction or learning rate")
    if min(args.replay_weight, args.distill_weight, args.language_tolerance, args.memory_tolerance) < 0:
        parser.error("Loss weights and tolerance must be nonnegative")
    if not 0 <= args.near_fraction <= 1 or not 0 <= args.length_replay <= 1:
        parser.error("Curriculum fractions must be between zero and one")
    if args.model_state and (not args.eval_only or args.resume):
        parser.error("--model-state requires --eval-only and cannot be combined with --resume")
    if args.eval_split == "test" and not args.eval_only:
        parser.error("Final test values cannot be used for training-time selection")
    return args


def load_data(directory: Path) -> dict:
    tokens = np.load(directory / "tokens_200m_16k.npy", mmap_mode="r")
    split = int(len(tokens) * 0.98)
    pairs = torch.load(directory / "qq_hq_substance_align_samples.pt", map_location="cpu", weights_only=True)
    return {"train": tokens[:split], "val": tokens[split:],
            "reply_train": pairs["train"], "reply_val": pairs["val"]}


def freeze_cortex(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        trainable = name.startswith("hippocampus.")
        parameter.requires_grad_(trainable)
        if trainable:
            parameter.data = parameter.data.float()
        else:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def make_optimizer(model, lr: float):
    groups = []
    for decay in (True, False):
        parameters = [p for p in model.parameters() if p.requires_grad and (p.ndim >= 2) == decay]
        groups.append({"params": parameters, "weight_decay": 0.01 if decay else 0.0})
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=True)


def memory_loss(model, ids, weights, chunk_size: int) -> torch.Tensor:
    state, losses = None, []
    denominator = weights.sum().clamp_min(1)
    first_answer = int(torch.nonzero(weights, as_tuple=False)[:, 1].min())
    for begin in range(0, ids.shape[1] - 1, chunk_size):
        end = min(begin + chunk_size, ids.shape[1] - 1)
        hidden, state = forward_chunk(model, ids[:, begin:end], state, checkpoint_layers=True)
        if end > first_answer:
            valid = weights[:, begin:end] > 0
            logits = F.linear(hidden[valid], model.neocortex.in_embed.weight).float()
            labels = ids[:, begin + 1:end + 1][valid]
            if labels.numel():
                losses.append(F.cross_entropy(logits, labels, reduction="sum"))
    if not losses:
        raise ValueError("Memory batch contains no answer tokens")
    return sum(losses) / denominator


def replay_batch(data: dict, rng: np.random.Generator, batch_size: int, step: int, device: str):
    if step % 2:
        from .finetune_qq_80k_alignment import collate_reply_batch
        choices = rng.integers(0, len(data["reply_train"]), size=batch_size)
        return collate_reply_batch([data["reply_train"][int(i)] for i in choices], device)
    starts = rng.integers(0, len(data["train"]) - 258, size=batch_size)
    values = np.stack([data["train"][s:s + 257] for s in starts]).astype(np.int64)
    ids = torch.tensor(values, device=device)
    return ids, ids[:, 1:]


def replay_loss(model, teacher, ids, labels, distill_weight: float):
    hidden, _ = forward_chunk(model, ids[:, :-1], checkpoint_layers=True)
    valid = labels != -100
    logits = F.linear(hidden[valid], model.neocortex.in_embed.weight).float()
    with torch.no_grad():
        target, _ = forward_chunk(teacher, ids[:, :-1])
        target_logits = F.linear(target[valid], teacher.neocortex.in_embed.weight).float()
        distribution = target_logits.softmax(-1)
    ce = F.cross_entropy(logits, labels[valid])
    kl = F.kl_div(logits.log_softmax(-1), distribution, reduction="batchmean")
    return ce + distill_weight * kl, float(ce.detach()), float(kl.detach())


def validate(model, tok, data: dict, args, lengths=(256, 1024)) -> dict:
    result = {"pt512_ppl": language_ppl(model, data["val"]),
              "hq_reply_ppl": reply_ppl(model, data["reply_val"]),
              "memory": evaluate_memory(model, tok, data["val"], lengths=lengths,
                                        count=args.eval_count, chunk_size=args.chunk_size,
                                        split=args.eval_split, value_partition=args.value_partition,
                                        shuffle_facts=args.shuffle_facts)}
    result["mean_answer_nll"] = float(np.mean([v["intact"]["answer_nll"] for v in result["memory"].values()]))
    result["protocol"] = {"pt_length": 512, "pt_batches": 4, "pt_batch_size": 4,
                          "hq_reply_samples": min(128, len(data["reply_val"])),
                          "memory_split": args.eval_split, "memory_cases_per_length": args.eval_count,
                          "value_partition": args.value_partition, "shuffle_facts": args.shuffle_facts}
    return result


def save_checkpoint(model, optimizer, rng, step: int, metrics: dict, args) -> None:
    payload = {"step": step, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "optimizer": optimizer.state_dict(), "numpy_rng": rng.bit_generator.state,
               "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
               "metrics": metrics, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    destination = args.run_dir / "latest.pt"
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def restore(model, optimizer, rng, path: Path, value_partition: str, shuffle_facts: bool) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    previous = payload["args"].get("value_partition", "range")
    if previous != value_partition:
        raise ValueError("Cannot change the held-out value partition when resuming a run")
    if payload["args"].get("shuffle_facts", False) != shuffle_facts:
        raise ValueError("Cannot change the evaluation fact-order protocol when resuming a run")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    rng.bit_generator.state = payload["numpy_rng"]
    torch.set_rng_state(payload["torch_rng"])
    torch.cuda.set_rng_state(payload["cuda_rng"])
    return int(payload["step"])


def evaluate_and_log(model, tok, data, args, baseline: dict, step: int, train_metrics: dict) -> dict:
    started = time.perf_counter()
    metrics = validate(model, tok, data, args)
    frontier = args.lengths[min((step - 1) // args.stage_steps, len(args.lengths) - 1)]
    if frontier > 1024:
        metrics["frontier_memory"] = evaluate_memory(
            model, tok, data["val"], lengths=(frontier,), count=args.eval_count,
            chunk_size=args.chunk_size, value_partition=args.value_partition, shuffle_facts=args.shuffle_facts)
    gate = all(metrics[key] <= baseline[key] * (1 + args.language_tolerance)
               for key in ("pt512_ppl", "hq_reply_ppl"))
    metrics.update({"step": step, "language_gate_passed": gate, "train": train_metrics,
                    "evaluation_seconds": time.perf_counter() - started})
    with (args.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
    atomic_json(args.run_dir / "status.json", metrics)
    print("EVAL " + json.dumps(metrics, ensure_ascii=False), flush=True)
    return metrics


def training_step(model, teacher, optimizer, data, tok, rng, step: int, args) -> dict:
    model.train()
    stage = min((step - 1) // args.stage_steps, len(args.lengths) - 1)
    length = args.lengths[stage]
    if stage and args.length_replay > 0 and rng.random() < args.length_replay:
        length = int(rng.choice(args.lengths[:stage]))
    tasks = tuple(rng.choice(("lookup", "update", "two_hop"), size=args.batch_size // 2,
                             p=(0.6, 0.3, 0.1)).tolist())
    cases = make_cases(tok, data["train"], rng, length, args.batch_size, "train", tasks=tasks,
                       value_partition=args.value_partition, shuffle_facts=args.shuffle_facts,
                       near_fraction=args.near_fraction)
    ids, weights = training_batch(cases, tok.token_to_id("<eos>"), "cuda")
    warmup = min(1.0, step / 30)
    for group in optimizer.param_groups:
        group["lr"] = args.lr * warmup
    optimizer.zero_grad(set_to_none=True)
    loss = memory_loss(model, ids, weights, args.chunk_size)
    loss.backward()
    replay_ids, labels = replay_batch(data, rng, args.batch_size, step, "cuda")
    replay, ce, kl = replay_loss(model, teacher, replay_ids, labels, args.distill_weight)
    (args.replay_weight * replay).backward()
    grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0,
                                               error_if_nonfinite=True)
    if not torch.isfinite(loss) or not torch.isfinite(replay):
        raise RuntimeError(f"Non-finite loss at step {step}")
    optimizer.step()
    return {"step": step, "context_length": length, "answer_loss": float(loss.detach()),
            "replay_ce": ce, "replay_kl": kl, "grad_norm": float(grad_norm),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


def run_training(model, teacher, optimizer, tok, data, rng, args, baseline, start: int) -> None:
    stop_requested = []
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.append(True))
    signal.signal(signal.SIGINT, lambda *_: stop_requested.append(True))
    best_path = args.run_dir / "best_metrics.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else baseline
    latest, regression_count, memory_regressions = {}, 0, 0
    started = time.perf_counter()
    for step in range(start + 1, args.steps + 1):
        torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        latest = training_step(model, teacher, optimizer, data, tok, rng, step, args)
        latest["step_seconds"] = time.perf_counter() - tick
        latest["context_tokens_per_sec"] = args.batch_size * latest["context_length"] / latest["step_seconds"]
        if step % 10 == 0 or step == start + 1:
            print("TRAIN " + json.dumps(latest), flush=True)
            atomic_json(args.run_dir / "train_status.json", latest)
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_and_log(model, tok, data, args, baseline, step, latest)
            regression_count = regression_count + 1 if not metrics["language_gate_passed"] else 0
            degraded = metrics["mean_answer_nll"] > best["mean_answer_nll"] * (1 + args.memory_tolerance)
            memory_regressions = memory_regressions + 1 if degraded else 0
            if metrics["language_gate_passed"] and metrics["mean_answer_nll"] < best["mean_answer_nll"]:
                best = metrics
                atomic_json(best_path, best)
                temporary = args.run_dir / "best_model.pt.tmp"
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temporary)
                temporary.replace(args.run_dir / "best_model.pt")
        should_stop = (stop_requested or (args.run_dir / "STOP").exists()
                       or regression_count >= 2 or memory_regressions >= 2)
        if step % args.save_every == 0 or step == args.steps or should_stop:
            save_checkpoint(model, optimizer, rng, step, latest, args)
        if should_stop:
            print(f"STOPPED step={step} language_regressions={regression_count} memory_regressions={memory_regressions}", flush=True)
            break
    print(f"FINISHED last_step={latest.get('step', start)} elapsed={time.perf_counter() - started:.1f}", flush=True)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Memory v3 training requires CUDA")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if (args.run_dir / "latest.pt").exists() and args.resume is None:
        raise FileExistsError("Existing checkpoint: use --resume or a new run directory")
    package = Path(__file__).resolve().parents[1]
    hashes = {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in package.rglob("*.py")}
    atomic_json(args.run_dir / ("resume_source_manifest.json" if args.resume else "source_manifest.json"), hashes)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.set_num_threads(4)
    torch.manual_seed(20261130)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    model = load_model(args.source, "cuda")
    frozen_hash = freeze_cortex(model)
    teacher = load_model(args.source, "cuda").requires_grad_(False)
    optimizer = make_optimizer(model, args.lr)
    rng = np.random.default_rng(20261130)
    start = restore(model, optimizer, rng, args.resume, args.value_partition, args.shuffle_facts) if args.resume else 0
    if args.model_state:
        model.load_state_dict(torch.load(args.model_state, map_location="cpu", weights_only=True), strict=True)
    tok = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    data = load_data(args.data_dir)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({"frozen_cortex_sha256": frozen_hash, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)})
    atomic_json(args.run_dir / ("resume_config.json" if args.resume else "config.json"), config)
    print("CONFIG " + json.dumps(config), flush=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        baseline_path = args.run_dir / ("evaluation.json" if args.eval_only else "baseline.json")
        if args.resume and baseline_path.exists() and not args.eval_only:
            baseline = json.loads(baseline_path.read_text())
        else:
            baseline = validate(model, tok, data, args, lengths=args.lengths if args.eval_only else (256, 1024))
            atomic_json(baseline_path, baseline)
            print("BASELINE " + json.dumps(baseline), flush=True)
        if not args.eval_only:
            run_training(model, teacher, optimizer, tok, data, rng, args, baseline, start)
    if freeze_cortex(model) != frozen_hash:
        raise RuntimeError("Frozen cortical parameters changed unexpectedly")


if __name__ == "__main__":
    main()
