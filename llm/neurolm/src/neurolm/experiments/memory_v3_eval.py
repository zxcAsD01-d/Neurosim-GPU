"""Streaming QA ablations; aggregate reports never include private text."""
from __future__ import annotations

from collections import defaultdict
import math
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..stateful import forward_chunk, state_bytes
from ..streaming import RecurrentState, init_state, step
from .memory_v3_data import MemoryCase, make_cases


def select_state(state: RecurrentState, indices: list[int], mode: str) -> RecurrentState:
    device = state.cortex[0][0].device
    selection = torch.tensor(indices, device=device)
    groups = [[tuple(value.index_select(0, selection) for value in triple) for triple in collection]
              for collection in (state.cortex, state.hippocampus)]
    if mode == "reset_all":
        groups[0] = [tuple(torch.zeros_like(value) for value in triple) for triple in groups[0]]
    if mode in ("reset_hippocampus", "reset_all"):
        groups[1] = [tuple(torch.zeros_like(value) for value in triple) for triple in groups[1]]
    return RecurrentState(*groups)


def query_metrics(model, tok, cases: list[MemoryCase], state: RecurrentState) -> list[dict]:
    device = model.neocortex.in_embed.weight.device
    queries = torch.tensor([case.query for case in cases], device=device)
    hidden, query_state = forward_chunk(model, queries, state)
    logits = F.linear(hidden[:, -1], model.neocortex.in_embed.weight).float()
    generated = [[] for _ in cases]
    finished = torch.zeros(len(cases), device=device, dtype=torch.bool)
    eos = tok.token_to_id("<eos>")
    for _ in range(12):
        tokens = logits.argmax(-1)
        for index, token in enumerate(tokens.tolist()):
            if not finished[index] and token != eos:
                generated[index].append(token)
        finished |= tokens == eos
        if bool(finished.all()):
            break
        logits = step(model, tokens, query_state)
    nlls = answer_nll(model, cases, state)
    rows = []
    for case, tokens, nll in zip(cases, generated, nlls):
        prediction = tok.decode(tokens).strip().rstrip("。")
        item = re.sub(r"\d+$", "", case.text)
        digits = re.search(r"\d+$", case.text).group()
        rows.append({"kind": case.kind, "pair": case.pair,
                     "exact": prediction == case.text, "nll": nll,
                     "item_hit": item in prediction, "digits_hit": digits in prediction,
                     "prediction": prediction})
    return rows


def answer_nll(model, cases: list[MemoryCase], state: RecurrentState) -> list[float]:
    device = model.neocortex.in_embed.weight.device
    lengths = [len(case.query) + len(case.answer) - 1 for case in cases]
    ids = torch.zeros(len(cases), max(lengths), dtype=torch.long, device=device)
    for index, case in enumerate(cases):
        sequence = case.query + case.answer[:-1]
        ids[index, :len(sequence)] = torch.tensor(sequence, device=device)
    hidden, _ = forward_chunk(model, ids, state)
    result = []
    for index, case in enumerate(cases):
        begin = len(case.query) - 1
        logits = F.linear(hidden[index, begin:begin + len(case.answer)], model.neocortex.in_embed.weight)
        labels = torch.tensor(case.answer, device=device)
        result.append(float(F.cross_entropy(logits.float(), labels)))
    return result


def summarize(rows: list[dict]) -> dict:
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair"]].append(row)
    result = {"count": len(rows), "exact_hits": sum(row["exact"] for row in rows),
              "answer_nll": float(np.mean([row["nll"] for row in rows])),
              "paired_both_exact": sum(all(row["exact"] for row in pair) for pair in pairs.values()),
              "pair_count": len(pairs)}
    result["exact_pct"] = 100 * result["exact_hits"] / len(rows)
    result["item_hits"] = sum(row["item_hit"] for row in rows)
    result["digits_hits"] = sum(row["digits_hit"] for row in rows)
    result["counterfactual_changed_pairs"] = sum(pair[0]["prediction"] != pair[1]["prediction"]
                                                 for pair in pairs.values() if len(pair) == 2)
    result["by_task"] = {}
    for kind in sorted({row["kind"] for row in rows}):
        subset = [row for row in rows if row["kind"] == kind]
        result["by_task"][kind] = {"count": len(subset),
                                   "exact_hits": sum(row["exact"] for row in subset),
                                   "answer_nll": float(np.mean([row["nll"] for row in subset]))}
    return result


@torch.inference_mode()
def evaluate_memory(model, tok, noise, lengths=(256, 1024), count=12,
                    chunk_size=256, split="dev", seed=516813, value_partition="range",
                    shuffle_facts=False) -> dict:
    model.eval()
    report = {}
    device = model.neocortex.in_embed.weight.device
    for length in lengths:
        cases = make_cases(tok, noise, np.random.default_rng(seed + length), length, count, split,
                           value_partition=value_partition, shuffle_facts=shuffle_facts)
        ids = torch.tensor([case.prefix for case in cases], device=device)
        state = init_state(model, count)
        torch.cuda.synchronize() if ids.is_cuda else None
        started = time.perf_counter()
        for chunk in ids.split(chunk_size, dim=1):
            _, state = forward_chunk(model, chunk, state)
        torch.cuda.synchronize() if ids.is_cuda else None
        entry = {"state_bytes_per_sample": state_bytes(state) // count,
                 "prefill_tokens_per_sec": count * length / (time.perf_counter() - started)}
        buckets = defaultdict(list)
        for index, case in enumerate(cases):
            buckets[len(case.query)].append(index)
        for mode in ("intact", "reset_hippocampus", "reset_all"):
            rows = []
            for indices in buckets.values():
                subset = [cases[index] for index in indices]
                rows.extend(query_metrics(model, tok, subset, select_state(state, indices, mode)))
            entry[mode] = summarize(rows)
        report[str(length)] = entry
    return report


@torch.inference_mode()
def language_ppl(model, array: np.ndarray, length=512, batches=4, batch_size=4) -> float:
    model.eval()
    rng = np.random.default_rng(64513 + length)
    device = model.neocortex.in_embed.weight.device
    total, count = 0.0, 0
    for _ in range(batches):
        starts = rng.integers(0, len(array) - length - 1, size=batch_size)
        ids = torch.tensor(np.stack([array[s:s + length + 1] for s in starts]).astype(np.int64), device=device)
        hidden, _ = forward_chunk(model, ids[:, :-1])
        for begin in range(0, length, 128):
            logits = F.linear(hidden[:, begin:begin + 128], model.neocortex.in_embed.weight).float()
            labels = ids[:, begin + 1:begin + 129]
            total += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum"))
            count += labels.numel()
    return math.exp(total / count)


@torch.inference_mode()
def reply_ppl(model, pairs, limit=128, batch_size=8) -> float:
    from .finetune_qq_80k_alignment import collate_reply_batch
    model.eval()
    device = str(model.neocortex.in_embed.weight.device)
    total, count = 0.0, 0
    for begin in range(0, min(limit, len(pairs)), batch_size):
        ids, targets = collate_reply_batch(pairs[begin:begin + batch_size], device)
        hidden, _ = forward_chunk(model, ids[:, :-1])
        valid = targets != -100
        logits = F.linear(hidden[valid], model.neocortex.in_embed.weight).float()
        total += float(F.cross_entropy(logits, targets[valid], reduction="sum"))
        count += int(valid.sum())
    if not count:
        raise ValueError("Reply validation contains no answer tokens")
    return math.exp(total / count)
