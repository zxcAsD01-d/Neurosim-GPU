"""Seeded synthetic QA with held-out values and counterfactual pairs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from tokenizers import Tokenizer

NAMES = ("小林", "小周", "小陈", "小王", "小赵", "小吴", "小何", "小杨",
         "小李", "小孙", "小郑", "小徐", "小朱", "小胡", "小高", "小马")
OBJECTS = ("雨伞", "钥匙", "书包", "铅笔", "杯子", "手表", "围巾", "风筝",
           "台灯", "水壶", "相机", "耳机", "地图", "信封", "钱包", "铃铛")
TASKS = ("lookup", "update", "two_hop")


@dataclass
class MemoryCase:
    prefix: list[int]
    query: list[int]
    answer: list[int]
    text: str
    kind: str
    pair: int


def sample_value(rng: np.random.Generator, split: str, partition: str = "range") -> str:
    bounds = {"train": (100, 700), "dev": (700, 850), "test": (850, 1000)}
    if partition == "checksum":
        allowed = {"train": tuple(range(8)), "dev": (8,), "test": (9,)}[split]
        while True:
            number = int(rng.integers(100, 1000))
            if sum(map(int, str(number))) % 10 in allowed:
                return str(rng.choice(OBJECTS)) + str(number)
    if partition != "range":
        raise ValueError("Unsupported value partition")
    low, high = bounds[split]
    return str(rng.choice(OBJECTS)) + str(int(rng.integers(low, high)))


def fact_layout(names: list[str], values: list[str], kind: str) -> tuple[list[str], str]:
    a, b, c = names
    first, second, third, old = values
    facts = [f"{a}的暗号是{first}。", f"{b}的暗号是{second}。", f"{c}的暗号是{third}。"]
    query = f"{a}的暗号是什么？"
    if kind == "update":
        facts[0] = f"{a}的旧暗号是{old}。"
        facts.append(f"更新：{a}的暗号现在改为{first}，旧暗号作废。")
    elif kind == "two_hop":
        facts[0] = f"{a}的联络人是{b}。"
        facts[1] = f"{b}的暗号是{first}。"
        query = f"{a}的联络人的暗号是什么？"
    return facts, query


def pack_prefix(tok: Tokenizer, facts: list[str], noise: np.ndarray,
                length: int, near: bool = False) -> list[int]:
    encoded = [tok.encode("\n【资料】" + text + "\n").ids for text in facts]
    count = length - sum(map(len, encoded))
    if count < 8:
        raise ValueError("Context is too short for the requested facts")
    positions = np.linspace(count // 12, count * 2 // 3, len(facts)).astype(int)
    if near:
        positions = np.linspace(max(0, count - 32), count, len(facts)).astype(int)
    tokens, previous = [], 0
    for position, fact in zip(positions, encoded):
        tokens.extend(noise[previous:position].tolist())
        tokens.extend(fact)
        previous = int(position)
    tokens.extend(noise[previous:count].tolist())
    if len(tokens) != length:
        raise RuntimeError("Synthetic context length mismatch")
    return tokens


def fact_order(rng: np.random.Generator, kind: str, shuffle: bool) -> list[int]:
    count = 4 if kind == "update" else 3
    order = rng.permutation(count).tolist() if shuffle else list(range(count))
    if kind == "update" and order.index(0) > order.index(3):
        old, new = order.index(0), order.index(3)
        order[old], order[new] = order[new], order[old]
    return order


def paired_cases(tok, noise, rng, length, split, kind, pair,
                 value_partition, shuffle_facts, near_fraction) -> list[MemoryCase]:
    eos = tok.token_to_id("<eos>")
    names = list(rng.choice(NAMES, 3, replace=False))
    values = [sample_value(rng, split, value_partition) for _ in range(4)]
    alternate = sample_value(rng, split, value_partition)
    while alternate == values[0]:
        alternate = sample_value(rng, split, value_partition)
    start = int(rng.integers(0, len(noise) - length - 1))
    order = fact_order(rng, kind, shuffle_facts)
    near = near_fraction > 0 and rng.random() < near_fraction
    cases = []
    for answer in (values[0], alternate):
        facts, query = fact_layout(names, [answer, *values[1:]], kind)
        prefix = pack_prefix(tok, [facts[index] for index in order], noise[start:start + length], length, near)
        question = tok.encode("\n问：" + query + "\n答：").ids
        cases.append(MemoryCase(prefix, question, tok.encode(answer).ids + [eos], answer, kind, pair))
    return cases


def make_cases(tok: Tokenizer, noise: np.ndarray, rng: np.random.Generator,
               length: int, count: int, split: str,
               tasks: tuple[str, ...] = TASKS, value_partition: str = "range",
               shuffle_facts: bool = False, near_fraction: float = 0) -> list[MemoryCase]:
    if count < 2 or count % 2 or split not in ("train", "dev", "test"):
        raise ValueError("Use an even case count and a valid data split")
    if len(noise) <= length + 1 or not tasks or any(task not in TASKS for task in tasks):
        raise ValueError("Insufficient noise or invalid tasks")
    eos = tok.token_to_id("<eos>")
    if eos is None:
        raise ValueError("Tokenizer has no <eos> token")
    if not 0 <= near_fraction <= 1:
        raise ValueError("near_fraction must be between zero and one")
    cases = []
    for pair in range(count // 2):
        kind = tasks[pair % len(tasks)]
        cases.extend(paired_cases(tok, noise, rng, length, split, kind, pair,
                                  value_partition, shuffle_facts, near_fraction))
    return cases


def training_batch(cases: list[MemoryCase], eos: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    sequences = [case.prefix + case.query + case.answer for case in cases]
    length = max(map(len, sequences))
    ids = torch.full((len(cases), length), eos, dtype=torch.long, device=device)
    weights = torch.zeros(len(cases), length - 1, device=device)
    for index, (case, sequence) in enumerate(zip(cases, sequences)):
        ids[index, :len(sequence)] = torch.tensor(sequence, device=device)
        begin = len(case.prefix) + len(case.query) - 1
        weights[index, begin:len(sequence) - 1] = 1
    return ids, weights
