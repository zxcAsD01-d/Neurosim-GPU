"""CLI for incremental inference with the released NeuroLM snapshots."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .checkpoint import load_model
from .streaming import init_state, step


def consume(model, tokenizer: Tokenizer, text: str, state) -> torch.Tensor:
    ids = tokenizer.encode(text).ids
    if not ids:
        raise ValueError("Input text produced no tokens")
    device = model.neocortex.in_embed.weight.device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for token in ids:
            logits = step(model, torch.tensor([token], device=device), state)
    return logits


def generate(model, tokenizer: Tokenizer, logits: torch.Tensor, state,
             max_new_tokens: int, temperature: float) -> str:
    ids = []
    with torch.autocast(logits.device.type, dtype=torch.bfloat16, enabled=logits.is_cuda):
        for _ in range(max_new_tokens):
            if temperature == 0:
                token = logits.argmax(-1)
            else:
                token = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).squeeze(-1)
            logits = step(model, token, state)
            if token.item() == tokenizer.token_to_id("<eos>"):
                break
            ids.append(token.item())
    return tokenizer.decode(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prompt", help="Single continuation; omit for an interactive session")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature < 0:
        parser.error("max-new-tokens must be positive and temperature nonnegative")
    model = load_model(args.model, args.device)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    state = init_state(model)
    if args.prompt is not None:
        logits = consume(model, tokenizer, args.prompt, state)
        print(generate(model, tokenizer, logits, state, args.max_new_tokens, args.temperature))
        return
    print("增量会话：/reset 清空内部状态，/quit 退出。模型仍为实验模型。")
    while True:
        try:
            text = input("你：")
        except EOFError:
            break
        if text == "/quit":
            break
        if text == "/reset":
            state = init_state(model)
            print("状态已清空。")
        elif text.strip():
            logits = consume(model, tokenizer, f"\n用户：{text}\n助手：", state)
            print("模型：" + generate(model, tokenizer, logits, state, args.max_new_tokens, args.temperature))


if __name__ == "__main__":
    main()
