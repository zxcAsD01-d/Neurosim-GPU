"""JSON event inference; deliberately contains no training or text-labeling path."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .features import EventEncoder, LabelEvent
from .loader import available_variants, label_names, load_model
from .model import probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroSim Label Core: inference only")
    parser.add_argument("--variant", choices=available_variants(), default="scale-1024")
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    parser.add_argument("--input", type=Path, required=True, help="JSON containing a nonempty events array")
    parser.add_argument("--output", type=Path, help="JSON output; defaults to stdout")
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        events = payload["events"]
        if not isinstance(events, list) or not events:
            raise ValueError("events must be a nonempty array")
        encoder = EventEncoder()
        encoded = [encoder.encode(LabelEvent(**event)) for event in events]
        features = torch.stack([pair[0] for pair in encoded]).unsqueeze(0).to(args.device)
        intervals = torch.stack([pair[1] for pair in encoded]).unsqueeze(0).to(args.device)
        output = probabilities(load_model(args.variant, args.device)(features, intervals))
        result = {"variant": args.variant, "n_events": len(events), "labels": label_names(),
                  "predictions": {name: value[0].cpu().tolist() for name, value in output.items()}}
        text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, FloatingPointError) as exc:
        parser.exit(1, f"Inference failed: {exc}\n")


if __name__ == "__main__":
    main()
