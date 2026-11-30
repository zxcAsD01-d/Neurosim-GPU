#!/usr/bin/env python3
"""Convert legacy, training or state-only snapshots to lossless Safetensors."""
import argparse
from pathlib import Path

from neurolm.checkpoint import export_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--variant", required=True)
    args = parser.parse_args()
    config = export_checkpoint(args.source, args.destination, args.variant)
    print(f"Exported {config['total_neurons']} units to {args.destination}")


if __name__ == "__main__":
    main()
