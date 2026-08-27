"""Sweep chunk sizes for scan GP-biased attention in isolated workers."""

import argparse
import csv
import json
from pathlib import Path

from backend_memory_benchmark import printable_row, run_isolated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locations", nargs="+", type=int, default=[4096])
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[128, 256, 512, 1024])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--coord-dim", type=int, default=2)
    parser.add_argument("--lengthscale", type=float, default=20.0)
    parser.add_argument("--variance", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=-1.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sample-interval", type=float, default=0.05)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--nvidia-smi", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=23)
    return parser.parse_args()


def row_with_chunks(result: dict, qs_chunk_size: int, ks_chunk_size: int) -> dict:
    row = printable_row(result)
    row["qs_chunk_size"] = qs_chunk_size
    row["ks_chunk_size"] = ks_chunk_size
    return row


def main() -> None:
    args = parse_args()
    results = []
    rows = []
    for location in args.locations:
        for qs_chunk_size in args.chunk_sizes:
            for ks_chunk_size in args.chunk_sizes:
                args.backends = ["scan"]
                args.qs_chunk_size = qs_chunk_size
                args.ks_chunk_size = ks_chunk_size
                print(
                    f"running scan locations={location} "
                    f"qs_chunk_size={qs_chunk_size} ks_chunk_size={ks_chunk_size}",
                    flush=True,
                )
                result = run_isolated(args, "scan", location)
                results.append(
                    {
                        "qs_chunk_size": qs_chunk_size,
                        "ks_chunk_size": ks_chunk_size,
                        **result,
                    }
                )
                row = row_with_chunks(result, qs_chunk_size, ks_chunk_size)
                rows.append(row)
                print("\t".join(str(row[key]) for key in row), flush=True)

    if rows:
        print("\nsummary")
        print("\t".join(rows[0]))
        for row in rows:
            print("\t".join(str(value) for value in row.values()))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
