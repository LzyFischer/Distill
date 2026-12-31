import argparse, json, pathlib, re
from collections import defaultdict


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", type=str, default="runs",
                    help="directory containing router_logs_epoch<k>.jsonl files")
    ap.add_argument("--min_count", type=int, default=1,
                    help="skip CoTs with fewer than this many occurrences")
    return ap.parse_args()


def load_epoch(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def accumulate(records, counts_pos, counts_tot):
    """route_* is [student0, student1], each 0/1 (older logs: one student index)."""
    for rec in records:
        for v in (0, 1):
            cot, route = rec[f"cot_idx_{v}"], rec[f"route_{v}"]
            if isinstance(route, int):
                route = [int(route == 0), int(route == 1)]
            for s in (0, 1):
                counts_pos[cot][s] += route[s]
                counts_tot[cot][s] += 1


def compute_rates(counts_pos, counts_tot):
    return {cot: (counts_pos[cot][0] / t[0], counts_pos[cot][1] / t[1], t[0])
            for cot, t in sorted(counts_tot.items())}


def print_table(title, rates, min_count=1):
    print(f"\n{title}")
    print(f"{'CoT':>6} {'S0_rate':>8} {'S1_rate':>8} {'total':>6}")
    for cot, (r0, r1, tot) in rates.items():
        if tot < min_count:
            continue
        print(f"{cot:>6d} {r0:8.2f} {r1:8.2f} {tot:6d}")


def main():
    args = parse_args()
    log_dir = pathlib.Path(args.log_dir)
    pattern = re.compile(r"router_logs_epoch(\d+)\.jsonl")

    epoch_files = sorted(
        (p for p in log_dir.glob("router_logs_epoch*.jsonl") if pattern.match(p.name)),
        key=lambda p: int(pattern.match(p.name).group(1)),
    )
    if not epoch_files:
        raise SystemExit(f"No router_logs_epoch*.jsonl files found in {log_dir!s}.")

    global_pos = defaultdict(lambda: [0, 0])
    global_tot = defaultdict(lambda: [0, 0])

    for ep_path in epoch_files:
        epoch_no = int(pattern.match(ep_path.name).group(1))
        recs = load_epoch(ep_path)

        pos = defaultdict(lambda: [0, 0])
        tot = defaultdict(lambda: [0, 0])
        accumulate(recs, pos, tot)

        rates = compute_rates(pos, tot)
        print_table(f"Epoch {epoch_no}", rates, args.min_count)

        for cot in tot:
            for s in (0, 1):
                global_pos[cot][s] += pos[cot][s]
                global_tot[cot][s] += tot[cot][s]

    all_rates = compute_rates(global_pos, global_tot)
    print_table("ALL EPOCHS", all_rates, args.min_count)


if __name__ == "__main__":
    main()
