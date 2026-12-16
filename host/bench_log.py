"""Save the BENCH / MEM / FED / FEDB lines that window_fl prints into CSV files.

Sends a few commands to a board, keeps the full serial log, and appends the
measurement lines to bench.csv, mem.csv, fed.csv and fedb.csv (default folder:
data/bench). Every row gets the board name and a run id.

Examples:

    uv run python -m host.bench_log --port /dev/ttyACM0 --board A --cmd "bench 200" --cmd mem

    # FedAvg timing: start B first, then A
    uv run python -m host.bench_log --port /dev/ttyACM1 --board B --cmd fed --idle 0 --max-time 900
    uv run python -m host.bench_log --port /dev/ttyACM0 --board A --cmd reset --cmd "fed 20 2" --idle 60

    # or parse something you copied from the Serial Monitor
    uv run python -m host.bench_log --from-log monitor.txt --board A
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

TABLES = {
    "BENCH": ("bench.csv", ["name", "n", "min_us", "mean_us", "max_us", "mean_cycles",
                            "micros_mean_us", "stack_bytes"]),
    "MEM": ("mem.csv", ["phase", "item", "bytes"]),
    "FED": ("fed.csv", ["round", "train_a_ms", "wait_b_ms", "fetch_ms", "merge_us", "send_ms",
                        "round_ms", "msgs_sent", "msgs_read"]),
    "FEDB": ("fedb.csv", ["round", "local_epochs", "train_ms"]),
}


def parse_line(line: str) -> tuple[str, list[str]] | None:
    line = line.strip()
    tag, _, rest = line.partition(",")
    if tag not in TABLES or not rest:
        return None
    fields = rest.split(",")
    columns = TABLES[tag][1]
    if fields[0] == columns[0] or len(fields) != len(columns):  # header or broken line
        return None
    return tag, fields


def append_rows(out_dir: Path, rows: dict[str, list[list[str]]], board: str, run: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag, fields_list in rows.items():
        if not fields_list:
            continue
        name, columns = TABLES[tag]
        path = out_dir / name
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run", "board", *columns])
            for fields in fields_list:
                w.writerow([run, board, *fields])
        print(f"[bench_log] {len(fields_list):4d} rows -> {path}", file=sys.stderr)


def collect(lines, rows: dict[str, list[list[str]]], log) -> None:
    for line in lines:
        if log:
            log.write(line + "\n")
        parsed = parse_line(line)
        if parsed:
            rows[parsed[0]].append(parsed[1])


def read_serial(args, rows, log) -> None:
    import serial  # pyserial

    with serial.Serial(args.port, args.baud, timeout=0.2) as ser:
        time.sleep(args.settle)
        ser.reset_input_buffer()
        start = time.monotonic()
        buf = b""

        def pump(idle_s: float) -> None:
            # read until the board has been quiet for idle_s (0 = until --max-time)
            nonlocal buf
            last = time.monotonic()
            while time.monotonic() - start < args.max_time:
                chunk = ser.read(4096)
                now = time.monotonic()
                if chunk:
                    last = now
                    buf += chunk
                    *done, buf = buf.split(b"\n")
                    lines = [d.decode(errors="replace").rstrip("\r") for d in done]
                    for line in lines:
                        print(line)
                    collect(lines, rows, log)
                elif idle_s > 0 and now - last >= idle_s:
                    return

        for i, cmd in enumerate(args.cmd):
            ser.write((cmd + "\n").encode())
            ser.flush()
            last = i == len(args.cmd) - 1
            pump(args.idle if last else args.gap)
        if not args.cmd:
            pump(0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--port", help="serial port of the board, e.g. /dev/ttyACM0")
    src.add_argument("--from-log", type=Path, help="parse a saved serial log instead of a board")
    p.add_argument("--board", default="A", help="label stored with every row (default A)")
    p.add_argument("--cmd", action="append", default=[],
                   help="command to send (repeatable); without --cmd we just listen")
    p.add_argument("--idle", type=float, default=8.0,
                   help="quiet seconds that end the last command (0 = wait for --max-time)")
    p.add_argument("--gap", type=float, default=3.0,
                   help="quiet seconds that end the other commands")
    p.add_argument("--max-time", type=float, default=600.0, help="overall time limit in seconds")
    p.add_argument("--settle", type=float, default=1.0, help="wait after opening the port")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--out", type=Path, default=Path("data/bench"),
                   help="output folder")
    args = p.parse_args(argv)

    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows: dict[str, list[list[str]]] = {tag: [] for tag in TABLES}

    if args.from_log:
        collect(args.from_log.read_text(errors="replace").splitlines(), rows, None)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        log_path = args.out / f"{run}_board{args.board}.log"
        with log_path.open("w") as log:
            try:
                read_serial(args, rows, log)
            except KeyboardInterrupt:
                print("\n[bench_log] stopped", file=sys.stderr)
        print(f"[bench_log] serial log -> {log_path}", file=sys.stderr)

    append_rows(args.out, rows, args.board, run)
    if not any(rows.values()):
        print("[bench_log] no BENCH/MEM/FED lines found", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
