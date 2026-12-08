# -*- coding: utf-8 -*-
"""
Collect total system costs directly from OSeMOSYS solver solution files.

This script is intentionally separate from the main workflow so it can be run
after any batch of model runs without changing existing postprocessing code.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import re
import time
from pathlib import Path


DEFAULT_SEARCH_ROOT = Path("workflow") / "1_Experiment"
DEFAULT_OUTPUT_CSV = Path("Results") / "OSEMOSYS_Total_System_Cost_from_sol.csv"
DEFAULT_PER_FILE_TIMEOUT = 0.0


def parse_cplex_solution(sol_file: Path) -> tuple[float | None, str | None]:
    """Read objective value and status from a CPLEX XML .sol file header."""
    max_header_bytes = 1024 * 1024

    try:
        with sol_file.open("rb") as handle:
            chunk = handle.read(max_header_bytes)
    except OSError:
        return None, None

    header_start = chunk.find(b"<header")
    if header_start == -1:
        return None, None

    header_end = chunk.find(b"/>", header_start)
    if header_end == -1:
        header_end = len(chunk)
    else:
        header_end += 2

    header_text = chunk[header_start:header_end].decode("utf-8", errors="ignore")
    objective_match = re.search(r'objectiveValue="([^"]+)"', header_text)
    status_match = re.search(r'solutionStatusString="([^"]+)"', header_text)

    try:
        objective_value = float(objective_match.group(1)) if objective_match else None
    except ValueError:
        objective_value = None

    status = status_match.group(1) if status_match else None
    return objective_value, status


def parse_text_solution(sol_file: Path) -> tuple[float | None, str | None]:
    """
    Fallback parser for non-XML .sol files.

    This looks for common objective/status tokens without assuming one exact
    solver format.
    """
    objective_value = None
    status = None

    objective_patterns = [
        re.compile(r"objective(?:\s+value)?\s*[:=]\s*([-+0-9.eE]+)", re.IGNORECASE),
        re.compile(r"objectiveValue=\"([-+0-9.eE]+)\"", re.IGNORECASE),
    ]
    status_patterns = [
        re.compile(r"solutionStatusString=\"([^\"]+)\"", re.IGNORECASE),
        re.compile(r"\b(optimal|infeasible|unbounded|feasible)\b", re.IGNORECASE),
    ]

    try:
        with sol_file.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if objective_value is None:
                    for pattern in objective_patterns:
                        match = pattern.search(line)
                        if match:
                            objective_value = float(match.group(1))
                            break

                if status is None:
                    for pattern in status_patterns:
                        match = pattern.search(line)
                        if match:
                            status = match.group(1)
                            break

                if objective_value is not None and status is not None:
                    break
    except OSError:
        return None, None

    return objective_value, status


def parse_solution(sol_file: Path) -> tuple[float | None, str | None]:
    objective_value, status = parse_cplex_solution(sol_file)
    if objective_value is not None or status is not None:
        return objective_value, status
    return parse_text_solution(sol_file)


def parse_solution_worker(sol_file: str, queue: mp.Queue) -> None:
    queue.put(parse_solution(Path(sol_file)))


def parse_solution_with_timeout(sol_file: Path, timeout_seconds: float) -> tuple[float | None, str | None, bool]:
    if timeout_seconds <= 0:
        objective_value, status = parse_solution(sol_file)
        return objective_value, status, False

    try:
        queue: mp.Queue = mp.Queue()
        process = mp.Process(target=parse_solution_worker, args=(str(sol_file), queue))
        process.start()
    except PermissionError:
        print("    Timeout worker unavailable because Windows denied multiprocessing pipes; parsing directly.")
        objective_value, status = parse_solution(sol_file)
        return objective_value, status, False

    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join()
        return None, "parse_timeout", True

    if process.exitcode != 0 or queue.empty():
        return None, "parse_failed", False

    objective_value, status = queue.get()
    return objective_value, status, False


def infer_strategy_future(sol_file: Path) -> tuple[str, int | None]:
    """
    Infer strategy and future id from folders/files like:
      Executables/Scenario1_0/Scenario1_0_Output.sol
      Futures/Scenario1/Scenario1_42/Scenario1_42_Output.sol
    """
    parent_name = sol_file.parent.name
    stem = sol_file.stem.removesuffix("_Output")

    for candidate in (parent_name, stem):
        match = re.match(r"^(?P<strategy>.+)_(?P<future>\d+)$", candidate)
        if match:
            return match.group("strategy"), int(match.group("future"))

    return parent_name, None


def collect_total_system_costs(search_root: Path, per_file_timeout: float) -> list[dict[str, object]]:
    rows = []
    directories_scanned = 0

    print(f"Searching for *_Output.sol files under: {search_root}")
    if per_file_timeout > 0:
        print(f"Per-file parse timeout: {per_file_timeout} seconds")
    else:
        print("Per-file parse timeout: disabled")

    for root, _, files in os.walk(search_root):
        directories_scanned += 1
        if directories_scanned == 1 or directories_scanned % 100 == 0:
            print(f"Scanned {directories_scanned} directories, found {len(rows)} solution files so far...")

        for file_name in sorted(files):
            if not file_name.endswith("_Output.sol"):
                continue

            sol_file = Path(root) / file_name
            try:
                size_mb = sol_file.stat().st_size / (1024 * 1024)
                size_text = f"{size_mb:.1f} MB"
            except OSError:
                size_text = "size unknown"

            start_time = time.time()
            print(f"[{len(rows) + 1}] Parsing {sol_file} ({size_text})")
            objective_value, status, timed_out = parse_solution_with_timeout(sol_file, per_file_timeout)
            elapsed = time.time() - start_time
            strategy, future_id = infer_strategy_future(sol_file)

            if timed_out:
                print(f"    Timed out after {elapsed:.1f}s. Skipping this file.")
            elif objective_value is None:
                print(f"    No objective value found after {elapsed:.1f}s. Status: {status or 'unknown'}")
            else:
                print(
                    f"    Strategy={strategy}, Future.ID={future_id}, "
                    f"TotalSystemCost={objective_value} ({elapsed:.1f}s)"
                )

            rows.append(
                {
                    "Strategy": strategy,
                    "Future.ID": future_id if future_id is not None else "",
                    "TotalSystemCost": objective_value if objective_value is not None else "",
                    "SolutionStatus": status or "",
                    "SolFile": str(sol_file),
                }
            )

    rows.sort(key=lambda row: (str(row["Strategy"]), int(row["Future.ID"] or -1), str(row["SolFile"])))
    print(f"Finished scanning {directories_scanned} directories.")
    return rows


def write_csv(rows: list[dict[str, object]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Strategy", "Future.ID", "TotalSystemCost", "SolutionStatus", "SolFile"]

    print(f"Writing {len(rows)} rows to: {output_csv}")
    try:
        with output_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError as exc:
        raise SystemExit(
            f"Could not write {output_csv}: permission denied. "
            "Close the CSV if it is open, or use --output-csv with a different file name."
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect total system costs from all *_Output.sol files."
    )
    parser.add_argument(
        "--search-root",
        default=str(DEFAULT_SEARCH_ROOT),
        help=f"Directory to search recursively. Default: {DEFAULT_SEARCH_ROOT}",
    )
    parser.add_argument(
        "--output-csv",
        default=str(DEFAULT_OUTPUT_CSV),
        help=f"CSV to write. Default: {DEFAULT_OUTPUT_CSV}",
    )
    parser.add_argument(
        "--per-file-timeout",
        type=float,
        default=DEFAULT_PER_FILE_TIMEOUT,
        help=(
            "Seconds to wait for each solution file before skipping it. "
            "Use 0 to disable the timeout. Default: "
            f"{DEFAULT_PER_FILE_TIMEOUT}"
        ),
    )
    args = parser.parse_args()

    search_root = Path(args.search_root)
    output_csv = Path(args.output_csv)

    rows = collect_total_system_costs(search_root, args.per_file_timeout)
    write_csv(rows, output_csv)

    parsed_count = sum(1 for row in rows if row["TotalSystemCost"] != "")
    timeout_count = sum(1 for row in rows if row["SolutionStatus"] == "parse_timeout")
    missing_count = len(rows) - parsed_count
    print("Done.")
    print(f"Parsed objective values for {parsed_count} solution files.")
    print(f"Files skipped because of timeout: {timeout_count}.")
    print(f"Files without objective values: {missing_count}.")
    print(f"Wrote: {output_csv}")


if __name__ == "__main__":
    main()
