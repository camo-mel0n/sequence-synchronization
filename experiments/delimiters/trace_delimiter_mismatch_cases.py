#!/usr/bin/env python3
"""Trace and annotate delimiter mismatch cases saved by the simulator.

This program is intentionally separate from the Monte Carlo simulator.  It
reads the recorded X/Y pairs, replays the revised divide-and-conquer rule, and
prints the sequence cuts that lead to the first incorrect split.

Positions are zero-based and intervals are half-open: [start, end) includes
``start`` but does not include ``end``.
"""

from __future__ import annotations

import ast
import math
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np


# ============================================================
# USER SETTINGS - Change only this section at first
# ============================================================

INPUT_FILE = Path("delimiter_mismatch_cases.txt")
# Text file produced by delimiter_mismatch_simulation.py.

OUTPUT_FILE = Path("parsed_delimiter_mismatches.txt")
# Human-readable trace written by this program.

CASE_NUMBERS: Optional[list[int]] = None
# None means trace every mismatch in INPUT_FILE.
# To inspect selected cases, use for example:
# CASE_NUMBERS = [5713, 15309, 23105]

C = 3.0
# Delimiter length = ceil(C * log2(current X-part length)).

W = 2
# A valid part containing at most W deletions is treated as correctable.

BITS_PER_LINE = 60
# Number of bits printed on each line in the alignment display.


@dataclass
class Part:
    """One current recursive X/Y subproblem."""

    x: np.ndarray
    y: np.ndarray
    depth: int
    path: str
    x_global_start: int
    y_global_start: int


def parse_cases(path: Path) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Read all ``Mismatch case ... array(...), array(...)`` records."""
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"Mismatch case\s+(\d+)\s*\n"
        r"array\((\[[^\)]*?\])\),\s*\n"
        r"array\((\[[^\)]*?\])\)",
        re.DOTALL,
    )
    cases: list[tuple[int, np.ndarray, np.ndarray]] = []
    for match in pattern.finditer(text):
        case_number = int(match.group(1))
        x = np.asarray(ast.literal_eval(match.group(2)), dtype=np.int8)
        y = np.asarray(ast.literal_eval(match.group(3)), dtype=np.int8)
        cases.append((case_number, x, y))

    if not cases:
        raise ValueError(
            f"No mismatch cases were found in {path}. "
            "Check INPUT_FILE and the file format."
        )
    return cases


def is_subsequence(x: np.ndarray, y: np.ndarray) -> bool:
    """Return True exactly when y can be obtained from x by deletions."""
    j = 0
    for bit in x:
        if j < len(y) and bit == y[j]:
            j += 1
    return j == len(y)


def delimiter_length(n: int, c: float) -> int:
    """Compute ceil(c log_2 n), capped at the current part length."""
    if n <= 1:
        return n
    return min(n, max(1, math.ceil(c * math.log2(n))))


def delimiter_starts(n: int, length: int) -> Iterator[int]:
    """Yield center, right 1, left 1, right 2, left 2, ... starts."""
    if length <= 0 or length > n:
        return

    center = min(max(0, n // 2 - length // 2), n - length)
    seen: set[int] = set()

    def new_start(start: int) -> Optional[int]:
        start = min(max(0, start), n - length)
        if start in seen:
            return None
        seen.add(start)
        return start

    first = new_start(center)
    if first is not None:
        yield first

    max_distance = math.ceil(n / length) + 1
    for distance in range(1, max_distance + 1):
        for sign in (1, -1):  # right first, then left
            raw = center + sign * distance * length
            if raw < 0 or raw > n - length:
                continue
            value = new_start(raw)
            if value is not None:
                yield value

    # Include the two boundary blocks if center stepping did not reach them.
    for raw in (0, n - length):
        value = new_start(raw)
        if value is not None:
            yield value


def exact_occurrences(y: np.ndarray, delimiter: np.ndarray) -> list[int]:
    """Return all exact delimiter starting positions in the current y."""
    length = len(delimiter)
    if length == 0 or length > len(y):
        return []
    return [
        start
        for start in range(len(y) - length + 1)
        if np.array_equal(y[start : start + length], delimiter)
    ]


def choose_occurrence(occurrences: list[int], theoretical: int) -> Optional[int]:
    """Choose the occurrence closest to the theoretical position.

    There is no distance limit.  A smaller starting index breaks an exact tie.
    """
    if not occurrences:
        return None
    return min(occurrences, key=lambda start: (abs(start - theoretical), start))


def bit_string(values: np.ndarray) -> str:
    return "".join(map(str, values.tolist()))


def split_string(values: np.ndarray, start: int, length: int) -> str:
    """Display a current sequence as left | {delimiter} | right."""
    left = bit_string(values[:start]) or "(empty)"
    middle = bit_string(values[start : start + length]) or "(empty)"
    right = bit_string(values[start + length :]) or "(empty)"
    return f"{left}  |  {{{middle}}}  |  {right}"


def one_leftmost_alignment(x: np.ndarray, y: np.ndarray) -> tuple[list[int], list[int]]:
    """Return one valid leftmost embedding of y in x and deleted X indices.

    Repeated bits can make the true deletion pattern ambiguous.  This function
    gives one valid explanation; it does not claim to recover the actual random
    deletion mask used by the simulation.
    """
    matched: list[int] = []
    j = 0
    for i, bit in enumerate(x):
        if j < len(y) and bit == y[j]:
            matched.append(i)
            j += 1
    if j != len(y):
        raise ValueError("Y is not a subsequence of X.")
    matched_set = set(matched)
    deleted = [i for i in range(len(x)) if i not in matched_set]
    return matched, deleted


def alignment_lines(x: np.ndarray, y: np.ndarray, width: int) -> list[str]:
    """Format one valid full-sequence deletion alignment."""
    matched, deleted = one_leftmost_alignment(x, y)
    deleted_set = set(deleted)
    y_at_x = {x_index: y_index for y_index, x_index in enumerate(matched)}
    lines = [
        "One valid leftmost X-to-Y alignment:",
        "  D below means that this X position is deleted in this alignment.",
        "  The index row shows each global X index modulo 10.",
        "  Because repeated bits can cause ambiguity, this may not be the",
        "  original random deletion mask used to generate the case.",
    ]
    label_width = 18
    for block_start in range(0, len(x), width):
        block_end = min(len(x), block_start + width)
        indices = " ".join(str(i % 10) for i in range(block_start, block_end))
        x_bits = " ".join(str(int(x[i])) for i in range(block_start, block_end))
        marks = " ".join("D" if i in deleted_set else "." for i in range(block_start, block_end))
        y_indices = [y_at_x[i] for i in range(block_start, block_end) if i in y_at_x]
        if y_indices:
            y_range = f"Y indices represented here: [{min(y_indices)}, {max(y_indices) + 1})"
        else:
            y_range = "No Y bits represented here"
        lines.extend(
            [
                f"{'  index mod 10':<{label_width}}{indices}",
                f"{f'  X[{block_start:03d}:{block_end:03d}]':<{label_width}}{x_bits}",
                f"{'  status':<{label_width}}{marks}",
                f"  {y_range}",
            ]
        )
    return lines


def trace_case(case_number: int, x0: np.ndarray, y0: np.ndarray) -> list[str]:
    """Replay one case and return a human-readable trace."""
    pending = deque(
        [
            Part(
                x=x0,
                y=y0,
                depth=0,
                path="root",
                x_global_start=0,
                y_global_start=0,
            )
        ]
    )
    lines = [
        "=" * 88,
        f"MISMATCH CASE {case_number}",
        "=" * 88,
        f"Initial X length: {len(x0)}",
        f"Initial Y length: {len(y0)}",
        f"Total deletions: {len(x0) - len(y0)}",
        "",
    ]
    lines.extend(alignment_lines(x0, y0, BITS_PER_LINE))
    lines.append("")

    accepted_split_number = 0
    delimiter_attempt_number = 0

    while pending:
        part = pending.popleft()
        x, y = part.x, part.y

        if not is_subsequence(x, y):
            lines.extend(
                [
                    f"ERROR: invalid state was reached at path {part.path}.",
                    "This should have been reported immediately after its parent split.",
                ]
            )
            return lines

        deletions = len(x) - len(y)
        if deletions <= W:
            lines.append(
                f"STOP {part.path}: |X|={len(x)}, |Y|={len(y)}, "
                f"deletions={deletions} <= W={W}."
            )
            continue

        length = delimiter_length(len(x), C)
        if length == 0 or length >= len(x):
            lines.append(
                f"STOP {part.path}: current part is too short for another proper split."
            )
            continue

        found = False
        local_attempt = 0
        for x_start in delimiter_starts(len(x), length):
            local_attempt += 1
            delimiter_attempt_number += 1
            delimiter = x[x_start : x_start + length]

            x_center_start = len(x) // 2 - length // 2
            shift_from_center = x_start - x_center_start
            theoretical_y = max(
                0,
                min(
                    len(y) - length,
                    len(y) // 2 - length // 2 + shift_from_center,
                ),
            )

            occurrences = exact_occurrences(y, delimiter)
            chosen_y = choose_occurrence(occurrences, theoretical_y)
            if chosen_y is None:
                lines.append(
                    f"FAILED delimiter attempt {delimiter_attempt_number}: "
                    f"path={part.path}, local attempt={local_attempt}, "
                    f"X local start={x_start}, delimiter={bit_string(delimiter)}"
                )
                continue

            accepted_split_number += 1
            found = True
            x_left = x[:x_start]
            x_right = x[x_start + length :]
            y_left = y[:chosen_y]
            y_right = y[chosen_y + length :]
            left_ok = is_subsequence(x_left, y_left)
            right_ok = is_subsequence(x_right, y_right)

            x_global_delimiter_start = part.x_global_start + x_start
            y_global_match_start = part.y_global_start + chosen_y

            lines.extend(
                [
                    "",
                    "-" * 88,
                    f"ACCEPTED SPLIT {accepted_split_number}",
                    f"Path={part.path}, depth={part.depth}, "
                    f"delimiter attempt={delimiter_attempt_number} "
                    f"(local attempt {local_attempt})",
                    f"Current X global interval: "
                    f"[{part.x_global_start}, {part.x_global_start + len(x)})",
                    f"Current Y global interval: "
                    f"[{part.y_global_start}, {part.y_global_start + len(y)})",
                    f"Current lengths: |X|={len(x)}, |Y|={len(y)}, "
                    f"deletions={deletions}",
                    f"Delimiter length: {length}",
                    f"Delimiter: {bit_string(delimiter)}",
                    f"X delimiter local interval: [{x_start}, {x_start + length})",
                    f"X delimiter global interval: "
                    f"[{x_global_delimiter_start}, {x_global_delimiter_start + length})",
                    f"Theoretical Y local start: {theoretical_y}",
                    f"All exact Y local starts: {occurrences}",
                    f"Chosen Y local interval: [{chosen_y}, {chosen_y + length})",
                    f"Chosen Y global interval: "
                    f"[{y_global_match_start}, {y_global_match_start + length})",
                    f"Displacement from theoretical position: "
                    f"{chosen_y - theoretical_y:+d}",
                    "",
                    "Current X shown as LEFT | {DELIMITER} | RIGHT:",
                    "  " + split_string(x, x_start, length),
                    "Current Y shown as LEFT | {MATCHED COPY} | RIGHT:",
                    "  " + split_string(y, chosen_y, length),
                    "",
                    f"Left subsequence check:  {left_ok}",
                    f"Right subsequence check: {right_ok}",
                    f"X-left/Y-left lengths:   {len(x_left)}/{len(y_left)}",
                    f"X-right/Y-right lengths: {len(x_right)}/{len(y_right)}",
                ]
            )

            if not left_ok or not right_ok:
                lines.extend(
                    [
                        "",
                        "*** FIRST DELIMITER MISMATCH OCCURS HERE ***",
                        f"Incorrect delimiter: {bit_string(delimiter)}",
                        f"Failing side(s): "
                        f"{'left ' if not left_ok else ''}"
                        f"{'right' if not right_ok else ''}".strip(),
                        "Student task: use these intervals to annotate the original",
                        "X and Y arrays and explain why the selected copy gives an",
                        "invalid division.",
                        "",
                    ]
                )
                return lines

            # The delimiter itself is synchronized. Only the two sides remain.
            pending.append(
                Part(
                    x=x_left,
                    y=y_left,
                    depth=part.depth + 1,
                    path=part.path + "L",
                    x_global_start=part.x_global_start,
                    y_global_start=part.y_global_start,
                )
            )
            pending.append(
                Part(
                    x=x_right,
                    y=y_right,
                    depth=part.depth + 1,
                    path=part.path + "R",
                    x_global_start=x_global_delimiter_start + length,
                    y_global_start=y_global_match_start + length,
                )
            )
            break

        if not found:
            lines.append(
                f"EXHAUSTED {part.path}: no attempted delimiter was found. "
                "The current part is treated as transmitted in full."
            )

    lines.extend(
        [
            "",
            "WARNING: replay ended without reproducing a mismatch.",
            "Check that C, W, and the matching rule agree with the simulator.",
            "",
        ]
    )
    return lines


def main() -> None:
    if C <= 0 or W < 0 or BITS_PER_LINE < 1:
        raise ValueError("Require C > 0, W >= 0, and BITS_PER_LINE >= 1.")

    cases = parse_cases(INPUT_FILE)
    available = {case_number for case_number, _, _ in cases}
    if CASE_NUMBERS is not None:
        missing = sorted(set(CASE_NUMBERS) - available)
        if missing:
            raise ValueError(f"Requested cases not found in INPUT_FILE: {missing}")
        selected = [case for case in cases if case[0] in set(CASE_NUMBERS)]
    else:
        selected = cases

    output_lines = [
        "DELIMITER MISMATCH PARSING REPORT",
        "Positions are zero-based; intervals use [start, end).",
        f"Input file: {INPUT_FILE}",
        f"Cases traced: {len(selected)}",
        f"Parameters: C={C}, W={W}",
        "Matching rule: closest exact occurrence to the theoretical position,",
        "with no distance limit.",
        "",
    ]

    for case_number, x, y in selected:
        output_lines.extend(trace_case(case_number, x, y))

    OUTPUT_FILE.write_text("\n".join(output_lines), encoding="utf-8")
    print(f"Parsed {len(selected)} mismatch case(s).")
    print(f"Saved the detailed trace to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
