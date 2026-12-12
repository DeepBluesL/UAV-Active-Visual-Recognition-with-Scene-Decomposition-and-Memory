"""Independently verify the strict scene context edge graph.

Run from the repository root with ``python -m strict_views.check_graph``.
The audit directory can be changed with ``--audit-dir``; it must contain
``near_inputs.npz`` and ``near_matches.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_DIR = ROOT / "tmp" / "uevavd_leakage_recheck"
EXPECTED_GRAPH = ROOT / "docs" / "strict_views" / "context_edges.json"
SCENE_COUNT = 150
VIEWS_PER_SCENE = 605
ROWS_PER_SCENE = SCENE_COUNT * VIEWS_PER_SCENE
MEDIAN_TOLERANCE = 1e-6


def load_records() -> list[tuple[Any, ...]]:
    """Reconstruct the order used by the previous near-duplicate audit."""
    rows = []
    for scene in range(1, 151):
        folder = f"multiview_imgs/{scene:02d}/"
        raw = json.loads((ROOT/"dataset"/folder/"bboxes.json").read_bytes())
        group = ("development", "validation", "simple", "hard").index(partition(scene))
        for name, box in raw.items():
            valid = box[0] < box[2] and box[1] < box[3]
            rows.append((group, folder + name, box if valid else None))
    classifier = json.loads((ROOT/"output/demo/training.json").read_bytes())
    for group, key in enumerate(("train_files", "validation_files"), 4):
        rows.extend((group, "train_605/" + path.replace(chr(92), "/"), None)
                    for path in classifier[key])
    return rows


def xyz(row: tuple[Any, ...]) -> tuple[float, float, float]:
    """Read xyz coordinates from the canonical filename convention."""
    values = Path(row[1]).name.split("_")[1:6:2]
    if len(values) != 3:
        raise ValueError(f"Could not parse xyz coordinates from {row[1]!r}")
    return tuple(float(value) for value in values)  # type: ignore[return-value]


def partition(scene: int) -> str:
    offset = (scene - 1) % 30
    if offset < 18:
        return "development"
    if offset < 20:
        return "validation"
    if offset < 25:
        return "simple"
    return "hard"


def compute_border_pairs(rows: list[tuple[Any, ...]], frame: np.ndarray) -> list[list[Any]]:
    expected_shape = (ROWS_PER_SCENE, 8 * 8 * 3)
    if frame.shape != expected_shape:
        raise ValueError(f"Expected frame signatures shaped {expected_shape}, got {frame.shape}")

    aligned = frame.reshape(SCENE_COUNT, VIEWS_PER_SCENE, 8, 8, 3).copy()
    for scene_index in range(SCENE_COUNT):
        block = rows[scene_index * VIEWS_PER_SCENE : (scene_index + 1) * VIEWS_PER_SCENE]
        if len(block) != VIEWS_PER_SCENE:
            raise ValueError(f"Scene {scene_index + 1} has {len(block)} records")
        order = sorted(range(VIEWS_PER_SCENE), key=lambda index: xyz(block[index]))
        aligned[scene_index] = aligned[scene_index, order]

    outer_ring = np.ones((8, 8), dtype=bool)
    outer_ring[1:-1, 1:-1] = False
    signatures = aligned[:, :, outer_ring, :].reshape(SCENE_COUNT, VIEWS_PER_SCENE, -1)
    signatures = signatures.astype(np.float32, copy=False)

    pairs: list[list[Any]] = []
    for right in range(1, SCENE_COUNT):
        rms_by_view = np.sqrt(np.mean((signatures[:right] - signatures[right]) ** 2, axis=2))
        medians = np.median(rms_by_view, axis=1)
        for left, median in enumerate(medians):
            if float(median) < 10.0:
                pairs.append([left + 1, right + 1, float(median)])
    return pairs


def compute_near_pairs(records: list[tuple[Any, ...]], near_matches: list[list[Any]]) -> list[list[int]]:
    pairs: set[tuple[int, int]] = set()
    for item in near_matches:
        if not isinstance(item, list) or len(item) != 4:
            raise ValueError(f"Malformed near_matches entry: {item!r}")
        kind, left_row, right_row, rms = item
        if not 0 <= rms <= 5:
            raise ValueError("Unexpected RMS in near match")
        if kind not in ("frame", "crop128"):
            continue
        if not isinstance(left_row, int) or not isinstance(right_row, int):
            raise ValueError(f"Near-match row indices must be integers: {item!r}")
        if not (0 <= left_row < len(records) and 0 <= right_row < len(records)):
            raise ValueError(f"Near-match row index is out of range: {item!r}")
        if left_row >= ROWS_PER_SCENE or right_row >= ROWS_PER_SCENE:
            continue
        left_scene, right_scene = left_row // VIEWS_PER_SCENE + 1, right_row // VIEWS_PER_SCENE + 1
        if partition(left_scene) == partition(right_scene):
            continue
        pairs.add(tuple(sorted((left_scene, right_scene))))
    return [list(pair) for pair in sorted(pairs)]


def validate_expected(path: Path, border_pairs: list[list[Any]], near_pairs: list[list[int]]) -> None:
    expected = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(expected, dict) or "border_pairs" not in expected or "near_pairs" not in expected:
        raise ValueError(f"Expected graph must have border_pairs and near_pairs fields: {path}")

    expected_border = expected["border_pairs"]
    expected_near = expected["near_pairs"]
    if not isinstance(expected_border, list) or not isinstance(expected_near, list):
        raise ValueError("border_pairs and near_pairs must be lists")

    def parse_border(items: list[Any], label: str) -> dict[tuple[int, int], float]:
        parsed: dict[tuple[int, int], float] = {}
        for item in items:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError(f"{label} entries must be [scene, scene, median]: {item!r}")
            left, right, median = item
            if type(left) is not int or type(right) is not int or not isinstance(median, (int, float)):
                raise ValueError(f"Invalid {label} entry: {item!r}")
            if not (1 <= left < right <= SCENE_COUNT) or not math.isfinite(float(median)):
                raise ValueError(f"Invalid {label} pair or median: {item!r}")
            pair = (left, right)
            if pair in parsed:
                raise ValueError(f"Duplicate {label} pair: {pair}")
            parsed[pair] = float(median)
        return parsed

    def parse_near(items: list[Any], label: str) -> set[tuple[int, int]]:
        parsed: set[tuple[int, int]] = set()
        for item in items:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"{label} entries must be [scene, scene]: {item!r}")
            left, right = item
            if type(left) is not int or type(right) is not int or not (1 <= left < right <= SCENE_COUNT):
                raise ValueError(f"Invalid {label} pair: {item!r}")
            pair = (left, right)
            if pair in parsed:
                raise ValueError(f"Duplicate {label} pair: {pair}")
            parsed.add(pair)
        return parsed

    actual_border = parse_border(border_pairs, "computed border_pairs")
    recorded_border = parse_border(expected_border, "expected border_pairs")
    actual_near = parse_near(near_pairs, "computed near_pairs")
    recorded_near = parse_near(expected_near, "expected near_pairs")

    border_missing = sorted(actual_border.keys() - recorded_border.keys())
    border_extra = sorted(recorded_border.keys() - actual_border.keys())
    near_missing = sorted(actual_near - recorded_near)
    near_extra = sorted(recorded_near - actual_near)
    median_mismatches = [
        (pair, actual_border[pair], recorded_border[pair])
        for pair in sorted(actual_border.keys() & recorded_border.keys())
        if abs(actual_border[pair] - recorded_border[pair]) > MEDIAN_TOLERANCE
    ]
    if border_missing or border_extra or near_missing or near_extra or median_mismatches:
        raise AssertionError(
            "Context graph mismatch: "
            f"border missing={border_missing}, border extra={border_extra}, "
            f"median mismatches={median_mismatches}, "
            f"near missing={near_missing}, near extra={near_extra}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=DEFAULT_AUDIT_DIR,
        help=f"Directory containing near_inputs.npz and near_matches.json (default: {DEFAULT_AUDIT_DIR})",
    )
    parser.add_argument(
        "--expected",
        type=Path,
        default=EXPECTED_GRAPH,
        help=f"Expected context graph JSON (default: {EXPECTED_GRAPH})",
    )
    args = parser.parse_args()

    npz_path = args.audit_dir / "near_inputs.npz"
    matches_path = args.audit_dir / "near_matches.json"
    for path in (npz_path, matches_path, args.expected):
        if not path.is_file():
            raise FileNotFoundError(path)

    records = load_records()
    if len(records) < ROWS_PER_SCENE:
        raise ValueError(f"Expected at least {ROWS_PER_SCENE} scene records, found {len(records)}")
    rows_sha = hashlib.sha256(json.dumps(records).encode("utf-8")).hexdigest()
    with np.load(npz_path) as archive:
        if "rows_sha256" not in archive or "frame" not in archive:
            raise ValueError(f"{npz_path} must contain rows_sha256 and frame arrays")
        stored_rows_sha = str(archive["rows_sha256"].item())
        if stored_rows_sha != rows_sha:
            raise ValueError(
                "near_inputs.npz row signature does not match near_pixel.records(): "
                f"stored={stored_rows_sha}, current={rows_sha}"
            )
        frame = archive["frame"][:ROWS_PER_SCENE].copy()

    near_matches = json.loads(matches_path.read_text(encoding="utf-8-sig"))
    if not isinstance(near_matches, list):
        raise ValueError("near_matches.json must contain a JSON list")

    border_pairs = compute_border_pairs(records, frame)
    near_pairs = compute_near_pairs(records, near_matches)
    validate_expected(args.expected, border_pairs, near_pairs)
    print(
        "Context graph verified: "
        f"{len(border_pairs)} border pairs, {len(near_pairs)} near pairs; "
        f"record signature {rows_sha[:12]}…"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
