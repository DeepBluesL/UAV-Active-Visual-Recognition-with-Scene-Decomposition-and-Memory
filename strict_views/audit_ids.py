"""Independently audit saved scene, fit, and evaluation IDs (never model scores)."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPLIT_PATH = ROOT / "output" / "strict_views" / "split.json"
EDGE_PATH = ROOT / "docs" / "strict_views" / "context_edges.json"
RAW_DIR = ROOT / "dataset" / "multiview_imgs"
RUNS_DIR = ROOT / "output" / "strict_views" / "runs"
N_SCENES, VIEWS = 150, 605
GRID = list(itertools.product(range(-50, 51, 10), range(-50, 51, 10), range(-100, -59, 10)))
GRID_INDEX = {point: index for index, point in enumerate(GRID)}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_visibility(raw_dir: Path) -> np.ndarray:
    """Read only original bbox JSON; order views by their parsed xyz grid key."""
    visible = np.zeros((N_SCENES, VIEWS), dtype=bool)
    expected = set(GRID_INDEX)
    for scene in range(1, N_SCENES + 1):
        path = raw_dir / f"{scene:02d}" / "bboxes.json"
        boxes = read_json(path)
        if len(boxes) != VIEWS:
            raise ValueError(f"{path}: expected {VIEWS} annotations, found {len(boxes)}")
        seen: set[tuple[int, int, int]] = set()
        for filename, box in boxes.items():
            pieces = Path(filename).name.split("_")
            # Filename fields are x_<value>_y_<value>_z_<value>.
            point = (float(pieces[1]), float(pieces[3]), float(pieces[5]))
            if point not in expected or point in seen:
                raise ValueError(f"{path}: invalid or duplicated xyz grid key in {filename!r}")
            seen.add(point)
            view = GRID_INDEX[point]
            valid = len(box) == 4 and box[2] > box[0] and box[3] > box[1]
            visible[scene - 1, view] = valid
        if seen != expected:
            raise ValueError(f"{path}: missing xyz grid keys")
    return visible


def scene_partitions() -> tuple[list[int], list[int]]:
    train, test = [], []
    for scene in range(1, N_SCENES + 1):
        offset = (scene - 1) % 30
        (train if offset < 20 else test).append(scene)
    return train, test


def connected_components(edges: dict[str, Any]) -> list[int]:
    parent = list(range(N_SCENES + 1))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for field in ("border_pairs", "near_pairs"):
        for edge in edges[field]:
            if len(edge) < 2:
                raise ValueError(f"Malformed {field} edge: {edge!r}")
            left, right = edge[:2]
            if type(left) is not int or type(right) is not int or not (1 <= left < right <= N_SCENES):
                raise ValueError(f"Invalid {field} edge: {edge!r}")
            a, b = find(left), find(right)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [find(scene) for scene in range(1, N_SCENES + 1)]


def band_masks(axis: str, fold: int) -> tuple[np.ndarray, np.ndarray]:
    coord_axis = 1 if axis == "y" else 0
    coordinates = np.asarray([point[coord_axis] for point in GRID])
    unique = np.unique(coordinates)
    scored_values = np.array_split(unique, 3)[fold]
    distance = np.abs(coordinates[:, None] - scored_values[None, :]).min(axis=1)
    return distance > 10, distance == 0


def expected_ids(
    axis: str, fold: int, visible: np.ndarray, training_scenes: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    allowed, scored = band_masks(axis, fold)
    source = np.tile(allowed, (5, 1))
    fit = np.isin(np.arange(1, N_SCENES + 1), training_scenes)[:, None] & visible & allowed[None, :]

    if axis == "matched":
        rng = np.random.default_rng(20261210 + fold)
        for row in source:
            count = int(row.sum())
            row[:] = False
            row[rng.choice(VIEWS, count, replace=False)] = True
        for scene in np.asarray(training_scenes) - 1:
            count = int(fit[scene].sum())
            fit[scene] = False
            fit[scene, rng.choice(np.flatnonzero(visible[scene]), count, replace=False)] = True

    test_scenes = np.asarray([scene for scene in range(1, N_SCENES + 1) if (scene - 1) % 30 >= 20])
    evaluation = np.flatnonzero(np.isin(np.arange(N_SCENES) + 1, test_scenes)[:, None] & scored[None, :])
    upstream_evaluation = np.flatnonzero(np.tile(scored, 5)) if axis != "matched" else np.array([], dtype=int)
    return np.flatnonzero(fit), np.flatnonzero(source), evaluation, upstream_evaluation


def id_digest(ids: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def check_ids(actual: np.ndarray, expected: np.ndarray, label: str, run_name: str) -> None:
    if actual.ndim != 1 or not np.issubdtype(actual.dtype, np.integer):
        raise AssertionError(f"{run_name}: {label} must be a one-dimensional integer array")
    if not np.array_equal(actual, expected):
        raise AssertionError(
            f"{run_name}: {label} mismatch (actual count {actual.size}, expected {expected.size}; "
            f"actual SHA {id_digest(actual)}, expected SHA {id_digest(expected)})"
        )


def verify_runs(
    split: dict[str, Any], visible: np.ndarray, edges: dict[str, Any],
    runs_dir: Path, partial: bool,
) -> dict[str, Any]:
    train_scenes, test_scenes = scene_partitions()
    expected_simple = [scene for scene in test_scenes if (scene - 1) % 30 < 25]
    expected_hard = [scene for scene in test_scenes if (scene - 1) % 30 >= 25]
    if split.get("simple") != expected_simple or split.get("hard") != expected_hard:
        raise AssertionError("split.json simple/hard scene lists differ from the fixed scene partition")
    groups = connected_components(edges)
    stored_groups = split.get("component_by_scene")
    if stored_groups != groups:
        raise AssertionError("split.json component_by_scene differs from components reconstructed from context_edges.json")
    test_groups = {groups[scene - 1] for scene in test_scenes}
    expected_training = [scene for scene in train_scenes if groups[scene - 1] not in test_groups]
    expected_quarantine = [scene for scene in train_scenes if groups[scene - 1] in test_groups]
    if split.get("training_scenes") != expected_training or split.get("quarantine") != expected_quarantine:
        raise AssertionError("split.json training_scenes/quarantine do not follow the reconstructed context components")
    if set(expected_training) & set(test_scenes) or set(expected_quarantine) & set(test_scenes):
        raise AssertionError("Scene/test partition overlaps")

    expected_names = []
    seeds = split["seeds"]
    if seeds != {"x": [42, 43, 44], "y": [42], "matched": [42]}:
        raise AssertionError("Expected exactly the five fixed axis/seed combinations")
    for axis, axis_seeds in seeds.items():
        for seed in axis_seeds:
            for fold in range(3):
                expected_names.append((f"{axis}{fold}_{seed}", axis, fold, seed))
    fold_summary = {(item["mode"], item["fold"]): item for item in split["folds"]}
    missing: list[str] = []
    completed: list[dict[str, Any]] = []
    eval_ids_by_repeat: dict[str, list[np.ndarray]] = {}

    for run_name, axis, fold, seed in expected_names:
        npz_path = runs_dir / run_name / "probabilities.npz"
        if not npz_path.is_file():
            missing.append(run_name)
            continue
        expected_fit, expected_up_fit, expected_eval, expected_up_eval = expected_ids(
            axis, fold, visible, expected_training
        )
        with np.load(npz_path, allow_pickle=False) as archive:
            required = {"ids", "fit_ids", "up_fit_ids"}
            if not required.issubset(archive.files):
                raise AssertionError(f"{run_name}: probabilities.npz missing required ID arrays")
            actual_eval = archive["ids"]
            actual_fit = archive["fit_ids"]
            actual_up_fit = archive["up_fit_ids"]
            check_ids(actual_eval, expected_eval, "ids", run_name)
            check_ids(actual_fit, expected_fit, "fit_ids", run_name)
            check_ids(actual_up_fit, expected_up_fit, "up_fit_ids", run_name)
            if axis == "matched":
                if "upstream_ids" in archive.files:
                    raise AssertionError(f"{run_name}: matched run should not save upstream_ids")
            else:
                if "upstream_ids" not in archive.files:
                    raise AssertionError(f"{run_name}: missing upstream_ids")
                check_ids(archive["upstream_ids"], expected_up_eval, "upstream_ids", run_name)

        if np.intersect1d(actual_fit, actual_eval).size:
            raise AssertionError(f"{run_name}: fit/evaluation row ID overlap")
        fit_scene_ids = np.unique(actual_fit // VIEWS + 1)
        if not set(fit_scene_ids).issubset(expected_training):
            raise AssertionError(f"{run_name}: fit_ids include a test or quarantined scene")
        if set(groups[scene - 1] for scene in fit_scene_ids) & test_groups:
            raise AssertionError(f"{run_name}: fit scene component overlaps a test component")
        eval_scene_ids = np.unique(actual_eval // VIEWS + 1)
        if not set(eval_scene_ids).issubset(test_scenes):
            raise AssertionError(f"{run_name}: evaluation IDs include a non-test scene")

        summary = fold_summary.get((axis, fold))
        if summary is None:
            raise AssertionError(f"split.json lacks fold summary for {axis}{fold}")
        fit_by_scene = np.bincount(actual_fit // VIEWS, minlength=N_SCENES).tolist()
        checks = {
            "training_crops": len(actual_up_fit),
            "training_scene_frames": len(actual_fit),
            "views_per_test_scene": len(actual_eval) // len(test_scenes),
            "n_fit_by_scene": fit_by_scene,
            "fit_ids_sha256": id_digest(actual_fit),
            "upstream_ids_sha256": id_digest(actual_up_fit),
            "test_ids_sha256": id_digest(np.flatnonzero(band_masks(axis, fold)[1])),
        }
        for field, value in checks.items():
            if summary.get(field) != value:
                raise AssertionError(f"{run_name}: split summary {field} mismatch")
        eval_ids_by_repeat.setdefault(f"{axis}_{seed}", []).append(actual_eval)
        completed.append({"run": run_name, "fit_count": len(actual_fit), "up_fit_count": len(actual_up_fit), "evaluation_count": len(actual_eval)})

    if missing and not partial:
        raise FileNotFoundError(f"Missing fit outputs for {len(missing)} runs: {', '.join(missing)}; use --partial to audit available runs")

    covered = []
    for repeat, folds in eval_ids_by_repeat.items():
        if len(folds) != 3:
            continue
        joined = np.concatenate(folds)
        expected_rows = np.concatenate([
            np.arange((scene - 1) * VIEWS, scene * VIEWS, dtype=np.int64) for scene in test_scenes
        ])
        if len(np.unique(joined)) != len(joined) or not np.array_equal(np.sort(joined), expected_rows):
            raise AssertionError(f"{repeat}: expected 605 views per test scene exactly once")
        covered.append(repeat)

    return {"completed": completed, "missing": missing, "expected_run_count": len(expected_names),
            "complete_repeats": covered}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--edges", type=Path, default=EDGE_PATH)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--partial", action="store_true", help="Allow expected run files to be missing")
    parser.add_argument("--out", type=Path, help="Optional path for a JSON audit summary")
    args = parser.parse_args()

    split = read_json(args.split)
    edges = read_json(args.edges)
    visible = source_visibility(args.raw_dir)
    result = verify_runs(split, visible, edges, args.runs_dir, args.partial)
    # A source-coverage check: original annotations provide exactly 605 grid
    # positions per scene, including empty boxes.
    if visible.shape != (N_SCENES, VIEWS):
        raise AssertionError("Original annotation coverage is not 150 x 605")
    result["raw_scenes"] = N_SCENES
    result["views_per_scene"] = VIEWS
    result["partial"] = args.partial
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(f"ID audit passed: {len(result['completed'])}/{result['expected_run_count']} runs checked; no scores read.")
    if result["missing"]:
        print(f"Missing runs (partial mode): {', '.join(result['missing'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
