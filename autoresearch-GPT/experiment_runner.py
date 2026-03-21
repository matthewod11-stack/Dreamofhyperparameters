from __future__ import annotations

import csv
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "train.py"
CSV_PATH = ROOT / "experiments.csv"
STATUS_PATH = ROOT / "STATUS.md"
PROGRAM_PATH = ROOT / "program.md"
LOG_DIR = ROOT / "experiment_logs"

TARGET_EXPERIMENT_NUMBER = 163
MAX_SEQ_LEN = 2048
TIME_BUDGET_SECONDS = 300
RUN_TIMEOUT_SECONDS = TIME_BUDGET_SECONDS + 3600

TRACKED_KEYS = [
    "ASPECT_RATIO",
    "HEAD_DIM",
    "WINDOW_PATTERN",
    "TOTAL_BATCH_SIZE",
    "EMBEDDING_LR",
    "UNEMBEDDING_LR",
    "MATRIX_LR",
    "SCALAR_LR",
    "WEIGHT_DECAY",
    "ADAM_BETAS",
    "WARMUP_RATIO",
    "WARMDOWN_RATIO",
    "FINAL_LR_FRAC",
    "DEPTH",
    "DEVICE_BATCH_SIZE",
]

BASELINE_DEFAULTS: dict[str, Any] = {
    "ASPECT_RATIO": 64,
    "HEAD_DIM": 128,
    "WINDOW_PATTERN": "L",
    "TOTAL_BATCH_SIZE": 2**16,
    "EMBEDDING_LR": 0.6,
    "UNEMBEDDING_LR": 0.004,
    "MATRIX_LR": 0.04,
    "SCALAR_LR": 0.5,
    "WEIGHT_DECAY": 0.2,
    "ADAM_BETAS": (0.8, 0.95),
    "WARMUP_RATIO": 0.0,
    "WARMDOWN_RATIO": 0.5,
    "FINAL_LR_FRAC": 0.0,
    "DEPTH": 4,
    "DEVICE_BATCH_SIZE": 16,
}


@dataclass(frozen=True)
class SearchSpace:
    key: str
    category: str
    values: tuple[Any, ...]
    priority: str


SEARCH_SPACES: tuple[SearchSpace, ...] = (
    SearchSpace(
        key="MATRIX_LR",
        category="hyperparameter",
        values=(
            0.01, 0.011, 0.013, 0.015, 0.017, 0.02, 0.022, 0.025, 0.03, 0.035,
            0.045, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.14, 0.16,
            0.18, 0.2, 0.22, 0.24, 0.28, 0.32, 0.4,
        ),
        priority="LR sweep",
    ),
    SearchSpace(
        key="TOTAL_BATCH_SIZE",
        category="hyperparameter",
        values=(
            32768, 98304, 131072, 163840, 196608, 229376, 262144, 294912,
            327680, 393216, 425984, 458752, 524288,
        ),
        priority="batch size",
    ),
    SearchSpace(
        key="ASPECT_RATIO",
        category="hyperparameter",
        values=(16, 80, 112, 144, 176, 208, 240, 272, 304, 336, 368, 400),
        priority="wider depth=4 models",
    ),
    SearchSpace(
        key="WARMUP_RATIO",
        category="schedule",
        values=(0.01, 0.02, 0.03, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5),
        priority="schedule warmup",
    ),
    SearchSpace(
        key="WARMDOWN_RATIO",
        category="schedule",
        values=(0.15, 0.2, 0.25, 0.3, 0.33, 0.4, 0.45, 0.55, 0.6, 0.67, 0.7, 0.75, 0.8, 0.9, 1.0),
        priority="schedule cooldown",
    ),
    SearchSpace(
        key="FINAL_LR_FRAC",
        category="schedule",
        values=(0.01, 0.02, 0.03, 0.05, 0.07, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8),
        priority="schedule floor",
    ),
    SearchSpace(
        key="EMBEDDING_LR",
        category="optimizer",
        values=(0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0),
        priority="embedding LR",
    ),
    SearchSpace(
        key="UNEMBEDDING_LR",
        category="optimizer",
        values=(0.001, 0.002, 0.003, 0.006, 0.008, 0.01, 0.012, 0.016, 0.02, 0.03, 0.04, 0.06),
        priority="unembedding LR",
    ),
    SearchSpace(
        key="SCALAR_LR",
        category="optimizer",
        values=(0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.75, 0.8, 1.0, 1.2, 1.5, 2.0),
        priority="scalar LR",
    ),
    SearchSpace(
        key="WEIGHT_DECAY",
        category="optimizer",
        values=(0.0, 0.05, 0.1, 0.15, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0),
        priority="weight decay",
    ),
    SearchSpace(
        key="ADAM_BETAS",
        category="optimizer",
        values=(
            (0.7, 0.9),
            (0.7, 0.95),
            (0.75, 0.95),
            (0.8, 0.9),
            (0.8, 0.99),
            (0.85, 0.9),
            (0.85, 0.95),
            (0.85, 0.99),
            (0.9, 0.9),
            (0.9, 0.95),
            (0.9, 0.99),
            (0.95, 0.95),
            (0.95, 0.99),
        ),
        priority="Adam betas",
    ),
    SearchSpace(
        key="DEVICE_BATCH_SIZE",
        category="hyperparameter",
        values=(1, 2, 4, 8, 32),
        priority="microbatch",
    ),
    SearchSpace(
        key="HEAD_DIM",
        category="architecture",
        values=(64, 96, 160, 192, 256, 320, 384, 512),
        priority="attention heads",
    ),
    SearchSpace(
        key="WINDOW_PATTERN",
        category="architecture",
        values=("S", "SL", "LS", "SSL", "SLLL", "LLSL", "LSSL"),
        priority="window pattern",
    ),
    SearchSpace(
        key="DEPTH",
        category="architecture",
        values=(5, 3, 6, 2, 7, 1, 8, 9),
        priority="depth",
    ),
)


def now_ts() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def format_value(value: Any) -> str:
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, tuple):
        inner = ", ".join(format_value(item) for item in value)
        if len(value) == 1:
            inner += ","
        return f"({inner})"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def normalize_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def parse_value(raw: str) -> Any:
    raw = raw.strip()
    if raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1]
    if raw.startswith("(") and raw.endswith(")"):
        parts = [part.strip() for part in raw[1:-1].split(",") if part.strip()]
        return tuple(float(part) for part in parts)
    if raw in {"True", "False"}:
        return raw == "True"
    if "." in raw or "e" in raw.lower():
        return float(raw)
    if any(op in raw for op in ("**", "+", "-", "*", "/", "(", ")")):
        return eval(raw, {"__builtins__": {}}, {})
    return int(raw)


def read_train_params(train_text: str) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for key in TRACKED_KEYS:
        match = re.search(rf"^{key}\s*=\s*(.+?)(?:\s+#.*)?$", train_text, flags=re.MULTILINE)
        if not match:
            raise RuntimeError(f"Could not find assignment for {key} in train.py")
        params[key] = parse_value(match.group(1))
    return params


def render_train_text(train_text: str, key: str, value: Any) -> str:
    rendered_value = format_value(value)
    pattern = re.compile(rf"^({key}\s*=\s*)(.+?)(\s+#.*)?$", flags=re.MULTILINE)
    match = pattern.search(train_text)
    if not match:
        raise RuntimeError(f"Could not patch {key} in train.py")
    return pattern.sub(lambda m: f"{m.group(1)}{rendered_value}{m.group(3) or ''}", train_text, count=1)


def render_train_text_with_params(train_text: str, params: dict[str, Any]) -> str:
    for key in TRACKED_KEYS:
        train_text = render_train_text(train_text, key, params[key])
    return train_text


def atomic_write(path: Path, contents: str) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(contents)
    tmp_path.replace(path)


def config_signature(params: dict[str, Any]) -> str:
    bits = []
    for key in TRACKED_KEYS:
        value = params[key]
        if isinstance(value, tuple):
            rendered = "_".join(f"{item:g}" for item in value)
        elif isinstance(value, float):
            rendered = f"{value:g}"
        else:
            rendered = str(value)
        bits.append(f"{key}={rendered}")
    return "|".join(bits)


def extract_sig_from_notes(notes: str | None) -> str | None:
    if not notes:
        return None
    match = re.search(r"sig=([^;]+)", notes)
    return match.group(1) if match else None


def params_from_signature(signature: str) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for item in signature.split("|"):
        key, raw_value = item.split("=", 1)
        default_value = BASELINE_DEFAULTS[key]
        if isinstance(default_value, tuple):
            params[key] = tuple(float(part) for part in raw_value.split("_"))
        elif isinstance(default_value, str):
            params[key] = raw_value
        elif isinstance(default_value, float):
            params[key] = float(raw_value)
        else:
            params[key] = int(raw_value)
    return params


def load_rows() -> list[dict[str, str]]:
    if not CSV_PATH.exists():
        raise RuntimeError("experiments.csv is missing")
    with CSV_PATH.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_seen_signatures(rows: list[dict[str, str]]) -> set[str]:
    seen: set[str] = set()
    baseline_sig = config_signature(BASELINE_DEFAULTS)
    for row in rows:
        sig = extract_sig_from_notes(row.get("notes"))
        if sig:
            seen.add(sig)
            continue
        if row.get("experiment_number") == "1":
            seen.add(baseline_sig)
    return seen


def best_params_from_rows(rows: list[dict[str, str]]) -> dict[str, Any]:
    valid_rows = [row for row in rows if float(row["val_bpb"]) >= 0]
    if not valid_rows:
        return dict(BASELINE_DEFAULTS)
    best_row = min(valid_rows, key=lambda row: (float(row["val_bpb"]), int(row["experiment_number"])))
    signature = extract_sig_from_notes(best_row.get("notes"))
    if signature:
        return params_from_signature(signature)
    return dict(BASELINE_DEFAULTS)


def search_space_for_key(key: str) -> SearchSpace:
    for space in SEARCH_SPACES:
        if space.key == key:
            return space
    raise RuntimeError(f"No search space found for key {key}")


def compute_model_shape(params: dict[str, Any]) -> tuple[int, int]:
    base_dim = params["DEPTH"] * params["ASPECT_RATIO"]
    head_dim = params["HEAD_DIM"]
    model_dim = math.ceil(base_dim / head_dim) * head_dim
    num_heads = model_dim // head_dim
    return model_dim, num_heads


def validate_candidate(params: dict[str, Any]) -> tuple[bool, str | None]:
    if params["DEPTH"] < 1:
        return False, "depth must be positive"
    if params["HEAD_DIM"] < 1:
        return False, "head_dim must be positive"
    if params["TOTAL_BATCH_SIZE"] < 1:
        return False, "total_batch_size must be positive"
    if params["DEVICE_BATCH_SIZE"] < 1:
        return False, "device_batch_size must be positive"
    tokens_per_fwdbwd = params["DEVICE_BATCH_SIZE"] * MAX_SEQ_LEN
    if params["TOTAL_BATCH_SIZE"] % tokens_per_fwdbwd != 0:
        return False, "total_batch_size must divide by device_batch_size * seq_len"
    if not 0.0 <= params["WARMUP_RATIO"] <= 1.0:
        return False, "warmup_ratio must be in [0, 1]"
    if not 0.0 < params["WARMDOWN_RATIO"] <= 1.0:
        return False, "warmdown_ratio must be in (0, 1]"
    if not 0.0 <= params["FINAL_LR_FRAC"] <= 1.0:
        return False, "final_lr_frac must be in [0, 1]"
    if not all(char in "SL" for char in params["WINDOW_PATTERN"]):
        return False, "window_pattern must only contain S/L"
    model_dim, num_heads = compute_model_shape(params)
    if num_heads < 1:
        return False, "num_heads must be positive"
    if model_dim % params["HEAD_DIM"] != 0:
        return False, "model_dim must be divisible by head_dim"
    return True, None


def change_description(key: str, old_value: Any, new_value: Any, params: dict[str, Any]) -> str:
    if key == "ASPECT_RATIO":
        dim, _ = compute_model_shape(params)
        return f"Set ASPECT_RATIO from {old_value} to {new_value} (model dim {dim})."
    return f"Set {key} from {format_value(old_value)} to {format_value(new_value)}."


def one_line_hypothesis(key: str, old_value: Any, new_value: Any, params: dict[str, Any]) -> str:
    if key == "MATRIX_LR":
        if new_value < old_value:
            return f"Lower Muon LR to {new_value:g} should stabilize updates and improve val_bpb."
        return f"Higher Muon LR to {new_value:g} should reach a better loss in the 5 minute budget."
    if key == "TOTAL_BATCH_SIZE":
        if new_value < old_value:
            return f"Lower total batch size to {new_value} should trade noise for more optimizer steps."
        return f"Higher total batch size to {new_value} should stabilize training enough to help val_bpb."
    if key == "ASPECT_RATIO":
        dim, _ = compute_model_shape(params)
        return f"Widening the model to dim={dim} at depth={params['DEPTH']} should improve capacity."
    if key == "WARMUP_RATIO":
        return f"Warmup ratio {new_value:g} should reduce early instability without wasting much budget."
    if key == "WARMDOWN_RATIO":
        return f"Warmdown ratio {new_value:g} should better match the fixed time budget."
    if key == "FINAL_LR_FRAC":
        return f"Ending at {new_value:g} of the initial LR should improve late-stage optimization."
    if key == "EMBEDDING_LR":
        return f"Embedding LR {new_value:g} should better calibrate token and value embeddings."
    if key == "UNEMBEDDING_LR":
        return f"Unembedding LR {new_value:g} should improve logit calibration."
    if key == "SCALAR_LR":
        return f"Scalar LR {new_value:g} should tune residual mixing more effectively."
    if key == "WEIGHT_DECAY":
        return f"Weight decay {new_value:g} should improve regularization under the fixed budget."
    if key == "ADAM_BETAS":
        beta1, beta2 = new_value
        return f"Adam betas ({beta1:g}, {beta2:g}) should improve optimizer stability."
    if key == "DEVICE_BATCH_SIZE":
        if new_value < old_value:
            return f"Smaller device batch size {new_value} should reduce MPS pressure at the same total batch."
        return f"Larger device batch size {new_value} should cut accumulation overhead."
    if key == "HEAD_DIM":
        _, num_heads = compute_model_shape(params)
        return f"Head dim {new_value} with {num_heads} heads should change attention efficiency."
    if key == "WINDOW_PATTERN":
        return f"Window pattern {new_value} should improve the speed/quality tradeoff in 5 minutes."
    if key == "DEPTH":
        return f"Depth {new_value} should shift the capacity/throughput balance favorably."
    return f"Changing {key} to {format_value(new_value)} should improve val_bpb."


def summarize_priorities(current_params: dict[str, Any], seen_signatures: set[str]) -> list[str]:
    priorities: list[str] = []
    for space in SEARCH_SPACES:
        for value in space.values:
            if value == current_params[space.key]:
                continue
            candidate = dict(current_params)
            candidate[space.key] = value
            is_valid, _ = validate_candidate(candidate)
            if not is_valid:
                continue
            if config_signature(candidate) in seen_signatures:
                continue
            priorities.append(space.priority)
            break
        if len(priorities) == 3:
            break
    while len(priorities) < 3:
        priorities.append("monitor new best and continue the remaining sweep")
    return priorities


def append_row(row: dict[str, Any]) -> None:
    fieldnames = [
        "timestamp",
        "experiment_number",
        "hypothesis",
        "change_description",
        "change_category",
        "depth",
        "dim",
        "num_heads",
        "learning_rate",
        "batch_size",
        "aspect_ratio",
        "warmup_steps",
        "val_bpb",
        "steps_completed",
        "kept_or_reverted",
        "experiments_since_last_improvement",
        "notes",
    ]
    with CSV_PATH.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writerow(row)


def update_status(rows: list[dict[str, str]]) -> None:
    valid_rows = [row for row in rows if float(row["val_bpb"]) >= 0]
    if valid_rows:
        best_row = min(valid_rows, key=lambda row: float(row["val_bpb"]))
        best_val = float(best_row["val_bpb"])
    else:
        best_val = float("inf")
    best_params = best_params_from_rows(rows)
    dim, num_heads = compute_model_shape(best_params)
    priorities = summarize_priorities(best_params, load_seen_signatures(rows))
    lines = [
        "# Current Status",
        f"- Best val_bpb: {best_val:.4f}" if math.isfinite(best_val) else "- Best val_bpb: n/a",
        (
            "- Best config: "
            f"depth={best_params['DEPTH']}, dim={dim}, num_heads={num_heads}, "
            f"matrix_lr={best_params['MATRIX_LR']:g}, total_batch={best_params['TOTAL_BATCH_SIZE']}, "
            f"aspect_ratio={best_params['ASPECT_RATIO']}, head_dim={best_params['HEAD_DIM']}, "
            f"window={best_params['WINDOW_PATTERN']}"
        ),
        f"- Experiments completed: {len(rows)}",
        f"- Top 3 priorities: {priorities[0]}, {priorities[1]}, {priorities[2]}",
    ]
    atomic_write(STATUS_PATH, "\n".join(lines) + "\n")


def parse_run_metrics(output: str) -> tuple[float, int]:
    val_match = re.search(r"val_bpb:\s+(-?\d+(?:\.\d+)?)", output)
    val_bpb = float(val_match.group(1)) if val_match else -1.0
    steps_match = re.search(r"num_steps:\s+(\d+)", output)
    if steps_match:
        return val_bpb, int(steps_match.group(1))
    step_matches = re.findall(r"step\s+(\d+)", output)
    return val_bpb, (int(step_matches[-1]) + 1) if step_matches else 0


def propose_next_experiment(current_params: dict[str, Any], seen_signatures: set[str]) -> tuple[SearchSpace, Any, dict[str, Any]]:
    for space in SEARCH_SPACES:
        for value in space.values:
            if value == current_params[space.key]:
                continue
            candidate = dict(current_params)
            candidate[space.key] = value
            is_valid, _ = validate_candidate(candidate)
            if not is_valid:
                continue
            candidate_sig = config_signature(candidate)
            if candidate_sig in seen_signatures:
                continue
            return space, value, candidate
    raise RuntimeError("No unseen candidate configurations remain before reaching the target")


def run_training(log_path: Path) -> tuple[int, str]:
    command = ["uv", "run", "train.py"]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=RUN_TIMEOUT_SECONDS,
    )
    combined_output = completed.stdout
    if completed.stderr:
        combined_output = f"{combined_output}\n[stderr]\n{completed.stderr}"
    atomic_write(log_path, combined_output)
    return completed.returncode, combined_output


def short_failure(output: str, returncode: int) -> str:
    compact = " ".join(output.split())
    if compact:
        compact = compact[:180]
        return f"returncode={returncode}; {compact}"
    return f"returncode={returncode}; no output captured"


def experiments_since_last_improvement(rows: list[dict[str, str]]) -> int:
    count = 0
    for row in reversed(rows):
        if row["kept_or_reverted"] == "kept" and float(row["val_bpb"]) >= 0:
            break
        count += 1
    return count


def recover_interrupted_experiment(
    rows: list[dict[str, str]],
    current_train_text: str,
    current_params: dict[str, Any],
    best_params: dict[str, Any],
) -> tuple[list[dict[str, str]], str]:
    best_train_text = render_train_text_with_params(current_train_text, best_params)
    current_sig = config_signature(current_params)
    best_sig = config_signature(best_params)
    if current_sig == best_sig:
        if current_train_text != best_train_text:
            atomic_write(TRAIN_PATH, best_train_text)
        return rows, best_train_text

    seen_signatures = load_seen_signatures(rows)
    if current_sig in seen_signatures:
        atomic_write(TRAIN_PATH, best_train_text)
        return rows, best_train_text

    diff_keys = [key for key in TRACKED_KEYS if current_params[key] != best_params[key]]
    if len(diff_keys) != 1:
        atomic_write(TRAIN_PATH, best_train_text)
        raise RuntimeError(
            "Found unlogged train.py state with multiple changed hyperparameters; "
            "restored best config but cannot safely recover the missing experiment"
        )

    key = diff_keys[0]
    space = search_space_for_key(key)
    experiment_number = max(int(row["experiment_number"]) for row in rows) + 1
    description = change_description(key, best_params[key], current_params[key], current_params)
    hypothesis = one_line_hypothesis(key, best_params[key], current_params[key], current_params)
    dim, num_heads = compute_model_shape(current_params)
    log_path = LOG_DIR / f"exp_{experiment_number:04d}.log"
    log_contents = (
        "Recovered interrupted experiment after runner crash.\n"
        f"experiment_number={experiment_number}\n"
        f"candidate_signature={current_sig}\n"
        "original stdout/stderr was not preserved; previous runner timed out or crashed before logging.\n"
    )
    atomic_write(log_path, log_contents)
    notes = (
        f"sig={current_sig}; head_dim={current_params['HEAD_DIM']}; "
        f"window={current_params['WINDOW_PATTERN']}; device_batch_size={current_params['DEVICE_BATCH_SIZE']}; "
        f"embedding_lr={current_params['EMBEDDING_LR']:g}; unembedding_lr={current_params['UNEMBEDDING_LR']:g}; "
        f"scalar_lr={current_params['SCALAR_LR']:g}; weight_decay={current_params['WEIGHT_DECAY']:g}; "
        f"adam_betas={current_params['ADAM_BETAS'][0]:g}_{current_params['ADAM_BETAS'][1]:g}; "
        "recovered interrupted run after timeout/crash before CSV logging"
    )
    row = {
        "timestamp": now_ts(),
        "experiment_number": experiment_number,
        "hypothesis": hypothesis,
        "change_description": description,
        "change_category": space.category,
        "depth": current_params["DEPTH"],
        "dim": dim,
        "num_heads": num_heads,
        "learning_rate": f"{current_params['MATRIX_LR']:g}",
        "batch_size": current_params["TOTAL_BATCH_SIZE"],
        "aspect_ratio": current_params["ASPECT_RATIO"],
        "warmup_steps": 0,
        "val_bpb": "-1",
        "steps_completed": 0,
        "kept_or_reverted": "reverted",
        "experiments_since_last_improvement": experiments_since_last_improvement(rows) + 1,
        "notes": notes,
    }
    append_row(row)
    atomic_write(TRAIN_PATH, best_train_text)
    rows = load_rows()
    update_status(rows)
    return rows, best_train_text


def main() -> int:
    if not PROGRAM_PATH.exists():
        raise RuntimeError("program.md is missing")
    LOG_DIR.mkdir(exist_ok=True)

    while True:
        PROGRAM_PATH.read_text()
        STATUS_PATH.read_text()
        rows = load_rows()
        if not rows:
            raise RuntimeError("experiments.csv has no data rows")
        current_train_text = TRAIN_PATH.read_text()
        current_params = read_train_params(current_train_text)
        best_params = best_params_from_rows(rows)
        rows, best_train_text = recover_interrupted_experiment(rows, current_train_text, current_params, best_params)
        last_experiment_number = max(int(row["experiment_number"]) for row in rows)
        if last_experiment_number >= TARGET_EXPERIMENT_NUMBER:
            break

        best_params = best_params_from_rows(rows)
        best_train_text = render_train_text_with_params(best_train_text, best_params)
        if TRAIN_PATH.read_text() != best_train_text:
            atomic_write(TRAIN_PATH, best_train_text)
        current_params = dict(best_params)
        seen_signatures = load_seen_signatures(rows)
        best_val_bpb = min(float(row["val_bpb"]) for row in rows if float(row["val_bpb"]) >= 0)

        space, new_value, candidate_params = propose_next_experiment(current_params, seen_signatures)
        old_value = current_params[space.key]
        hypothesis = one_line_hypothesis(space.key, old_value, new_value, candidate_params)
        description = change_description(space.key, old_value, new_value, candidate_params)
        candidate_text = render_train_text(best_train_text, space.key, new_value)
        atomic_write(TRAIN_PATH, candidate_text)

        experiment_number = last_experiment_number + 1
        log_path = LOG_DIR / f"exp_{experiment_number:04d}.log"
        print(f"[{now_ts()}] exp {experiment_number}: {description}")
        sys.stdout.flush()

        kept_or_reverted = "reverted"
        returncode = -1
        output = ""
        try:
            returncode, output = run_training(log_path)
        except subprocess.TimeoutExpired as exc:
            output = normalize_output(exc.stdout) + "\n[stderr]\n" + normalize_output(exc.stderr)
            atomic_write(log_path, output)
            returncode = 124

        val_bpb, steps_completed = parse_run_metrics(output)
        improved = returncode == 0 and val_bpb >= 0 and val_bpb < best_val_bpb
        dim, num_heads = compute_model_shape(candidate_params)
        warmup_steps = int(round(steps_completed * candidate_params["WARMUP_RATIO"]))
        candidate_sig = config_signature(candidate_params)

        if improved:
            kept_or_reverted = "kept"
            best_train_text = candidate_text
            best_val_bpb = val_bpb
            notes = (
                f"sig={candidate_sig}; head_dim={candidate_params['HEAD_DIM']}; "
                f"window={candidate_params['WINDOW_PATTERN']}; device_batch_size={candidate_params['DEVICE_BATCH_SIZE']}; "
                f"embedding_lr={candidate_params['EMBEDDING_LR']:g}; unembedding_lr={candidate_params['UNEMBEDDING_LR']:g}; "
                f"scalar_lr={candidate_params['SCALAR_LR']:g}; weight_decay={candidate_params['WEIGHT_DECAY']:g}; "
                f"adam_betas={candidate_params['ADAM_BETAS'][0]:g}_{candidate_params['ADAM_BETAS'][1]:g}; improved"
            )
        else:
            atomic_write(TRAIN_PATH, best_train_text)
            notes = (
                f"sig={candidate_sig}; head_dim={candidate_params['HEAD_DIM']}; "
                f"window={candidate_params['WINDOW_PATTERN']}; device_batch_size={candidate_params['DEVICE_BATCH_SIZE']}; "
                f"embedding_lr={candidate_params['EMBEDDING_LR']:g}; unembedding_lr={candidate_params['UNEMBEDDING_LR']:g}; "
                f"scalar_lr={candidate_params['SCALAR_LR']:g}; weight_decay={candidate_params['WEIGHT_DECAY']:g}; "
                f"adam_betas={candidate_params['ADAM_BETAS'][0]:g}_{candidate_params['ADAM_BETAS'][1]:g}; "
                f"{short_failure(output, returncode) if returncode != 0 or val_bpb < 0 else 'no improvement'}"
            )

        prior_rows = load_rows()
        since_improvement = 0 if improved else experiments_since_last_improvement(prior_rows) + 1
        row = {
            "timestamp": now_ts(),
            "experiment_number": experiment_number,
            "hypothesis": hypothesis,
            "change_description": description,
            "change_category": space.category,
            "depth": candidate_params["DEPTH"],
            "dim": dim,
            "num_heads": num_heads,
            "learning_rate": f"{candidate_params['MATRIX_LR']:g}",
            "batch_size": candidate_params["TOTAL_BATCH_SIZE"],
            "aspect_ratio": candidate_params["ASPECT_RATIO"],
            "warmup_steps": warmup_steps,
            "val_bpb": f"{val_bpb:.6f}" if val_bpb >= 0 else "-1",
            "steps_completed": steps_completed,
            "kept_or_reverted": kept_or_reverted,
            "experiments_since_last_improvement": since_improvement,
            "notes": notes,
        }
        append_row(row)

        rows = load_rows()
        update_status(rows)
        print(
            f"[{now_ts()}] exp {experiment_number} finished: val_bpb={row['val_bpb']} "
            f"steps={steps_completed} {kept_or_reverted}"
        )
        sys.stdout.flush()

    update_status(load_rows())
    print(f"[{now_ts()}] reached experiment {TARGET_EXPERIMENT_NUMBER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
