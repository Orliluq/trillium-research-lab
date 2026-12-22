"""Run a compact FP32 vs BF16 Transformer benchmark on a JAX device.

This script does not provision cloud resources. It must be run only after
connecting to a TPU VM and confirming that jax.devices() reports a TPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.model import TinyTransformer


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def make_dataset(n_samples: int, seq_len: int, vocab_size: int, seed: int):
    """Balanced synthetic sequence task: class 1 contains a marker token (2)."""
    rng = np.random.default_rng(seed)
    x = rng.integers(3, vocab_size, size=(n_samples, seq_len), dtype=np.int32)
    y = np.arange(n_samples, dtype=np.int32) % 2
    rng.shuffle(y)
    positive_rows = np.flatnonzero(y == 1)
    marker_positions = rng.integers(0, seq_len, size=len(positive_rows))
    x[positive_rows, marker_positions] = 2
    order = rng.permutation(n_samples)
    return x[order], y[order]


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def evaluate(model, params, x_test, y_test, batch_size=64):
    predict = jax.jit(lambda p, x: model.apply({"params": p}, x))
    logits_list = []
    for start in range(0, len(x_test), batch_size):
        xb = jax.device_put(x_test[start : start + batch_size])
        logits = predict(params, xb)
        logits.block_until_ready()
        logits_list.append(np.asarray(logits))
    logits = np.concatenate(logits_list, axis=0)
    predictions = np.argmax(logits, axis=1)
    return binary_metrics(y_test, predictions)


def run_one_precision(
    label: str,
    compute_dtype,
    x_train,
    y_train,
    x_test,
    y_test,
    batch_size: int,
    warmup_steps: int,
    measured_steps: int,
    seed: int,
):
    model = TinyTransformer(compute_dtype=compute_dtype)
    init_x = jnp.ones((batch_size, model.seq_len), dtype=jnp.int32)
    params = model.init(jax.random.PRNGKey(seed), init_x)["params"]
    optimizer = optax.adamw(learning_rate=2e-3, weight_decay=1e-4)
    opt_state = optimizer.init(params)

    def train_step(p, state, xb, yb):
        def loss_fn(current_params):
            logits = model.apply({"params": current_params}, xb)
            loss = optax.softmax_cross_entropy_with_integer_labels(logits, yb).mean()
            return loss

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, new_state = optimizer.update(grads, state, p)
        new_params = optax.apply_updates(p, updates)
        return new_params, new_state, loss

    compiled_train_step = jax.jit(train_step)
    rng = np.random.default_rng(seed + 100)

    # Warmup includes XLA compilation; it is reported separately, not hidden.
    compile_start = time.perf_counter()
    for _ in range(warmup_steps):
        indices = rng.integers(0, len(x_train), size=batch_size)
        xb = jax.device_put(x_train[indices])
        yb = jax.device_put(y_train[indices])
        params, opt_state, loss = compiled_train_step(params, opt_state, xb, yb)
        loss.block_until_ready()
    warmup_seconds = time.perf_counter() - compile_start

    step_start = time.perf_counter()
    last_loss = None
    for _ in range(measured_steps):
        indices = rng.integers(0, len(x_train), size=batch_size)
        xb = jax.device_put(x_train[indices])
        yb = jax.device_put(y_train[indices])
        params, opt_state, last_loss = compiled_train_step(params, opt_state, xb, yb)
    last_loss.block_until_ready()
    elapsed = time.perf_counter() - step_start

    metrics = evaluate(model, params, x_test, y_test)
    param_count = int(sum(np.prod(np.shape(value)) for value in jax.tree_util.tree_leaves(params)))
    return {
        "compute_precision": label,
        "batch_size": batch_size,
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "warmup_and_compile_seconds": warmup_seconds,
        "measured_training_seconds": elapsed,
        "seconds_per_step": elapsed / measured_steps,
        "samples_per_second": (batch_size * measured_steps) / elapsed,
        "last_training_loss": float(last_loss),
        "parameter_count": param_count,
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--train-samples", type=int, default=2048)
    parser.add_argument("--test-samples", type=int, default=512)
    parser.add_argument("--allow-non-tpu", action="store_true")
    args = parser.parse_args()

    devices = jax.devices()
    backend = jax.default_backend()
    device_report = [str(device) for device in devices]
    print(f"JAX version: {jax.__version__}")
    print(f"Flax version: {flax.__version__}")
    print(f"Backend: {backend}")
    print(f"Devices: {device_report}")

    if backend != "tpu" and not args.allow_non_tpu:
        raise SystemExit(
            "STOP: JAX did not select a TPU backend. No benchmark was run. "
            "Use --allow-non-tpu only for a deliberate CPU/GPU control run."
        )

    seq_len, vocab_size = 64, 128
    x_train, y_train = make_dataset(args.train_samples, seq_len, vocab_size, seed=2026)
    x_test, y_test = make_dataset(args.test_samples, seq_len, vocab_size, seed=2027)

    run_timestamp = datetime.now(timezone.utc).isoformat()
    records = []
    for label, dtype in (("fp32", jnp.float32), ("bf16", jnp.bfloat16)):
        print(f"\n=== Running {label.upper()} ===", flush=True)
        result = run_one_precision(
            label,
            dtype,
            x_train,
            y_train,
            x_test,
            y_test,
            args.batch_size,
            args.warmup_steps,
            args.steps,
            seed=42,
        )
        result["timestamp_utc"] = run_timestamp
        result["backend"] = backend
        result["device_count"] = len(devices)
        records.append(result)
        print(json.dumps(result, indent=2), flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    environment = {
        "timestamp_utc": run_timestamp,
        "project_hint": os.environ.get("GOOGLE_CLOUD_PROJECT", "not-set"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "jax": jax.__version__,
        "flax": flax.__version__,
        "optax": optax.__version__,
        "backend": backend,
        "devices": device_report,
        "arguments": vars(args),
        "dataset": {
            "type": "synthetic_marker_detection",
            "train_samples": args.train_samples,
            "test_samples": args.test_samples,
            "sequence_length": seq_len,
            "vocabulary_size": vocab_size,
            "seed_train": 2026,
            "seed_test": 2027,
        },
    }
    (RESULTS_DIR / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {RESULTS_DIR / 'environment.json'}")


if __name__ == "__main__":
    main()
