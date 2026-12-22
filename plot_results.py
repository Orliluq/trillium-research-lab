"""Create simple, separate benchmark plots from results/benchmark_results.csv."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "results" / "full_benchmark" / "benchmark_results_reconstructed.csv"
PLOT_DIR = ROOT / "results" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

with CSV_PATH.open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
if not rows:
    raise SystemExit(f"No benchmark rows found in {CSV_PATH}")

labels = [row["compute_precision"].upper() for row in rows]
throughput = [float(row["samples_per_second"]) for row in rows]
step_latency = [float(row["seconds_per_step"]) for row in rows]
warmup = [float(row["warmup_and_compile_seconds"]) for row in rows]
f1 = [float(row["f1"]) for row in rows]

plt.figure()
plt.bar(labels, throughput)
plt.title("Transformer throughput by compute precision")
plt.xlabel("Compute precision")
plt.ylabel("Samples per second")
plt.tight_layout()
plt.savefig(PLOT_DIR / "throughput_by_precision.png", dpi=160)
plt.close()

plt.figure()
plt.bar(labels, f1)
plt.title("Validation F1 by compute precision")
plt.xlabel("Compute precision")
plt.ylabel("F1 score")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(PLOT_DIR / "validation_f1_by_precision.png", dpi=160)
plt.close()

plt.figure()
plt.bar(labels, step_latency)
plt.title("Training step latency by compute precision")
plt.xlabel("Compute precision")
plt.ylabel("Seconds per step")
plt.tight_layout()
plt.savefig(PLOT_DIR / "step_latency_by_precision.png", dpi=160)
plt.close()


plt.figure()
plt.bar(labels, warmup)
plt.title("Compilation and warmup duration by compute precision")
plt.xlabel("Compute precision")
plt.ylabel("Seconds")
plt.tight_layout()
plt.savefig(PLOT_DIR / "warmup_compile_by_precision.png", dpi=160)
plt.close()

print(f"Plots saved to {PLOT_DIR}")
