# Research methodology

## Research question

How does compute precision (FP32 vs BF16) affect throughput and validation quality for a small Transformer encoder on a single TPU v6e chip?

## Hypotheses

1. BF16 may improve throughput compared with FP32 on TPU v6e.
2. BF16 may produce a small change in validation metrics compared with FP32.
3. XLA compilation/warmup time is a material component of short TPU experiments and must be reported separately from steady-state step time.

These are hypotheses, not expected or guaranteed results.

## Controlled setup

- Same model structure, train/test data, random seeds, batch size, optimizer and number of measured steps for FP32 and BF16.
- One TPU v6e chip (`ct6e-standard-1t`).
- Synthetic, balanced marker-detection data generated deterministically in the script. The task isolates hardware/precision behavior; it is not a natural-language benchmark.
- Warmup/compilation time is measured separately.

## Measurements

- Validation accuracy, precision, recall, F1 and confusion matrix.
- Warmup/compilation time.
- Timed training duration, seconds per step and samples per second.
- Device/backend and software versions.

## Reproducibility

Record command-line arguments, random seeds, software versions, device string, timestamp, CSV metrics, JSON environment metadata and plots.

## Limitations

A single-chip microbenchmark on synthetic data cannot establish performance for large language-model pretraining, production serving, or real Spanish text classification. Report actual observations without generalizing beyond this setup. Repeat runs if budget and capacity permit, and report run-to-run variation.

## Cost controls

No cloud resource is created by this repository. TPU provisioning is a separate, manual step. Confirm credit balance/scope, regional SKU pricing, standard CT6E quota, VM/disk costs and physical capacity before provisioning. Track READY time manually and delete the VM promptly. A billing budget alert is not a hard spend cap.
