# Research methodology

## Research question

How does compute precision (FP32 vs BF16) affect throughput and validation quality for a small Transformer encoder on a single TPU v5e chip?

## Actual hardware

- Google Cloud TPU v5e Spot; accelerator `v5litepod-1`.
- Resource name: `research-v5e-spot-dallas`.
- Zone: `us-south1-a`; runtime: `v2-alpha-tpuv5-lite`.
- One JAX TPU device: `TPU_0(process=0,(0,0,0,0))`.
- The initial v6e/Trillium plan was not the hardware used for these measurements.

## Model and precision policy

Two Transformer encoder blocks, hidden dimension 128, four attention heads, sequence length 64, vocabulary 128, and two output classes. Model parameters remain FP32 (`param_dtype=jnp.float32`). The selected compute dtype for the encoder body is FP32 or BF16; final pooling normalization and classifier output are FP32. The comparison is therefore not an all-parameters BF16 conversion.

## Synthetic task

A balanced binary marker-detection task. Positive sequences contain token ID 2; negative sequences are generated without it. Training and evaluation datasets use seeds 2026 and 2027. Model initialization uses seed 42. This controlled synthetic task is not a real language benchmark.

## Training configuration

- Optimizer: AdamW, learning rate 0.002, weight decay 0.0001.
- Full benchmark: batch size 32, 8 warmup steps, 60 measured steps, 2,048 training samples, 512 evaluation samples.
- Smoke test: batch size 16, 2 warmup steps, 3 measured steps, 256 training samples, 128 evaluation samples.
- Evaluation batch size: 64.

## Measurements

Warmup/compilation duration, measured training duration, seconds per step, samples per second, final loss, accuracy, precision, recall, F1 and confusion matrix. Warmup duration combines compilation and warmup; it is not a pure XLA compile-time measurement.

## Results and interpretation

The full benchmark reported 22,696.088173 samples/s for FP32 and 21,342.362101 samples/s for BF16. Both modes reached 1.0 accuracy, precision, recall and F1 on the 512-example synthetic evaluation set. This was one full run per mode; no confidence intervals or statistical significance claims are justified.

## Evidence provenance

The TPU resource is no longer listed by `gcloud compute tpus tpu-vm list`. The original result files on the TPU VM could not be retrieved with `scp` after it became unavailable. CSV and JSON files supplied in this recovery bundle are explicitly named `*_reconstructed` and were reconstructed from the exact terminal output shared by the operator. They are not byte-for-byte copies of the original TPU-generated files. Unknown metadata is intentionally not invented.

## Limitations

Single-device, small-model, synthetic-task microbenchmark; one full run per precision; results are specific to this TPU v5e/runtime/software configuration. They do not establish general BF16-vs-FP32 performance, production model quality, or v6e/Trillium performance.

## Cost controls

The promotional USD 5 credit is not a hard spend cap. A billing alert does not stop resources. Confirm actual Billing usage independently.
