# Trillium Research Lab

A compact, reproducible JAX/Flax benchmark comparing FP32 and BF16 compute for a small Transformer encoder on one TPU v6e chip.

## Cost and provisioning safety

- This repository **does not create cloud resources**.
- Do not create a TPU until the promotional credit balance/scope, the exact regional price, and the CT6E quota have been verified.
- The public TPU rate card currently lists Trillium at USD 2.70 per chip-hour in `us-east1` and `us-east5`, USD 2.97 in `europe-west4`, and USD 3.24 in `asia-northeast1`. It does not list a Trillium price for `southamerica-west1` at the time this README was prepared.
- `southamerica-west1-a` is listed as a supported v6e zone, but support does not establish the price or available physical capacity.
- The absolute budget is USD 5.00 including all related resources. A Cloud Billing budget alert is not a hard spending cap.

## Research question

How does compute precision (FP32 vs BF16) affect throughput and validation quality for a small Transformer encoder on one TPU v6e chip?

## Model and synthetic task

- 2 Transformer encoder blocks
- 128 hidden dimensions, 4 attention heads
- sequence length 64, vocabulary size 128
- deterministic, balanced synthetic marker-detection task
- same seeds and architecture for FP32 and BF16 runs

The synthetic dataset is intentionally small and controlled. It is suitable for a hardware/precision benchmark, not for claiming real-world language understanding or phishing detection quality.

## Files

- `src/model.py`: Transformer encoder model.
- `run_benchmark.py`: training, warmup/compile timing, throughput, F1 and confusion matrix.
- `configs/experiment.json`: experiment configuration and cost guardrails.
- `preflight.sh`: non-provisioning project, machine-type and quota checks.

## Run preflight from Cloud Shell

```bash
export PROJECT_ID="gdp-event-7l2ckc"
export REGION="southamerica-west1"
export ZONE="southamerica-west1-a"
./preflight.sh
```

This script does not create TPU or other billable resources. It checks the project link, Compute Engine API, zone machine-type visibility, CT6E quota metadata, and whether a VM with the proposed name already exists.

## Install on a TPU VM (only after approval of cost/quota)

Use the TPU image/creation instructions from the official Google Cloud TPU v6e quickstart. After SSH-ing into the VM:

```bash
python3 -m venv ~/trillium-env
source ~/trillium-env/bin/activate
python -m pip install --upgrade pip
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
pip install -r requirements.txt
```

Verify the accelerator before training:

```bash
python - <<'PY'
import jax
print("backend:", jax.default_backend())
print("devices:", jax.devices())
assert jax.default_backend() == "tpu", "No TPU backend; stop here."
PY
```

Run the benchmark:

```bash
python run_benchmark.py --batch-size 32 --warmup-steps 8 --steps 60
```

If compilation or runtime threatens the approved spending window, stop the process and delete the TPU VM. Do not rely on budget alerts to stop billing automatically.

## Future provisioning guardrail (do not run until all checks pass)

If and only if the promotional credit scope, exact region price, CT6E quota, and physical capacity are verified, create the VM with an automatic deletion timer. For the publicly priced `us-east1-d` option, the current published rate is USD 2.70 per chip-hour; 35 minutes is approximately USD 1.58 of TPU usage before any separately billable resources. This is not a guaranteed all-in quote.

```bash
# Example only. Do not run while the region/credit/quotas are unverified.
gcloud compute instances create trillium-research-tpu \
  --project=gdp-event-7l2ckc \
  --machine-type=ct6e-standard-1t \
  --zone=us-east1-d \
  --image-project=ubuntu-os-accelerator-images \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --maintenance-policy=TERMINATE \
  --max-run-duration=35m \
  --instance-termination-action=DELETE
```

The maximum run duration schedules automatic termination/deletion after 35 minutes. Verify this scheduling feature is accepted for the selected TPU machine before relying on it. A timer reduces risk but does not replace reviewing Billing; a billing alert is not a hard spending cap.

## Evidence to retain

- Cloud Console instance details and TPU device detection output.
- `results/benchmark_results.csv`.
- `results/environment.json`.
- full terminal output and timestamps.
- Billing report filtered to Compute Engine/TPU SKUs, after usage data has posted.

## Important interpretation limit

FP32/BF16 results from one chip and a synthetic sequence task are a microbenchmark. Report the device, software versions, warmup, compile time, timed steps, throughput, and validation metrics. Do not generalize results to large-scale pretraining or real production models.
