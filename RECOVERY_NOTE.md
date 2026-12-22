# Recovery note — TPU Precision Research Lab

Recovery date: 2026-12-22 (UTC context from the terminal output).

## Cloud resource status observed

The following commands returned `Listed 0 items.`:

- `gcloud compute tpus tpu-vm list --project=gdp-event-7l2ckc --zone=us-south1-a`
- `gcloud compute tpus tpu-vm list --project=gdp-event-7l2ckc --zone=us-central1-b`

Attempts to `describe` and `scp` the resource `research-v5e-spot-dallas` in `us-south1-a` returned `NOT_FOUND`. This confirms that the TPU resource was not available to retrieve at the time of those commands. It does not by itself establish whether it was manually deleted or interrupted/preempted.

## Disk inventory limitation

The attempted command used `--filter="zone:(us-south1-a)"` and returned a warning that the filter key was not present. That output is not sufficient to conclude that no persistent disks exist. Run an unfiltered disk inventory and inspect any disks before deleting anything:

```bash
gcloud compute disks list \
  --project=gdp-event-7l2ckc \
  --format="table(name,zone,status,sizeGb,type)"
```

Do not delete unknown disks. Confirm ownership and contents first.

## Reconstructed artifacts

The original `results/benchmark_results.csv`, `results/environment.json`, and smoke-test files were not copied from the TPU VM before it became unavailable. The files named `*_reconstructed.csv` and `*_reconstructed.json` in this bundle reproduce values explicitly visible in the console logs shared in the conversation. They are a faithful transcription of those visible values, not original raw files. `environment_reconstructed.json` deliberately omits platform metadata that was not present in the transcript.

## Original source project

The local Cloud Shell folder `~/trillium-research-lab` was still present when inspected. Its original `README.md` described v6e and the `results` folder had no files. The root project files should be preserved; overlay this recovery bundle rather than deleting or replacing the whole project.
