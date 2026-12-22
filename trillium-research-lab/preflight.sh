#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-gdp-event-7l2ckc}"
REGION="${REGION:-southamerica-west1}"
ZONE="${ZONE:-southamerica-west1-a}"
MACHINE_TYPE="ct6e-standard-1t"

printf '\n== Set project ==\n'
gcloud config set project "$PROJECT_ID" >/dev/null
gcloud config get-value project

printf '\n== Enable APIs required for quota inspection and TPU provisioning (no VM created) ==\n'
gcloud services enable compute.googleapis.com cloudquotas.googleapis.com --project="$PROJECT_ID"

printf '\n== Billing link (does not reveal promotional credit balance or scope) ==\n'
gcloud billing projects describe "$PROJECT_ID" || true

printf '\n== Compute Engine API ==\n'
gcloud services list --enabled --project="$PROJECT_ID" \
  --filter='name:compute.googleapis.com' --format='table(name,title)'

printf '\n== v6e machine type visible in selected zone ==\n'
gcloud compute machine-types list --zones="$ZONE" \
  --filter="name=$MACHINE_TYPE" --format='table(name,zone)' || true

printf '\n== Regional TPU v6e quota metadata (CT6E) ==\n'
if gcloud quotas info list --project="$PROJECT_ID" \
  --service=compute.googleapis.com --billing-project="$PROJECT_ID" \
  --format=json > /tmp/compute-quota-info.json 2>/tmp/compute-quota-error.txt; then
  if command -v jq >/dev/null 2>&1; then
    jq -r --arg region "$REGION" '
      .. | objects
      | select(.quotaId? == "TPUS-PER-TPU-FAMILY-per-project-region")
      | .dimensionsInfos[]?
      | select(.dimensions.region? == $region and .dimensions.tpu_family? == "CT6E")
      | "CT6E region=\(.dimensions.region) family=\(.dimensions.tpu_family) quota_limit=\(.details.value // "not-reported")"
    ' /tmp/compute-quota-info.json
  else
    grep -n -i -C 5 -E 'TPUS-PER-TPU-FAMILY|southamerica-west1|CT6E' /tmp/compute-quota-info.json || true
  fi
else
  cat /tmp/compute-quota-error.txt
fi

printf '\n== GPU global quota (diagnostic only; TPU quota is separate) ==\n'
if [[ -s /tmp/compute-quota-info.json ]] && command -v jq >/dev/null 2>&1; then
  jq -r '
    .. | objects
    | select(.quotaId? == "GPUS-ALL-REGIONS-per-project")
    | "GPU global quota metadata: \(.quotaDisplayName // .quotaId)"
    | ., (.dimensionsInfos[]? | "dimensions=\(.dimensions // {}) details=\(.details // {})")
  ' /tmp/compute-quota-info.json || true
fi

printf '\n== Existing instance with the proposed name ==\n'
gcloud compute instances list --project="$PROJECT_ID" \
  --filter='name=trillium-research-tpu' \
  --format='table(name,zone,status)' || true

printf '\nPreflight finished. No TPU VM or other compute resource was created.\n'
printf 'Promotional credit balance/scope and exact TPU price must still be checked in Billing/Calculator.\n'
