#!/usr/bin/env bash
set -euo pipefail

# Portable launcher for sharded GCP Spot VM campaigns with GCS checkpoint sync.
# Usage:
#   GCS_BUCKET=gs://my-bhb-bucket PROJECT=my-gcp-project ZONE=us-central1-a \
#     GOAL=water-oligomer NUM_SHARDS=4 ./cloud/run_gcp_spot.sh

PROJECT="${PROJECT:-}"
ZONE="${ZONE:-us-central1-a}"
MACHINE_TYPE="${MACHINE_TYPE:-n2d-standard-64}"
GCS_BUCKET="${GCS_BUCKET:?Set GCS_BUCKET=gs://your-bucket}"
IMAGE_URI="${IMAGE_URI:-gcr.io/${PROJECT}/betahelixbuilder:latest}"
GOAL="${GOAL:-water-oligomer}"
TARGET_CANDIDATES="${TARGET_CANDIDATES:-100}"
NUM_SHARDS="${NUM_SHARDS:-4}"
SEED="${SEED:-42}"
MAX_SEQ_IDENTITY="${MAX_SEQ_IDENTITY:-0.85}"
INSTANCE_PREFIX="${INSTANCE_PREFIX:-bhb-${GOAL}}"

if [ -n "${PROJECT}" ]; then
  PROJECT_FLAG=(--project="${PROJECT}")
else
  PROJECT_FLAG=()
fi

for SHARD_IDX in $(seq 0 $((NUM_SHARDS - 1))); do
  VM_NAME="${INSTANCE_PREFIX}-s${SHARD_IDX}"
  STARTUP_SCRIPT=$(cat <<EOF
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /mnt/work/checkpoints /data
gsutil cp "${GCS_BUCKET}/assets/dun2010_mirror.bin" /data/dun2010_mirror.bin
gsutil -m rsync -r "${GCS_BUCKET}/campaigns/${GOAL}/checkpoints" /mnt/work/checkpoints || true
docker run --rm --cpus=\$(nproc) \
  -v /mnt/work:/work -v /data:/data:ro \
  "${IMAGE_URI}" campaign \
  --goal "${GOAL}" \
  --target-candidates "${TARGET_CANDIDATES}" \
  --out-dir "/work/out_s${SHARD_IDX}" \
  --checkpoint-dir /work/checkpoints \
  --resume \
  --shard "${SHARD_IDX}/${NUM_SHARDS}" \
  --max-seq-identity "${MAX_SEQ_IDENTITY}" \
  --daspr-backend ffi \
  --rotlib /data/dun2010_mirror.bin \
  --seed "${SEED}" \
  --threads "\$(nproc)"
gsutil -m rsync -r /mnt/work/checkpoints "${GCS_BUCKET}/campaigns/${GOAL}/checkpoints"
EOF
)
  echo "Provisioning Spot VM ${VM_NAME} (shard ${SHARD_IDX}/${NUM_SHARDS}, ${MACHINE_TYPE})..."
  gcloud compute instances create "${VM_NAME}" \
    "${PROJECT_FLAG[@]}" \
    --zone="${ZONE}" \
    --machine-type="${MACHINE_TYPE}" \
    --provisioning-model=SPOT \
    --instance-termination-action=STOP \
    --image-family=cos-stable \
    --image-project=cos-cloud \
    --boot-disk-size=50GB \
    --scopes=storage-rw \
    --metadata="startup-script=${STARTUP_SCRIPT}"
done

echo "After shards finish, merge results with:"
echo "  betahelixbuilder merge-shards --goal ${GOAL} --checkpoint-dir <local_ckpt_dir> --out-dir ./merged_${GOAL} --target-candidates ${TARGET_CANDIDATES} --max-seq-identity ${MAX_SEQ_IDENTITY}"
