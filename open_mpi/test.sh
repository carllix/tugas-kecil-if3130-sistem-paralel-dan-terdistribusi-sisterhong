#!/bin/bash
set -euo pipefail

# ====== CONFIG ======
MASTER="sisparter1@192.168.56.101"  
HOSTNET="192.168.56.0/24"
HOSTFILE="~/hosts.txt"               # path ON MASTER
MPI_BIN="~/mpi"                      # path ON MASTER
NP_LIST=(2 3 4)
MODES=(0 1 64)
IMG_DIR="../test_cases"              # path ON HOST
# ====================

# --- Guards to avoid the exact issue you hit ---
if [[ -z "${MASTER:-}" ]]; then
  echo "ERROR: MASTER is empty"; exit 1
fi
if [[ ! -d "$IMG_DIR" ]]; then
  echo "ERROR: IMG_DIR '$IMG_DIR' does not exist"; exit 1
fi
shopt -s nullglob
imgs=( "$IMG_DIR"/* )
if (( ${#imgs[@]} == 0 )); then
  echo "ERROR: No files in '$IMG_DIR'"; exit 1
fi
command -v scp >/dev/null || { echo "ERROR: scp not found"; exit 1; }
command -v ssh >/dev/null || { echo "ERROR: ssh not found"; exit 1; }

# Prepare master once
ssh "$MASTER" 'mkdir -p ~/output-mpi ~/test_cases'

# Process each image
for img_path in "${imgs[@]}"; do
  img_name=$(basename "$img_path")
  img_name_noext="${img_name%.*}"

  # Upload input image to master (idempotent overwrite OK)
  scp -q -- "$img_path" "$MASTER:~/test_cases/$img_name"

  for mode in "${MODES[@]}"; do
    for np in "${NP_LIST[@]}"; do
      echo "MPI: $img_name  mode=$mode  -np $np ..."
      # Send a mini script to the master with positional args
      ssh "$MASTER" bash -s -- "$HOSTNET" "$HOSTFILE" "$MPI_BIN" "$img_name" "$img_name_noext" "$mode" "$np" <<'REMOTE'
set -euo pipefail
HOSTNET="$1"; HOSTFILE="$2"; MPI_BIN="$3"; IMG="$4"; IMG_NOEXT="$5"; MODE="$6"; NP="$7"

mkdir -p ~/output-mpi/"$IMG_NOEXT"
out_jpg=~/output-mpi/"$IMG_NOEXT"/"$IMG_NOEXT"-m"$MODE"-np"$NP".jpg
out_log=~/output-mpi/"$IMG_NOEXT"/run-m"$MODE"-np"$NP".log
out_time=~/output-mpi/"$IMG_NOEXT"/time-m"$MODE"-np"$NP".txt

/usr/bin/time -p -o "$out_time" \
  mpirun -np "$NP" --hostfile "$HOSTFILE" \
    --mca oob_tcp_if_include "$HOSTNET" \
    --mca btl_tcp_if_include "$HOSTNET" \
    "$MPI_BIN" "$MODE" "test_cases/$IMG" "$out_jpg" \
    > "$out_log" 2>&1
REMOTE
    done
  done
done

# Pull results back
scp -r "$MASTER:~/output-mpi" ./ 2>/dev/null || true
echo "Done. See ./output-mpi"
