#!/usr/bin/env bash
# Prepare dedicated host-network CoreX container on the current node.
# Auto-detects docker vs nerdctl, auto-selects available CoreX 5.0.1 image,
# mounts data/code roots, and copies host CoreX driver libs & ixsmi.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_cluster.sh"

CNAME="${1:-${CONTAINER_NAME}}"
SHM_SIZE="${SHM_SIZE:-32g}"
HOST_COREX_ROOT="${HOST_COREX_ROOT:-/usr/local/corex}"
RECREATE="${RECREATE:-0}"

if [[ -n "${CONTAINER_RT:-}" ]]; then
  read -r -a RT <<< "${CONTAINER_RT}"
elif command -v docker >/dev/null 2>&1; then
  RT=(docker)
elif command -v nerdctl >/dev/null 2>&1; then
  RT=(nerdctl -n default)
else
  echo "ERROR: neither docker nor nerdctl found on $(hostname)" >&2
  exit 1
fi

# Auto-pick an available local CoreX image if IMAGE is not explicitly specified
pick_image() {
  if [[ -n "${IMAGE:-}" ]]; then
    echo "${IMAGE}"
    return 0
  fi
  local cand
  for cand in \
    "pfl-9g-train-2node:corex5.0.1" \
    "corex:5.0.1" \
    "registry.iluvatar.com.cn:10443/flagos/corex" \
    "61c7edd30785"; do
    if "${RT[@]}" image inspect "${cand}" >/dev/null 2>&1; then
      echo "${cand}"
      return 0
    fi
  done
  echo "ERROR: No local CoreX 5.0.1 image found on $(hostname). Set IMAGE=<name> explicitly." >&2
  exit 1
}

HOST_LIB="${HOST_COREX_ROOT}/lib"
HOST_BIN="${HOST_COREX_ROOT}/bin"
for f in "${HOST_LIB}/libcuda.so.1" "${HOST_LIB}/libixml.so" "${HOST_BIN}/ixsmi"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: host CoreX file missing on $(hostname): $f" >&2
    exit 1
  fi
done

if "${RT[@]}" inspect "${CNAME}" >/dev/null 2>&1; then
  if [[ "${RECREATE}" == "1" ]]; then
    echo "==> [$(hostname)] Removing existing container: ${CNAME}"
    "${RT[@]}" rm -f "${CNAME}" >/dev/null
  else
    echo "==> [$(hostname)] Container already exists, ensuring running: ${CNAME}"
    "${RT[@]}" start "${CNAME}" >/dev/null || true
  fi
fi

if ! "${RT[@]}" inspect "${CNAME}" >/dev/null 2>&1; then
  SELECTED_IMAGE="$(pick_image)"
  # Compute unique top-level mount roots for FM9G_ROOT and RUNTIME_DIR
  declare -A seen_mounts=()
  MOUNT_ARGS=()
  add_mount() {
    local spec="$1"
    [[ -z "${spec}" ]] && return 0
    if [[ "${spec}" != *:* ]]; then
      spec="${spec}:${spec}"
    fi
    if [[ -z "${seen_mounts[$spec]:-}" ]]; then
      seen_mounts["$spec"]=1
      MOUNT_ARGS+=(-v "${spec}")
    fi
  }
  add_mount "/$(echo "${FM9G_ROOT}" | cut -d/ -f2)"
  add_mount "/$(echo "${RUNTIME_DIR}" | cut -d/ -f2)"
  if [[ -n "${EXTRA_MOUNTS}" ]]; then
    IFS=',' read -r -a _extra <<< "${EXTRA_MOUNTS}"
    for m in "${_extra[@]}"; do
      add_mount "${m}"
    done
  fi

  echo "==> [$(hostname)] Creating host-network container: ${CNAME} (image=${SELECTED_IMAGE}, runtime=${RT[*]})"
  "${RT[@]}" run -d \
    --name "${CNAME}" \
    --network host \
    --ipc host \
    --pid host \
    --privileged \
    --cap-add=ALL \
    --shm-size "${SHM_SIZE}" \
    --ulimit memlock=-1 \
    "${MOUNT_ARGS[@]}" \
    "${SELECTED_IMAGE}" sleep infinity
fi

echo "==> [$(hostname)] Copying host CoreX driver libs & ixsmi into ${CNAME}"
"${RT[@]}" exec "${CNAME}" mkdir -p /usr/local/corex/lib /usr/local/corex/bin
"${RT[@]}" cp "${HOST_LIB}/libcuda.so.1" "${CNAME}:/usr/local/corex/lib/libcuda.so.1"
"${RT[@]}" cp "${HOST_LIB}/libcuda.so.1" "${CNAME}:/usr/local/corex/lib/libcuda.so"
"${RT[@]}" cp "${HOST_LIB}/libixml.so"   "${CNAME}:/usr/local/corex/lib/libixml.so"
"${RT[@]}" cp "${HOST_BIN}/ixsmi"        "${CNAME}:/usr/local/corex/bin/ixsmi"

"${RT[@]}" exec "${CNAME}" bash -lc '
ln -sfn /usr/bin/python3 /usr/bin/python
ixsmi --query-gpu=gpu_name --format=csv,noheader | wc -l | xargs echo "==> [$(hostname)] Container ready, visible GPUs:"
'
