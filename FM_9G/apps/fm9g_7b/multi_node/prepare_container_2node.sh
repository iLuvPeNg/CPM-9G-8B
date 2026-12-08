#!/usr/bin/env bash
# Dedicated 2-node CoreX container preparation script (uses --network host & --ipc host).
# Completely separate from single-node /data1/pfl/prepare_corex_container.sh.
# Automatically selects docker (n137) or nerdctl -n default (n145).
set -euo pipefail

CONTAINER_NAME="${1:-pfl-9g-train-2node}"
SHM_SIZE="${SHM_SIZE:-32g}"
HOST_COREX_ROOT="${HOST_COREX_ROOT:-/usr/local/corex}"
RECREATE="${RECREATE:-0}"

if command -v docker >/dev/null 2>&1; then
  RT=(docker)
  DEFAULT_IMAGE="pfl-9g-train-2node:corex5.0.1"
elif command -v nerdctl >/dev/null 2>&1; then
  RT=(nerdctl -n default)
  DEFAULT_IMAGE="corex:5.0.1"
else
  echo "ERROR: neither docker nor nerdctl found on $(hostname)" >&2
  exit 1
fi

IMAGE="${IMAGE:-${DEFAULT_IMAGE}}"

HOST_LIB="${HOST_COREX_ROOT}/lib"
HOST_BIN="${HOST_COREX_ROOT}/bin"
for f in "${HOST_LIB}/libcuda.so.1" "${HOST_LIB}/libixml.so" "${HOST_BIN}/ixsmi"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: host CoreX file missing: $f" >&2
    exit 1
  fi
done

if "${RT[@]}" inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
  if [[ "${RECREATE}" == "1" ]]; then
    echo "==> [$(hostname)] Removing existing container: ${CONTAINER_NAME}"
    "${RT[@]}" rm -f "${CONTAINER_NAME}" >/dev/null
  else
    echo "==> [$(hostname)] Container already exists, ensuring running: ${CONTAINER_NAME}"
    "${RT[@]}" start "${CONTAINER_NAME}" >/dev/null || true
  fi
fi

if ! "${RT[@]}" inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
  echo "==> [$(hostname)] Creating 2-node host-network container: ${CONTAINER_NAME} (image=${IMAGE}, runtime=${RT[*]})"
  "${RT[@]}" run -d \
    --name "${CONTAINER_NAME}" \
    --network host \
    --ipc host \
    --pid host \
    --privileged \
    --cap-add=ALL \
    --shm-size "${SHM_SIZE}" \
    --ulimit memlock=-1 \
    -v /data1:/data1 \
    "${IMAGE}" sleep infinity
fi

echo "==> [$(hostname)] Copying host CoreX driver libs & ixsmi into ${CONTAINER_NAME}"
"${RT[@]}" exec "${CONTAINER_NAME}" mkdir -p /usr/local/corex/lib /usr/local/corex/bin
"${RT[@]}" cp "${HOST_LIB}/libcuda.so.1" "${CONTAINER_NAME}:/usr/local/corex/lib/libcuda.so.1"
"${RT[@]}" cp "${HOST_LIB}/libcuda.so.1" "${CONTAINER_NAME}:/usr/local/corex/lib/libcuda.so"
"${RT[@]}" cp "${HOST_LIB}/libixml.so"   "${CONTAINER_NAME}:/usr/local/corex/lib/libixml.so"
"${RT[@]}" cp "${HOST_BIN}/ixsmi"        "${CONTAINER_NAME}:/usr/local/corex/bin/ixsmi"

echo "==> [$(hostname)] Verifying container ${CONTAINER_NAME}:"
"${RT[@]}" exec "${CONTAINER_NAME}" bash -lc '
ln -sfn /usr/bin/python3 /usr/bin/python
ls -l /usr/local/corex/lib/libcuda.so.1 /usr/local/corex/lib/libcuda.so /usr/local/corex/lib/libixml.so /usr/local/corex/bin/ixsmi
ixsmi --query-gpu=gpu_name --format=csv,noheader | wc -l | xargs echo "Visible GPUs:"
'
