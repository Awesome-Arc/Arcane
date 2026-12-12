#!/usr/bin/env bash
# Bundle Arcane (libarcane.so, ink-probe, server) together with the minimal Intel SYCL +
# Unified Runtime shared libraries so the resulting directory runs on any Linux + Intel Arc
# machine (with Intel Level Zero GPU driver installed) without requiring a full oneAPI toolkit.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${1:-${ROOT_DIR}/build}"
OUT_DIR="${2:-${ROOT_DIR}/dist/arcane-linux-x86_64}"

LIB_SRC="${BUILD_DIR}/libarcane.so"
if [[ ! -f "${LIB_SRC}" ]]; then
    echo "error: ${LIB_SRC} not found — build Arcane first" >&2
    exit 1
fi

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/lib" "${OUT_DIR}/bin"

cp -a "${LIB_SRC}" "${OUT_DIR}/lib/libarcane.so"
if [[ -f "${BUILD_DIR}/ink-probe" ]]; then
    cp -a "${BUILD_DIR}/ink-probe" "${OUT_DIR}/bin/ink-probe"
fi
if [[ -d "${ROOT_DIR}/server" ]]; then
    cp -a "${ROOT_DIR}/server" "${OUT_DIR}/server"
fi

# Resolve SYCL/oneAPI runtime library directory from ldd on libarcane.so (never bundle glibc/libze_loader/libstdc++).
SYCL_LIB_DIR=""
while IFS= read -r line; do
    if [[ "${line}" =~ =\>[[:space:]]+(/[^[:space:]]+) ]]; then
        so_path="${BASH_REMATCH[1]}"
        so_base="$(basename "${so_path}")"
        case "${so_base}" in
            libsycl.so*|libur_*.so*|libumf.so*|libsvml.so*|libirng.so*|libimf.so*|libintlc.so*|libiomp5.so*|libpi_level_zero.so*)
                cp -L "${so_path}" "${OUT_DIR}/lib/${so_base}"
                if [[ "${so_base}" == libsycl.so* && -z "${SYCL_LIB_DIR}" ]]; then
                    SYCL_LIB_DIR="$(dirname "${so_path}")"
                fi
                ;;
        esac
    fi
done < <(ldd "${LIB_SRC}")

# Also bundle dlopen'd Unified Runtime Level Zero adapters from the same Intel compiler lib dir.
if [[ -n "${SYCL_LIB_DIR}" && -d "${SYCL_LIB_DIR}" ]]; then
    for pat in "libur_loader.so*" "libur_adapter_level_zero*.so*" "libumf.so*" "libpi_level_zero.so*"; do
        for f in "${SYCL_LIB_DIR}"/${pat}; do
            [[ -e "${f}" ]] || continue
            b="$(basename "${f}")"
            [[ -e "${OUT_DIR}/lib/${b}" ]] || cp -L "${f}" "${OUT_DIR}/lib/${b}"
        done
    done
    # Copy any transitive oneAPI dependencies of the dlopen'd UR adapters.
    for adapter in "${OUT_DIR}"/lib/libur_adapter_level_zero*.so*; do
        [[ -f "${adapter}" ]] || continue
        while IFS= read -r line; do
            if [[ "${line}" =~ =\>[[:space:]]+(/[^[:space:]]+) ]]; then
                so_path="${BASH_REMATCH[1]}"
                so_base="$(basename "${so_path}")"
                case "${so_base}" in
                    libur_*.so*|libumf.so*|libsvml.so*|libirng.so*|libimf.so*|libintlc.so*|libiomp5.so*|libtbb*.so*)
                        [[ -e "${OUT_DIR}/lib/${so_base}" ]] || cp -L "${so_path}" "${OUT_DIR}/lib/${so_base}"
                        ;;
                esac
            fi
        done < <(ldd "${adapter}" 2>/dev/null || true)
    done
fi

# Patch RPATH to $ORIGIN when patchelf is available so no LD_LIBRARY_PATH is needed.
if command -v patchelf >/dev/null 2>&1; then
    for so in "${OUT_DIR}"/lib/*.so*; do
        [[ -f "${so}" && ! -L "${so}" ]] || continue
        patchelf --set-rpath '$ORIGIN' "${so}" 2>/dev/null || true
    done
    if [[ -f "${OUT_DIR}/bin/ink-probe" ]]; then
        patchelf --set-rpath '$ORIGIN/../lib' "${OUT_DIR}/bin/ink-probe" 2>/dev/null || true
    fi
fi

# Write a zero-oneAPI launcher script that works even without patchelf.
cat > "${OUT_DIR}/bin/arcane-env.sh" << 'EOF'
#!/usr/bin/env bash
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="${SELF_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}"
export ARCANE_LIB="${SELF_DIR}/lib/libarcane.so"
exec "$@"
EOF
chmod +x "${OUT_DIR}/bin/arcane-env.sh"

echo "Bundled Arcane zero-oneAPI release to: ${OUT_DIR}"
du -sh "${OUT_DIR}" "${OUT_DIR}/lib"
ls -lh "${OUT_DIR}/lib"
