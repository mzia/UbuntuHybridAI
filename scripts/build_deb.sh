#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(tr -d '[:space:]' < "${REPO_ROOT}/VERSION")"
PKG_NAME="ubuntuhybridai"
BUILD_DIR="$(mktemp -d)"
STAGE="${BUILD_DIR}/${PKG_NAME}_${VERSION}_all"
DIST_DIR="${REPO_ROOT}/dist"

trap 'rm -rf "$BUILD_DIR"' EXIT

mkdir -p \
  "${STAGE}/DEBIAN" \
  "${STAGE}/usr/lib/ubuntuhybridai" \
  "${STAGE}/usr/bin" \
  "${STAGE}/usr/share/applications" \
  "${STAGE}/usr/share/icons/hicolor/scalable/apps" \
  "${STAGE}/usr/share/man/man1" \
  "${DIST_DIR}"

cp -a "${REPO_ROOT}/backend/ubuntuhybrid" "${STAGE}/usr/lib/ubuntuhybridai/"
find "${STAGE}/usr/lib/ubuntuhybridai" -type d -name "__pycache__" -exec rm -rf {} +

cat > "${STAGE}/usr/bin/ubuntuhybrid" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/usr/lib/ubuntuhybridai${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m ubuntuhybrid "$@"
EOF
chmod 755 "${STAGE}/usr/bin/ubuntuhybrid"
ln -sf ubuntuhybrid "${STAGE}/usr/bin/uh"

cat > "${STAGE}/usr/bin/ubuntuhybrid-daemon" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/usr/lib/ubuntuhybridai${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m ubuntuhybrid.server "$@"
EOF
chmod 755 "${STAGE}/usr/bin/ubuntuhybrid-daemon"

cat > "${STAGE}/usr/bin/ubuntuhybrid-gui" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/usr/lib/ubuntuhybridai${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m ubuntuhybrid.gui "$@"
EOF
chmod 755 "${STAGE}/usr/bin/ubuntuhybrid-gui"

cp "${REPO_ROOT}/assets/ubuntuhybridai.desktop" "${STAGE}/usr/share/applications/ubuntuhybridai.desktop"
cp "${REPO_ROOT}/assets/ubuntuhybridai.svg" "${STAGE}/usr/share/icons/hicolor/scalable/apps/ubuntuhybridai.svg"
gzip -9cn "${REPO_ROOT}/man/UbuntuHybridAI.1" > "${STAGE}/usr/share/man/man1/ubuntuhybrid.1.gz"

cat > "${STAGE}/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: all
Depends: python3 (>= 3.11), python3-gi, gir1.2-gtk-4.0, gir1.2-adw-1
Recommends: pciutils
Maintainer: mzia <mzia@users.noreply.github.com>
Description: UbuntuHybridAI — Local & Hybrid Split-Compute AI Studio
 Privacy-first local & hybrid AI studio for Ubuntu Linux with an on-device
 PII Privacy Gate, Linux CPU/GPU/NPU hardware profiler, Ollama/llama.cpp
 local inference, universal Cloud AI support, OpenAI-compatible privacy proxy,
 agentic CLI (ubuntuhybrid / uh), and native GTK4/Libadwaita desktop app.
EOF

OUT_DEB="${DIST_DIR}/${PKG_NAME}_${VERSION}_all.deb"
dpkg-deb --build --root-owner-group "$STAGE" "$OUT_DEB"
sha256sum "$OUT_DEB" > "${DIST_DIR}/SHA256SUMS.txt"

echo "Built Debian package: ${OUT_DEB}"
ls -lh "$OUT_DEB"
