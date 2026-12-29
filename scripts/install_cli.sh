#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
APP_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"

mkdir -p "$BIN_DIR" "$APP_DIR" "$ICON_DIR"

cat > "${BIN_DIR}/ubuntuhybrid" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${REPO_ROOT}/backend\${PYTHONPATH:+:\$PYTHONPATH}"
exec python3 -m ubuntuhybrid "\$@"
EOF
chmod 755 "${BIN_DIR}/ubuntuhybrid"

ln -sf "${BIN_DIR}/ubuntuhybrid" "${BIN_DIR}/uh"

cat > "${BIN_DIR}/ubuntuhybrid-daemon" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${REPO_ROOT}/backend\${PYTHONPATH:+:\$PYTHONPATH}"
exec python3 -m ubuntuhybrid.server "\$@"
EOF
chmod 755 "${BIN_DIR}/ubuntuhybrid-daemon"

cat > "${BIN_DIR}/ubuntuhybrid-gui" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${REPO_ROOT}/backend\${PYTHONPATH:+:\$PYTHONPATH}"
exec python3 -m ubuntuhybrid.gui "\$@"
EOF
chmod 755 "${BIN_DIR}/ubuntuhybrid-gui"

cp "${REPO_ROOT}/assets/ubuntuhybridai.svg" "${ICON_DIR}/ubuntuhybridai.svg"
sed "s|^Exec=.*|Exec=${BIN_DIR}/ubuntuhybrid-gui|" "${REPO_ROOT}/assets/ubuntuhybridai.desktop" > "${APP_DIR}/ubuntuhybridai.desktop"
chmod 644 "${APP_DIR}/ubuntuhybridai.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APP_DIR" 2>/dev/null || true
fi

echo "Installed UbuntuHybridAI CLI & Desktop Launcher:"
echo "  CLI    : ${BIN_DIR}/ubuntuhybrid (alias: uh)"
echo "  Daemon : ${BIN_DIR}/ubuntuhybrid-daemon"
echo "  GUI    : ${BIN_DIR}/ubuntuhybrid-gui"
echo "  Desktop: ${APP_DIR}/ubuntuhybridai.desktop"
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
  echo ""
  echo "Note: Add ~/.local/bin to your PATH in ~/.bashrc:"
  echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
fi
