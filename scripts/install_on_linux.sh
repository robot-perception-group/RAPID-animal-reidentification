#!/usr/bin/env bash
# ---------------------------------------------------
# RAPID Linux installer
#
# Downloads a standalone uv into tools/uv and lets uv install Python and
# RAPID into .venv, exactly as pinned in uv.lock. Needs no system Python,
# pip, git or compiler; only curl or wget, and tar.
#
#   ./install_on_linux.sh          RAPID with its screens (the normal install)
#   ./install_on_linux.sh --core   the core alone, e.g. for an edge device
# ---------------------------------------------------

# The uv release the installer downloads (the same as in the CI workflows),
# and the Python version uv installs for RAPID.
UV_VERSION="0.13.6"
PYTHON_VERSION="3.13"

fail() { echo "❌ $1"; exit 1; }

CORE=0
case "${1:-}" in
    "") ;;
    --core) CORE=1 ;;
    *) fail "Unknown option: $1 (the only option is --core)" ;;
esac

# Step 0: Move to the repository root (the parent of this script's folder)
cd "$(dirname "$0")/.." || fail "Failed to move to the repository root"
REPO_DIR="$(pwd)"
echo "Working directory (repo root): $REPO_DIR"

# Step 1: Download uv
UV_DIR="$REPO_DIR/tools/uv"
UV_BIN="$UV_DIR/uv"
if [ -x "$UV_BIN" ]; then
    echo "[Step 1] uv already present."
else
    case "$(uname -m)" in
        x86_64) UV_TARGET="x86_64-unknown-linux-gnu" ;;
        aarch64 | arm64) UV_TARGET="aarch64-unknown-linux-gnu" ;;
        *) fail "No uv download for this processor: $(uname -m)" ;;
    esac
    URL="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$UV_TARGET.tar.gz"
    echo "[Step 1] Downloading uv $UV_VERSION..."
    mkdir -p "$UV_DIR" || fail "Failed to create $UV_DIR"
    if command -v curl >/dev/null 2>&1; then
        curl --fail --location --silent --show-error "$URL" | tar -xz -C "$UV_DIR" --strip-components=1
    elif command -v wget >/dev/null 2>&1; then
        wget --quiet --output-document=- "$URL" | tar -xz -C "$UV_DIR" --strip-components=1
    else
        fail "Neither curl nor wget is installed; install one of them and run this script again."
    fi
    [ -x "$UV_BIN" ] || fail "Failed to download uv. Check the internet connection."
    echo "uv ready."
fi

# Step 2: Install Python and RAPID into .venv.
# --locked: the versions of uv.lock, nothing else. --no-dev: without the
# developer tools. --managed-python: a Python of uv's own, never the system's.
EXTRAS=(--extra gui)
[ "$CORE" = 1 ] && EXTRAS=()
echo "[Step 2] Installing Python $PYTHON_VERSION and RAPID into .venv..."
"$UV_BIN" sync --locked --no-dev "${EXTRAS[@]}" --python "$PYTHON_VERSION" --managed-python \
    || fail "Failed to install RAPID."

# Step 3: Shortcut to the start screen, in the applications menu and, if
# there is one, on the desktop.
if [ "$CORE" = 0 ]; then
    echo "[Step 3] Creating the shortcut \"RAPID\"..."
    APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    DESKTOP_FILE="$APPS_DIR/rapid.desktop"
    mkdir -p "$APPS_DIR" && cat > "$DESKTOP_FILE" <<DESKTOP
[Desktop Entry]
Type=Application
Name=RAPID
Comment=RAPID start screen
Exec="$REPO_DIR/.venv/bin/RAPID-GUI"
Path=$REPO_DIR
Terminal=false
Categories=Science;
DESKTOP
    if [ -f "$DESKTOP_FILE" ]; then
        chmod +x "$DESKTOP_FILE"
        DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
        if [ -d "$DESKTOP_DIR" ] && [ "$DESKTOP_DIR" != "$HOME" ]; then
            cp "$DESKTOP_FILE" "$DESKTOP_DIR/RAPID.desktop" && chmod +x "$DESKTOP_DIR/RAPID.desktop"
            # GNOME starts a desktop file only once it is marked as trusted.
            command -v gio >/dev/null 2>&1 \
                && gio set "$DESKTOP_DIR/RAPID.desktop" metadata::trusted true 2>/dev/null
        fi
    else
        echo "The shortcut could not be created; start RAPID with: $REPO_DIR/.venv/bin/RAPID-GUI"
    fi
fi

echo "✅ Installation completed successfully!"
if [ "$CORE" = 1 ]; then
    echo "To start RAPID: source .venv/bin/activate, then RAPID"
else
    echo "To start RAPID: the RAPID shortcut (applications menu or desktop), or"
    echo "source .venv/bin/activate, then RAPID-GUI (start screen) or RAPID (no window)"
fi
exit 0
