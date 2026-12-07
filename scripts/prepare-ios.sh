#!/usr/bin/env bash
set -euo pipefail

# Prepares the Tauri v2 iOS Xcode project (`apps/kadan/src-tauri/gen/apple/`)
# with opaque App Store-compliant icons and merged Info.ios.plist permissions.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="${ROOT_DIR}/apps/kadan"
TAURI_DIR="${APP_DIR}/src-tauri"
GEN_APPLE="${TAURI_DIR}/gen/apple"

export PATH="${HOME}/.cargo/bin:${PATH}"

echo "==> Building embedded frontend..."
npm --prefix "${ROOT_DIR}/services/frontend" run build

PYTHON="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi
if ! "${PYTHON}" -c "import PIL" 2>/dev/null && command -v uv >/dev/null 2>&1; then
  PIL_PYTHON=(uv run --with pillow python)
else
  PIL_PYTHON=("${PYTHON}")
fi

if command -v tauri >/dev/null 2>&1; then
  TAURI_CMD=(tauri)
else
  TAURI_CMD=(cargo tauri)
fi

if [[ ! -d "${GEN_APPLE}/kadan.xcodeproj" ]] || grep -q "npm run -- tauri" "${GEN_APPLE}/project.yml" 2>/dev/null; then
  echo "==> Initializing Tauri iOS Xcode project..."
  rm -rf "${GEN_APPLE}"
  (cd "${APP_DIR}" && "${TAURI_CMD[@]}" ios init --ci)
fi

# Ensure Xcode GUI builds have Homebrew & Cargo on PATH when invoking tauri xcode-script.
if ! grep -q 'HOME/.cargo/bin' "${GEN_APPLE}/project.yml" 2>/dev/null; then
  "${PYTHON}" - "${GEN_APPLE}/project.yml" <<'PY'
import sys
from pathlib import Path

p = Path(sys.argv[1])
txt = p.read_text()
needle = "    preBuildScripts:\n      - script: |\n"
inject = '    preBuildScripts:\n      - script: |\n          export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"\n'
if needle in txt and 'HOME/.cargo/bin' not in txt:
    p.write_text(txt.replace(needle, inject, 1))
PY
  (cd "${GEN_APPLE}" && xcodegen generate)
fi

echo "==> Generating iOS app icons..."
(cd "${APP_DIR}" && "${TAURI_CMD[@]}" icon "${TAURI_DIR}/icons/ios-source-1024.png")

echo "==> Flattening iOS AppIcon PNGs to opaque RGB (required for App Store Connect)..."
"${PIL_PYTHON[@]}" - "${GEN_APPLE}/Assets.xcassets/AppIcon.appiconset" <<'PY'
import sys
from pathlib import Path
from PIL import Image

icon_dir = Path(sys.argv[1])
if not icon_dir.is_dir():
    sys.exit(0)

for png in sorted(icon_dir.glob("*.png")):
    img = Image.open(png)
    if img.mode != "RGB":
        bg = Image.new("RGB", img.size, (12, 14, 23))
        rgba = img.convert("RGBA")
        bg.paste(rgba, (0, 0), rgba)
        bg.save(png, "PNG", optimize=True)
PY

echo "==> Merging Info.ios.plist into generated Info.plist..."
"${PYTHON}" - "${TAURI_DIR}/Info.ios.plist" "${GEN_APPLE}/kadan_iOS/Info.plist" <<'PY'
import plistlib, sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
if not src.is_file() or not dst.is_file():
    sys.exit(0)

with src.open("rb") as f:
    extra = plistlib.load(f)
with dst.open("rb") as f:
    target = plistlib.load(f)

for key, val in extra.items():
    target[key] = val

with dst.open("wb") as f:
    plistlib.dump(target, f, sort_keys=True)
PY

echo "==> iOS project ready at ${GEN_APPLE}/kadan.xcodeproj"
