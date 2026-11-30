#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${1:-$(python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1],"rb"))["project"]["version"])' "${ROOT}/pyproject.toml")}"
PKGVER="${VERSION//-/.}"
PKGREL="1"
OUT_DIR="${ROOT}/dist"
STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

mkdir -p "${OUT_DIR}"
OUT_PKG="${OUT_DIR}/autum-${PKGVER}-${PKGREL}-any.pkg.tar.zst"

if command -v makepkg >/dev/null 2>&1 && [[ "$(id -u)" -ne 0 ]]; then
  SRC_TAR="${STAGE}/autum-${PKGVER}.tar.gz"
  SRC_COPY="${STAGE}/autum-${PKGVER}"
  mkdir -p "${SRC_COPY}"
  cp -r "${ROOT}/src" "${ROOT}/contrib" "${ROOT}/assets" "${ROOT}/pyproject.toml" "${ROOT}/README.md" "${SRC_COPY}/"
  find "${SRC_COPY}" -name "__pycache__" -type d -exec rm -rf {} +
  tar -C "${STAGE}" -czf "${SRC_TAR}" "autum-${PKGVER}"

  cat > "${STAGE}/PKGBUILD" <<EOF
pkgname=autum
pkgver=${PKGVER}
pkgrel=${PKGREL}
pkgdesc="Local, model-agnostic voice-first AI desktop assistant"
arch=('any')
url="https://github.com/GeneticxCln/Autum"
license=('MIT')
depends=('python' 'python-httpx' 'pipewire')
optdepends=(
  'python-numpy: 3D presence particle cloud and audio DSP'
  'pyside6: floating 3D desktop presence orb and Settings UI'
  'python-gobject: KDE KWin window control and global shortcuts'
  'ollama: local LLM and voice model runtime'
)
source=("autum-${PKGVER}.tar.gz")
sha256sums=('SKIP')

package() {
  cd "\${srcdir}/autum-${PKGVER}"
  install -dm755 "\${pkgdir}/usr/lib/autum"
  cp -r src/autum "\${pkgdir}/usr/lib/autum/"
  find "\${pkgdir}/usr/lib/autum" -name "__pycache__" -type d -exec rm -rf {} +

  install -dm755 "\${pkgdir}/usr/bin"
  cat > "\${pkgdir}/usr/bin/autum" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/usr/lib/autum\${PYTHONPATH:+:\${PYTHONPATH}}"
exec /usr/bin/python3 -m autum "\$@"
WRAPPER
  chmod 0755 "\${pkgdir}/usr/bin/autum"

  install -Dm644 contrib/autum.desktop "\${pkgdir}/usr/share/applications/autum.desktop"
  install -Dm644 assets/autum-icon.png "\${pkgdir}/usr/share/icons/hicolor/256x256/apps/autum.png"
  install -Dm644 assets/autum-orb.png "\${pkgdir}/usr/share/icons/hicolor/512x512/apps/autum.png"
  install -Dm644 contrib/autum.service "\${pkgdir}/usr/lib/systemd/user/autum.service"
}
EOF

  (
    cd "${STAGE}"
    PKGEXT='.pkg.tar.zst' makepkg -f --nodeps --skipchecksums
  )
  cp "${STAGE}/autum-${PKGVER}-${PKGREL}-any.pkg.tar.zst" "${OUT_PKG}"
else
  # Cross-distro fallback (e.g. Ubuntu CI runner without makepkg): assemble standard pacman .pkg.tar.zst
  PKG="${STAGE}/pkgroot"
  mkdir -p \
    "${PKG}/usr/lib/autum" \
    "${PKG}/usr/bin" \
    "${PKG}/usr/share/applications" \
    "${PKG}/usr/share/icons/hicolor/256x256/apps" \
    "${PKG}/usr/share/icons/hicolor/512x512/apps" \
    "${PKG}/usr/lib/systemd/user"

  cp -r "${ROOT}/src/autum" "${PKG}/usr/lib/autum/"
  find "${PKG}/usr/lib/autum" -name "__pycache__" -type d -exec rm -rf {} +

  cat > "${PKG}/usr/bin/autum" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/usr/lib/autum${PYTHONPATH:+:${PYTHONPATH}}"
exec /usr/bin/python3 -m autum "$@"
WRAPPER
  chmod 0755 "${PKG}/usr/bin/autum"

  install -m 0644 "${ROOT}/contrib/autum.desktop" "${PKG}/usr/share/applications/autum.desktop"
  install -m 0644 "${ROOT}/assets/autum-icon.png" "${PKG}/usr/share/icons/hicolor/256x256/apps/autum.png"
  install -m 0644 "${ROOT}/assets/autum-orb.png" "${PKG}/usr/share/icons/hicolor/512x512/apps/autum.png"
  install -m 0644 "${ROOT}/contrib/autum.service" "${PKG}/usr/lib/systemd/user/autum.service"

  INSTALLED_BYTES="$(du -sb "${PKG}/usr" | awk '{print $1}')"
  BUILDDATE="$(date +%s)"

  cat > "${PKG}/.PKGINFO" <<EOF
pkgname = autum
pkgbase = autum
pkgver = ${PKGVER}-${PKGREL}
pkgdesc = Local, model-agnostic voice-first AI desktop assistant
url = https://github.com/GeneticxCln/Autum
builddate = ${BUILDDATE}
packager = GeneticxCln <https://github.com/GeneticxCln/Autum>
size = ${INSTALLED_BYTES}
arch = any
license = MIT
depend = python
depend = python-httpx
depend = pipewire
optdepend = python-numpy: 3D presence particle cloud and audio DSP
optdepend = pyside6: floating 3D desktop presence orb and Settings UI
optdepend = python-gobject: KDE KWin window control and global shortcuts
optdepend = ollama: local LLM and voice model runtime
EOF

  (
    cd "${PKG}"
    if command -v bsdtar >/dev/null 2>&1; then
      LANG=C bsdtar -czf .MTREE --format=mtree \
        --options='!all,use-set,type,uid,gid,mode,time,size,md5,sha256,link' \
        .PKGINFO usr
      LANG=C bsdtar -cf - .PKGINFO .MTREE usr | zstd -19 -T0 -o "${OUT_PKG}"
    else
      tar --owner=0 --group=0 -cf - .PKGINFO usr | zstd -19 -T0 -o "${OUT_PKG}"
    fi
  )
fi

echo "Built ${OUT_PKG}"
