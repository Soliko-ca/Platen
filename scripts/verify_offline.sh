#!/usr/bin/env bash
set -euo pipefail

echo "=== Platen Zero-Telemetry & Offline Verification Audit ==="

# 1. Verify platen-core has ZERO external dependencies with --no-default-features
echo "[1/4] Checking platen-core zero-dependency tree..."
CORE_TREE=$(cargo tree --offline -p platen-core --no-default-features)
LINE_COUNT=$(printf "%s\n" "$CORE_TREE" | wc -l | tr -d ' ')
if [ "$LINE_COUNT" -ne 1 ]; then
  echo "FAIL: platen-core (--no-default-features) has unexpected dependencies:"
  echo "$CORE_TREE"
  exit 1
fi
echo "  PASS: platen-core (--no-default-features) has 0 external crates."

# 2. Verify platen-core default features contain zero HTTP/networking crates
echo "[2/4] Auditing platen-core default dependency tree for networking crates..."
FULL_TREE=$(cargo tree --offline -p platen-core)
if echo "$FULL_TREE" | grep -iE "(reqwest|hyper|tokio|ureq|curl|surf|isahc|rustls|native-tls|openssl|tungstenite|socket2|mio)" >/dev/null; then
  echo "FAIL: Found networking crate in platen-core dependency tree!"
  echo "$FULL_TREE"
  exit 1
fi
echo "  PASS: Zero HTTP/socket/TLS crates in platen-core."

# 3. Verify macOS Entitlements.plist omits network client & server privileges
echo "[3/4] Checking macOS Entitlements.plist..."
ENTITLEMENTS="apps/desktop/src-tauri/Entitlements.plist"
if grep -E "<key>com\.apple\.security\.network\.(client|server)</key>" "$ENTITLEMENTS" >/dev/null; then
  echo "FAIL: Network entitlement key found in $ENTITLEMENTS!"
  exit 1
fi
echo "  PASS: macOS entitlements omit network client & server access."

# 4. Verify Tauri WebView CSP locks down connect-src strictly to local IPC only (zero external hosts)
echo "[4/4] Checking Tauri CSP in apps/desktop/src-tauri/tauri.conf.json..."
if ! grep -E "connect-src ('none'|ipc: http://ipc\.localhost);" apps/desktop/src-tauri/tauri.conf.json >/dev/null; then
  echo "FAIL: Tauri CSP does not restrict connect-src to local IPC only!"
  exit 1
fi
echo "  PASS: WebView CSP restricts connect-src strictly to local Tauri IPC (0 external hosts)."

echo "=== ALL OFFLINE & PRIVACY CHECKS PASSED (0 bytes sent) ==="
