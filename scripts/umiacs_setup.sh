#!/bin/bash
# One-time (idempotent) UMIACS setup for the SibylKV overlap sweeps. Run on a login node from the repo:
#
#   bash scripts/umiacs_setup.sh check     # storage/quota report only; installs nothing
#   bash scripts/umiacs_setup.sh install   # venv (skipped if requirements unchanged) + model (skipped if cached)
#
# Paths come from scripts/umiacs_env.sh (separate venv + HF cache; nothing shared with other projects).
set -euo pipefail
MODE=${1:-check}
. "$(dirname "$0")/umiacs_env.sh"
ENV_NEED_GB=${ENV_NEED_GB:-8}       # torch + CUDA wheels + transformers, installed
MODEL_NEED_GB=${MODEL_NEED_GB:-4}   # Qwen2.5-1.5B bf16 safetensors ~3.1 GB
MARGIN_GB=${MARGIN_GB:-3}           # results, logs, headroom
# Per-user quota on the home filesystem. On UMIACS class homes `df` shows the whole shared 30 TB
# filesystem and `quota` prints nothing, so free space = quota - what is already in $HOME.
# Set to 0 only where df really reflects your own limit.
QUOTA_GB=${SIBYL_QUOTA_GB:-30}
REQ="$SIBYL_HOME/requirements.txt"
PY="$SIBYL_ENV/bin/python"

say() { echo "[$(date +%H:%M:%S)] $*"; }
gb() { awk -v k="$1" 'BEGIN { printf "%.1f", k / 1048576 }'; }

storage_report() {
    say "storage"
    echo "  home: $HOME"
    df -h "$HOME" | sed 's/^/  /'
    (quota -s 2>/dev/null || quota 2>/dev/null) | sed 's/^/  quota: /' || true
    for d in "$SIBYL_ENV" "$SIBYL_HF_HOME" "$SIBYL_HOME"; do
        [ -e "$d" ] && echo "  $(du -sh "$d" 2>/dev/null | cut -f1)	$d" || echo "  (absent)	$d"
    done
    echo "  largest entries in home (read-only listing):"
    { du -sh "$HOME"/* "$HOME"/.[!.]* 2>/dev/null || true; } | sort -h | tail -6 | sed 's/^/    /'
    df -h /tmp | tail -1 | sed 's/^/  \/tmp (this node only): /'
}

HOME_USED_KB=""
avail_kb() {   # min(df free, quota - du $HOME)
    local df_kb q_kb
    df_kb=$(df -Pk "$HOME" | awk 'NR==2 {print $4}')
    if [ "$QUOTA_GB" -gt 0 ]; then
        [ -n "$HOME_USED_KB" ] || HOME_USED_KB=$(du -sk "$HOME" 2>/dev/null | cut -f1 || echo 0)
        q_kb=$(( QUOTA_GB * 1048576 - HOME_USED_KB ))
        [ "$q_kb" -lt "$df_kb" ] && df_kb=$q_kb
    fi
    echo "$df_kb"
}

env_ok() {
    [ -x "$PY" ] && [ -f "$SIBYL_ENV/.sibylkv-req.sha256" ] \
        && [ "$(cat "$SIBYL_ENV/.sibylkv-req.sha256")" = "$(sha256sum "$REQ" | cut -d' ' -f1)" ]
}

model_ok() {
    [ -x "$PY" ] && "$PY" - "$SIBYL_MODEL" <<'PYEOF' >/dev/null 2>&1
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_files_only=True)
PYEOF
}

need_gb() {
    local need=$MARGIN_GB
    env_ok || need=$((need + ENV_NEED_GB))
    model_ok || need=$((need + MODEL_NEED_GB))
    echo "$need"
}

storage_report
# measure once here: avail_kb runs inside $(...) subshells, which can't set this for later lines
[ "$QUOTA_GB" -gt 0 ] && HOME_USED_KB=$(du -sk "$HOME" 2>/dev/null | cut -f1 || echo 0)
NEED=$(need_gb)
AVAIL=$(gb "$(avail_kb)")
say "venv: $(env_ok && echo "ready ($SIBYL_ENV)" || echo "needs install (~${ENV_NEED_GB} GB)")"
say "model $SIBYL_MODEL: $(model_ok && echo "cached in $SIBYL_HF_HOME" || echo "needs download (~${MODEL_NEED_GB} GB)")"
[ "$QUOTA_GB" -gt 0 ] && say "home uses $(gb "$HOME_USED_KB") GB of a ${QUOTA_GB} GB quota (SIBYL_QUOTA_GB)"
say "space needed incl. ${MARGIN_GB} GB margin: ${NEED} GB; available: ${AVAIL} GB"
if awk -v a="$AVAIL" -v n="$NEED" 'BEGIN { exit !(a < n) }'; then
    say "NOT ENOUGH SPACE for the install. Options: point SIBYL_ENV / SIBYL_HF_HOME at a filesystem"
    say "with room (e.g. a class project directory), or free space you own (pip cache: ~/.cache/pip)."
fi
if [ "$MODE" = check ]; then
    say "check only; nothing was installed."
    exit 0
fi
[ "$MODE" = install ] || { echo "usage: $0 check|install"; exit 2; }
# one install at a time (two concurrent pip installs into one venv can corrupt it); node-local lock
exec 9>"/tmp/sibylkv-setup-$USER.lock"
flock -n 9 || { echo "another umiacs_setup.sh install is already running on this node" >&2; exit 1; }
if awk -v a="$AVAIL" -v n="$NEED" 'BEGIN { exit !(a < n) }' && [ "${SIBYL_FORCE:-0}" != 1 ]; then
    echo "not enough space (${AVAIL} GB < ${NEED} GB). Free space, or point SIBYL_ENV/SIBYL_HF_HOME" \
         "elsewhere, or SIBYL_FORCE=1 to override." >&2
    exit 1
fi

if env_ok; then
    say "venv up to date; not rebuilding"
else
    sibyl_load_python
    say "building venv with $(command -v python3) ($(python3 --version))"
    [ -d "$SIBYL_ENV" ] || python3 -m venv "$SIBYL_ENV"
    "$PY" -m pip install --no-cache-dir --upgrade pip
    "$PY" -m pip install --no-cache-dir -r "$REQ" huggingface_hub
    "$PY" -m pip freeze > "$SIBYL_ENV/requirements.lock"
    sha256sum "$REQ" | cut -d' ' -f1 > "$SIBYL_ENV/.sibylkv-req.sha256"
    say "venv ready; exact versions in $SIBYL_ENV/requirements.lock"
fi

if model_ok; then
    say "model already cached; not downloading"
else
    say "downloading $SIBYL_MODEL into $SIBYL_HF_HOME"
    "$PY" - "$SIBYL_MODEL" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "*.txt"]))
PYEOF
fi

say "import timing on this node (compute-node timing is printed in each job log)"
TIMEFORMAT="  import torch+transformers: %R s"
for i in 1 2; do time "$PY" -c "import torch, transformers"; done
say "CPU tests"
cd "$SIBYL_HOME" && "$PY" -m pytest -q tests
storage_report
say "setup done"
