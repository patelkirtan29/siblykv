#!/bin/bash
# Build <project>/venv.tar: a copy of the project venv that jobs unpack onto node-local disk.
# Importing torch from a venv on /scratch took 60-950 s per process on busy nodes; from local /tmp ~2 s.
#
# Run ON A LOGIN NODE inside tmux, and stay on that node (/tmp is per node):
#   bash scripts/zaratan_stage_venv.sh /path/to/existing/venv
# First load the same Python module the original venv used (see <venv>/pyvenv.cfg), so that the
# copy's interpreter symlink points at a Python that exists on the compute nodes too.
# Re-run whenever packages change. Don't tar the scratch venv directly: small-file reads crawl.
set -euo pipefail
SRC_VENV=${1:?usage: $0 <existing venv dir>}
P=$(cd "$(dirname "$0")/.." && pwd)
B=/tmp/${USER}_sibylbuild
# `module load python` puts its own spack packages on PYTHONPATH, ahead of any venv's: they would shadow
# what we install (an old typing_extensions breaks `import torch`) and make pip skip installing them.
# The venv must be self-contained; zaratan_sweep.sbatch clears PYTHONPATH the same way.
unset PYTHONPATH
rm -rf "$B"; mkdir -p "$B"
export PIP_CACHE_DIR=$B/pipcache

echo "source venv: $(grep -E '^(home|version)' "$SRC_VENV/pyvenv.cfg" | tr '\n' ' ')"
echo "python now:  $(command -v python3) $(python3 --version)"
# Plain name==version pins straight from package metadata. `pip freeze` writes `name @ file:///...` for
# packages built from a local directory (the python module's spack-built packages, e.g. aiohttp), and that
# directory no longer exists, so pip install fails. Pins make pip fetch the same versions from PyPI.
# Only the venv's own site-packages: `module load python` also puts the module's spack-built packages on
# PYTHONPATH. Jobs load the same module, so those are available at run time without copying (or
# rebuilding them from source, which fails for old versions).
"$SRC_VENV/bin/python" - > "$B/req.txt" <<'PYEOF'
import importlib.metadata as md
import sysconfig
# Pin only the packages whose version affects results; pip resolves the rest consistently. (Pinning
# all of an older venv can be unsatisfiable, e.g. an mpmath upgraded past what sympy allows.)
KEY = {"torch", "transformers", "tokenizers", "safetensors", "huggingface-hub"}
own = sorted({sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]})
pins = {}
for d in md.distributions(path=own):
    name = d.metadata["Name"]
    if name and name.lower().replace("_", "-") in KEY:
        pins[name.lower()] = f"{name}=={d.version}"
print("\n".join(sorted(pins.values())))
PYEOF
if grep -q "@" "$B/req.txt"; then echo "unexpected URL pin in $B/req.txt:" >&2; grep "@" "$B/req.txt" >&2; exit 1; fi
echo "pinned $(wc -l < "$B/req.txt") packages (list: $B/req.txt)"
python3 -m venv "$B/venv"
"$B/venv/bin/python" -m pip install --upgrade pip
"$B/venv/bin/python" -m pip install -r "$B/req.txt" -r "$P/requirements.txt"
"$B/venv/bin/python" -m pip freeze > "$B/venv/requirements.lock"   # what was actually installed
time "$B/venv/bin/python" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
tar -C "$B" -cf "$P/venv.tar.tmp" venv && mv "$P/venv.tar.tmp" "$P/venv.tar"
rm -rf "$B"
ls -lh "$P/venv.tar"
