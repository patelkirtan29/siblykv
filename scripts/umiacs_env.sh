# Sourced by umiacs_setup.sh and umiacs_sweep.sbatch so both agree on paths. Override any of these by
# exporting it before running/submitting (sbatch passes your environment through by default).
# Everything is project-specific: nothing here touches another project's venv or HF cache.
: "${SIBYL_HOME:=$HOME/sibylkv}"                          # repo checkout
: "${SIBYL_ENV:=$HOME/.venvs/sibylkv}"                    # this project's venv
: "${SIBYL_HF_HOME:=$HOME/.cache/sibylkv-hf}"             # this project's Hugging Face cache
: "${SIBYL_PY_MODULE:=Python3/3.11.11}"                   # module the venv is built with
: "${SIBYL_MODEL:=Qwen/Qwen2.5-1.5B-Instruct}"
export SIBYL_HOME SIBYL_ENV SIBYL_HF_HOME SIBYL_PY_MODULE SIBYL_MODEL
export HF_HOME="$SIBYL_HF_HOME"

sibyl_load_python() {   # module scripts often reference unset variables, so relax `set -u` around them
    local had_u=0; case $- in *u*) had_u=1; set +u ;; esac
    if ! type module >/dev/null 2>&1; then
        for f in /etc/profile.d/modules.sh /usr/share/Modules/init/bash /etc/profile.d/lmod.sh; do
            [ -f "$f" ] && . "$f" && break
        done
    fi
    module load "$SIBYL_PY_MODULE"
    [ "$had_u" = 1 ] && set -u
    return 0
}
