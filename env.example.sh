# Optional shell helper.
#
# The analysis scripts and the notebooks find whichever data copy is attached
# (Extreme SSD or USB stick) on their own and prefer the newer one; see
# src/config.py. You only need this file when you want the variables in your
# shell, or when you want to pin one specific copy.
#
# Resolution order in the code:
#   1. DATSCI_DATA_ROOT / DATSCI_RAW_ROOT if set (used by REPRODUCE.md)
#   2. DATSCI_DATA_BASE if set (contains sticky_words_rebuild/, raw/, models/)
#   3. auto-detection under /Volumes/*/datsci-data
#   4. PROJECT/data
#
# Pin a copy explicitly instead of using auto-detection:
# export DATSCI_DATA_BASE='/Volumes/256gb/datsci-data'
#
# For a fresh analysis run, point DATSCI_DATA_ROOT at a new empty directory
# instead (see REPRODUCE.md):
# export DATSCI_DATA_ROOT="$PWD/../datsci-beyond-exposure-data"
# unset DATSCI_RAW_ROOT
#
# Otherwise, source this file from the project root to export what the code
# would use:
if [ -f "./.venv/bin/python" ] && [ -f "./src/config.py" ]; then
    eval "$(.venv/bin/python - <<'PY'
import shlex
from src import config
print("export DATSCI_DATA_ROOT=" + shlex.quote(str(config.DATA_ROOT)))
print("export DATSCI_RAW_ROOT=" + shlex.quote(str(config.DATA_RAW)))
PY
)"
else
    echo "env.sh: source this file from the project root (no .venv or src/config.py here)." >&2
fi
