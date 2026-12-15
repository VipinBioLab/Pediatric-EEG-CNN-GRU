#!/usr/bin/env bash
# One-time environment setup (needs internet for pip).
#
#   bash setup_env.sh                          # creates ./.venv with python3 -m venv
#   VENV=/path/to/existing/venv bash setup_env.sh   # reuse an existing venv that already has PyTorch
#
# Writes activate_env.sh, which the other scripts source.
set -euo pipefail
cd "$(dirname "$0")"
VENV=${VENV:-$PWD/.venv}
if [ ! -f "$VENV/bin/activate" ]; then
    echo "Creating virtual environment in $VENV"
    python3 -m venv "$VENV"
fi
echo "source \"$VENV/bin/activate\"" > activate_env.sh
source activate_env.sh
python -m pip install --upgrade pip
python -c "import torch" 2>/dev/null || python -m pip install torch   # install the CUDA build that matches your driver if needed
python -m pip install -r requirements.txt
python - <<'PY'
import torch, mne, sklearn, numpy, optuna
print("PyTorch", torch.__version__, "| CUDA build", torch.version.cuda, "| MNE", mne.__version__,
      "| scikit-learn", sklearn.__version__, "| NumPy", numpy.__version__, "| Optuna", optuna.__version__)
print("GPU visible:", torch.cuda.is_available())
PY
echo "Environment ready (activate_env.sh points to $VENV)."
