#!/bin/bash

set -e

CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/scratch/$USER/conda-envs/montezuma}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== Noisy-TV HPC setup (conda) ==="
echo "Project:   $PROJECT_DIR"
echo "Conda env: $CONDA_ENV_PREFIX  (python $PYTHON_VERSION)"
echo ""

if [ -f /usr/etc/profile.d/conda.sh ]; then
    source /usr/etc/profile.d/conda.sh
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    echo "ERROR: conda not found -- run this on the login node where (base) is active." >&2
    exit 1
fi

conda create -y -p "$CONDA_ENV_PREFIX" -c conda-forge "python=$PYTHON_VERSION"
conda activate "$CONDA_ENV_PREFIX"

pip install --upgrade pip wheel

TORCH_CUDA_TAG="${TORCH_CUDA_TAG:-cu128}"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
echo ">>> installing torch==${TORCH_VERSION} (${TORCH_CUDA_TAG}) -- the tag must be <= the node's nvidia-smi CUDA version"
pip install "torch==${TORCH_VERSION}" --index-url "https://download.pytorch.org/whl/${TORCH_CUDA_TAG}"

REQS_NOTORCH="$(mktemp)"
grep -vE '^(torch==|--extra-index-url)' "$PROJECT_DIR/requirements.txt" > "$REQS_NOTORCH"
pip install -r "$REQS_NOTORCH"
rm -f "$REQS_NOTORCH"

echo ""
echo "=== Verification (login node -- no GPU here) ==="
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA build:', torch.version.cuda)"
python -c "import gymnasium; print('Gymnasium:', gymnasium.__version__)"
python -c "import ale_py; print('ale-py:', ale_py.__version__)"
python -c "import numpy; print('numpy:', numpy.__version__)"
echo ""
echo "=== Setup complete ==="
echo "The slurm run scripts activate this env automatically (same CONDA_ENV_PREFIX default)."
echo "Manual activate:  conda activate $CONDA_ENV_PREFIX"
