#!/usr/bin/env bash
# One-time setup on Stanford FarmShare (run on a login node, e.g. after `ssh <sunetid>@login.farmshare.stanford.edu`).
#
#   bash scripts/farmshare_setup.sh
#
# What it does
#   * Puts the Python environment and every large download (model weights,
#     Hugging Face cache) in your scratch space, because home directories have
#     a small quota and the models need about 90 GB.
#   * Creates ~/.olmo_env, which you `source` at the start of every session.
#
# Clone the repository into scratch first, so data/ also lands there:
#   cd /farmshare/user_data/$USER && git clone https://github.com/sherylchenn/olmo3-safety-posttraining.git
#
# Scratch space is not backed up, and files untouched for 90 days are deleted.
# Push code to GitHub and copy results/ somewhere safe when you finish.
set -euo pipefail

SCRATCH="/farmshare/user_data/${USER}"
if [ ! -d "$SCRATCH" ]; then
  echo "Scratch folder $SCRATCH not found. Check the FarmShare docs for the current scratch path and edit this script."
  exit 1
fi
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# Keep your scratch folder private: it will hold model answers, your
# Hugging Face token and the labeling keys.
chmod 700 "$SCRATCH"
mkdir -p "$SCRATCH/hf_cache" "$SCRATCH/venvs" "$SCRATCH/tmp"
python3 --version
python3 -m venv "$SCRATCH/venvs/olmo"
# shellcheck disable=SC1091
source "$SCRATCH/venvs/olmo/bin/activate"
pip install --upgrade pip
TMPDIR="$SCRATCH/tmp" pip install -r "$REPO_DIR/requirements-lock.txt"
pip install -e "$REPO_DIR"

cat > "$HOME/.olmo_env" <<EOF
# Source this at the start of every FarmShare session:  source ~/.olmo_env
source "$SCRATCH/venvs/olmo/bin/activate"
export HF_HOME="$SCRATCH/hf_cache"
export TMPDIR="$SCRATCH/tmp"
cd "$REPO_DIR"
# No API keys are needed: every model runs locally on the GPU.
EOF
chmod 600 "$HOME/.olmo_env"

# Reuse an existing Hugging Face login: the token normally lives in
# ~/.cache/huggingface/token, but HF_HOME now points to scratch.
OLD_TOKEN="$HOME/.cache/huggingface/token"
NEW_TOKEN="$SCRATCH/hf_cache/token"
if [ -f "$OLD_TOKEN" ] && [ ! -f "$NEW_TOKEN" ]; then
  cp "$OLD_TOKEN" "$NEW_TOKEN" && chmod 600 "$NEW_TOKEN"
  echo "Copied your existing Hugging Face token into the new cache (not printed)."
fi

echo
echo "Done. Next:"
echo "  1. source ~/.olmo_env"
echo "  2. hf auth whoami             (should print your username; if not: hf auth login)"
echo "  3. Ask for a GPU and run the check (see README, 'Running on FarmShare'):"
echo "       srun --partition=gpu --qos=gpu --gres=gpu:1 --mem=64G --cpus-per-task=8 --time=02:00:00 --pty bash"
echo "       source ~/.olmo_env && python scripts/00_check_env.py"
