C=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=$HOME/RoboFactory_rx/robofactory
export PATH="$HOME/miniconda3/envs/robofactory/bin:$PATH" PYTHONPATH="$HOME/RoboFactory_rx:$R/policy/Diffusion-Policy"
export RF_RENDER_BACKEND=cpu RF_POLICY_DEVICE=cuda:0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
source "$HOME/rf_vk/env.sh"
cd "$R"
OUT=$HOME/rf_logs/intent-${INTENT_TASK:-stack}
mkdir -p "$OUT"
