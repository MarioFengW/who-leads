# source this on the Vast box before running anything
source ~/rfenv/bin/activate
export RF=$HOME/RoboFactory/robofactory RF_RENDER_BACKEND=gpu RF_PY_BIN=$HOME/rfenv/bin HYDRA_FULL_ERROR=1
export RF_NO_VK=1   # native Vulkan: skip the PC's lavapipe workaround
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2  # boxes expose 100+ cores; unpinned BLAS threads thrash
export STRIP=1  # train_one.sh: strip optimizer state from finished checkpoints (80 GB disk)
