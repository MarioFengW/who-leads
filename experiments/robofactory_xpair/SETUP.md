# RoboFactory cross-pairing test (LiftBarrier, per-arm Diffusion Policy)

Question: RoboFactory trains one diffusion policy per arm from the same joint demos. If each arm is
trained twice with different seeds (A, B), does a crossed pair (A0+B1, B0+A1) work as well as the
pairs that were trained together (A0+A1, B0+B1)? A big drop means the arms lean on shared habits.

## Setup (WSL2, no sudo, no NVIDIA Vulkan in WSL)
1. `git clone https://github.com/MARS-EAI/RoboFactory ~/RoboFactory` (tested at 218216f),
   `git apply robofactory.patch` inside it.
2. `conda create -n robofactory python=3.9`, `pip install -r robofactory/requirements.txt`, `pip install -e .`,
   `python script/download_assets.py`.
3. CPU Vulkan: `apt-get download libvulkan1 mesa-vulkan-drivers`, `dpkg-deb -x` into `~/rf_vk/root`,
   point an ICD json at `libvulkan_lvp.so`, and build `strip_ext.c` as a Vulkan layer (it drops
   `VK_KHR_external_semaphore_fd`, which lavapipe lacks and SAPIEN only needs for CUDA interop; the
   layer manifest advertises that extension so the loader lets the request through). See `~/rf_vk/env.sh`.
4. Data: official `FACEONG/RoboFactory_Dataset` LiftBarrier (150 demos) -> `parse_h5_to_pkl_multi.py`
   -> `parse_pkl_to_zarr_dp.py --agent_id 0/1`.

## Patch (robofactory.patch)
- `RF_RENDER_BACKEND` env var lets planner/eval render on CPU.
- `eval_multi_dp.py --ckpt-dirs a,b` loads each arm's checkpoint from a different folder (cross pairs).
- `eval_multi_dp.py --fast`: no video, and intermediate sim steps inside each TOPP segment skip camera
  rendering. Their observations are thrown away by the original loop anyway, so the actions and the
  success check are unchanged; it is ~8x faster on CPU rendering.

## Scripts
- `train_one.sh <agent> <seed>`: same Hydra args as `train.sh` (300 epochs), wandb off, no resume,
  checkpoint folder renamed to `..._seed<seed>`.
- `train_all.sh`: seeds A=100, B=200 for both arms.
