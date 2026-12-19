#!/bin/bash
# Render the chosen traced episodes (2x real time: 2 decisions per frame at 25 fps).
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
D=results/rolecarry/diag/F_trace
r() { uv run --extra rolecarry --group dev python scripts/rolecarry/trace.py render $D/$1.npz --out $D/videos/$2.mp4 > $D/videos/$2.log 2>&1; }
r skip08/E_rep3_rev/ep0036 01_rev_skip08_stall_k36 &
r skip08/geo/ep0036 02_geo_skip08_k36 &
r skip08_stoch/E_rep3_rev/ep0036 03_rev_stoch_skip08_nohold_k36 &
r skip08/E_rep3_rev/ep0012 04_rev_skip08_success_k12 &
r skip0/E_rep3_rev/ep0027 05_rev_skip0_detach_k27 &
r skip0/E_rep3_rev/ep0018 06_rev_skip0_collision_k18 &
r skip0/geo/ep0018 07_geo_skip0_k18 &
r skip0/E_rep3_rev/ep0011 08_rev_skip0_success_k11 &
r skip0/E_rep3/ep0013 09_rep3_skip0_farstall_k13 &
wait
echo done > $D/videos/DONE
# F ablation: F_cur_cg_hold on the scene of 01/02, and one real-start scene mean vs sampled
r F_skip08/F_cur_cg_hold/ep0036 10_cghold_skip08_k36 &
r F_skip0/F_cur_cg_hold/ep0003 11_cghold_skip0_det_detach_k3 &
r F_skip0_stoch/F_cur_cg_hold/ep0003 12_cghold_skip0_stoch_k3 &
wait
# G_anneal (std annealed): the scene of 11/12 from the real start, and a collision
r G_skip0/G_anneal/ep0003 13_ganneal_skip0_k3 &
r G_skip0/G_anneal/ep0002 14_ganneal_skip0_collision_k2 &
wait
