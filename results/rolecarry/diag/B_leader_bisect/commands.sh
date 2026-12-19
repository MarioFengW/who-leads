cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for f in none side quant noalign c gain side,quant,noalign,c,gain; do
  uv run --extra rolecarry python results/rolecarry/diag/B_leader_bisect/leader_bisect.py $f lazy0.9 results/rolecarry/diag/B_leader_bisect/bis_$f.json >> results/rolecarry/diag/B_leader_bisect/bisect.log 2>&1
done
echo DONE >> results/rolecarry/diag/B_leader_bisect/bisect.log
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
while ! grep -q DONE results/rolecarry/diag/B_leader_bisect/bisect.log; do sleep 20; done
run() { uv run --extra rolecarry python results/rolecarry/diag/B_leader_bisect/leader_bisect2.py none lazy0.9 results/rolecarry/diag/B_leader_bisect/b2_$1.json "$2" >> results/rolecarry/diag/B_leader_bisect/bisect2.log 2>&1; }
run nonoise '{"style": {"noise_rate": 0}}'
run nodelay '{"style": {"delay": [0, 0]}}'
run nodrag '{"route_p": [0.5, 0.5, 0.0]}'
run simple '{"partner_kw": {"p_single": 1.0, "p_mind": 0.0, "p_redraw_dec": 0.0}}'
run all '{"style": {"noise_rate": 0, "delay": [0, 0]}, "route_p": [1.0, 0.0, 0.0], "partner_kw": {"p_single": 1.0, "p_mind": 0.0, "p_redraw_dec": 0.0}}'
echo DONE >> results/rolecarry/diag/B_leader_bisect/bisect2.log
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
run() { uv run --extra rolecarry python results/rolecarry/diag/B_leader_bisect/leader_bisect2.py $1 lazy0.9 results/rolecarry/diag/B_leader_bisect/b3_$1.json "$2" >> results/rolecarry/diag/B_leader_bisect/bisect3.log 2>&1; }
run noalign,gain '{}'
run noalign,c '{}'
run noalign,side '{}'
run noalign,quant '{}'
run noalign '{"style": {"noise_rate": 0, "delay": [0, 0]}, "route_p": [1.0, 0.0, 0.0], "partner_kw": {"p_single": 1.0, "p_mind": 0.0, "p_redraw_dec": 0.0}}'
echo DONE >> results/rolecarry/diag/B_leader_bisect/bisect3.log
