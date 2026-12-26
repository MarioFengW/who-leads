"""Plot the first 20 decisions of one completed Lift Barrier trace."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report import read, height_gap

path = Path(sys.argv[1])
rows = read(path)[:120]
x = [r['sub'] for r in rows]
fig, axes = plt.subplots(3, 1, figsize=(9, 6.3), sharex=True)
fig.subplots_adjust(left=.13, right=.96, top=.84, bottom=.15, hspace=.24)
fig.text(.13,.935,'Lift Barrier   /   '+path.stem.replace('_',' · '), size=17, weight='bold')
fig.text(.13,.89,'Vanilla DP  •  CPU replay  •  first 20 decisions or until success',color='#485767')
for i, color in enumerate(['#13766e','#cc551c']):
    arm = [r['arms'][i] for r in rows]
    axes[0].plot(x,[a['cmd'] for a in arm],c=color,lw=2,label=f'Arm {i}')
    axes[1].plot(x,[1000*a['distance'] for a in arm],c=color,lw=2)
    axes[1].scatter([t for t,a in zip(x,arm) if a['grasp']],
                    [1000*a['distance'] for a in arm if a['grasp']],color=color,s=24,zorder=4)
axes[2].plot(x,[1000*r['xyz'][2] for r in rows],color='#374e84',lw=2,label='Barrier height')
axes[2].plot(x,[height_gap(r) for r in rows],color='#915494',lw=2,label='Handle height difference')
axes[2].axhline(150,color='#596474',ls=':',label='Success threshold')
for ax, label in zip(axes,['Gripper\ncommand','Distance to\nhandle (mm)','Height\n(mm)']):
    ax.set_ylabel(label,rotation=0,ha='right',va='center',labelpad=12,size=9)
    ax.grid(axis='y',alpha=.18)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=5,labelsize=9)
    ax.set_xlim(1,x[-1])
axes[0].legend(frameon=False,ncol=2,loc='upper right')
axes[2].legend(framealpha=1,edgecolor='white',fontsize=8,loc='upper left')
axes[2].set_xlabel('Executed sub-action')
fig.text(.13,.028,'Dots show samples passing the two-finger grasp test. Gripper commands range from +1 (open) to −1 (closed).',size=9)
fig.savefig(sys.argv[2],dpi=145)
