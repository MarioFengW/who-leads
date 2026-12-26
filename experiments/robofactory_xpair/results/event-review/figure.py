import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
import csv
p=Path(__file__).parent
rows=[
 ('Gripper command', '2–5 steps away',34,60),
 ('Gripper command', '0–1 steps away',0,30),
 ('Arm arrival', '2–5 steps away',49,60),
 ('Arm arrival', '0–1 steps away or at pose',286,306)]
with (p/'recall.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['Target','Ground truth window','Correct','Positive frames']);w.writerows(rows)
fig=plt.figure(figsize=(12,6.1),facecolor='white')
ax=fig.add_axes([0,0,1,1]); ax.axis('off')
navy='#142C43'; muted='#496178'
def label(x,y,s,size,color=navy,bold=False):
 ax.text(x,y,s,fontsize=size,color=color,va='center',weight='bold' if bold else 'normal')
label(.04,.93,'LIFT BARRIER    /    15 HELD-OUT DEMONSTRATIONS    /    ONE TRAINING SEED',12,'#00796F',True)
label(.04,.823,'The predictor missed every imminent gripper closure',22,navy,True)
label(.04,.745,'How often did the model predict the correct time window for its partner’s next event?',14,muted)
for i,(target,window,n,total) in enumerate(rows):
 y=[.617,.515,.35,.248][i]
 col=['#416689','#BD4B28','#008477','#008477'][i]
 label(.04,y,target,13,navy,True)
 label(.251,y,window,12,muted)
 for color,length in [('#E9EFF3',1),(col,n/total)]:
  ax.add_patch(Rectangle((.499,y-.029),.286*length,.058,color=color,lw=0))
 label(.804,y,f'{n/total:.0%}',16,col,True)
 label(.88,y,f'{n}/{total}',12,muted)
ax.plot([.04,.96],[.43,.43],color='#DDE5EB',lw=1)
ax.set_xlim(0,1);ax.set_ylim(0,1)
label(.04,.123,'Counts are frames from the same 15 episodes. Arrival includes time spent waiting at the planned pose.',12,muted)
label(.04,.065,'These two targets have different labels. Recall measures timing prediction, not successful lifts.',12,muted)
fig.savefig(p/'event-recall.pdf')
fig.savefig(p/'event-recall.png',dpi=200)
