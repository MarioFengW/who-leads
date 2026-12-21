#!/bin/bash
# clip.sh OUT EVERY LABEL_A NPZ_A LABEL_B NPZ_B [START_S DUR_S SLOW]: two replays side by side
cd /tmp2/b13902044/rpl/who-leads
O=$1; E=$2; T=$(mktemp -d -p "$(dirname $O)")
.venv/bin/python scripts/rolecarry/trace.py render "$4" --out $T/a.mp4 --every $E --dpi 62 >/dev/null 2>&1 &
.venv/bin/python scripts/rolecarry/trace.py render "$6" --out $T/b.mp4 --every $E --dpi 62 >/dev/null 2>&1 &
wait
S=${7:-0}; D=${8:-100}; K=${9:-1}
F="trim=start=$S:duration=$D,setpts=$K*(PTS-STARTPTS),tpad=stop_mode=clone:stop_duration=30"
echo "$3" > $T/a.txt; echo "$5" > $T/b.txt
L="fontsize=19:fontcolor=white:box=1:boxcolor=black@0.75:boxborderw=6:x=10:y=h-34"
da=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $T/a.mp4); db=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $T/b.mp4)
M=$(python3 -c "print(min(max($da,$db)-$S,$D)*$K+1)")
ffmpeg -y -v error -threads 2 -i $T/a.mp4 -i $T/b.mp4 -filter_complex "[0]$F,drawtext=textfile=$T/a.txt:$L[a];[1]$F,drawtext=textfile=$T/b.txt:$L[b];[a][b]vstack" -t $M -pix_fmt yuv420p -crf 24 $O && rm $T/{a,b}.{mp4,txt} && rmdir $T; ls -la $O
