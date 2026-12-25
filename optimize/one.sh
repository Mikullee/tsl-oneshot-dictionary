#!/bin/bash
# usage: one.sh trainer name fold [key=val ...]   train, embed, compare with the current model of the same fold (for "!" lines in todo.txt; env REF = more models to compare with, MIX = models to add the new one to, KINDS = clip sets to embed)
cd ~/oneshot-tsl; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4; O=~/tsl-optimize; C=$O/code; L=$O/logs; PY="nice tvenv/bin/python"
tr=$1 n=$2 f=$3; shift 3; K=8 V=std H=0; for a in "$@"; do [[ $a =~ ^k=([0-9]+)$ ]] && K=${BASH_REMATCH[1]}; [[ $a =~ ^view=(.+)$ ]] && V=${BASH_REMATCH[1]}; [[ $a == strip=1 ]] && V=strip; [[ $a == fps=1 ]] && export FPS=1; [[ $a == hold=1 ]] && H=1; [[ $a == net=sm ]] && export NET=sm; done; export HOLD=$H; t=$n$f; [ -n "$KINDS" ] && export KIND=$KINDS
[ -e $O/ft/${t}_ema.pt ] || $PY $C/$tr.py $t $f $O "$@" > $L/ft_$t.log 2>&1 || exit 1
M=; for m in $MIX; do M="$M $m+$t"; done
K=$K VIEW=$V $PY $C/embed_multi.py $O/emb $t:$f:$O/ft/${t}_ema.pt > $L/emb_$t.log 2>&1 && { [[ " $* " != *" txt="* ]] || { $PY $C/txt_export.py $O $t && M="$t~0.25 $t~0.5 $t~1 $M"; }; } && $PY $C/cmp.py $O/emb $f $f ${REF:-} $t $M >> $L/results.txt 2>&1
