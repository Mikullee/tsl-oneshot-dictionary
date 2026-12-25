#!/bin/bash
# usage: one.sh trainer name fold [key=val ...]   train, embed, compare with the current model of the same fold (for "!" lines in todo.txt; env REF = more models to compare with)
cd ~/oneshot-tsl; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4; O=~/tsl-optimize; C=$O/code; L=$O/logs; PY="nice tvenv/bin/python"
tr=$1 n=$2 f=$3; shift 3; K=8 V=std H=0; for a in "$@"; do [[ $a =~ ^k=([0-9]+)$ ]] && K=${BASH_REMATCH[1]}; [[ $a =~ ^view=(.+)$ ]] && V=${BASH_REMATCH[1]}; [[ $a == hold=1 ]] && H=1; done; export HOLD=$H; t=$n$f
[ -e $O/ft/${t}_ema.pt ] || $PY $C/$tr.py $t $f $O "$@" > $L/ft_$t.log 2>&1 || exit 1
K=$K VIEW=$V $PY $C/embed_multi.py $O/emb $t:$f:$O/ft/${t}_ema.pt > $L/emb_$t.log 2>&1 && $PY $C/cmp.py $O/emb $f $f ${REF:-} $t >> $L/results.txt 2>&1
