#!/bin/bash
# usage: queue.sh name[:key=val,key=val] ...   trains on fold 4, embeds, compares with the current model
cd ~/oneshot-tsl; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4; O=~/tsl-optimize; C=$O/code; PY="nice tvenv/bin/python"
for j in "$@"; do n=${j%%:*}; a=""; [[ $j == *:* ]] && a=${j#*:}; a=${a//,/ }; K=8; [[ $a =~ (^| )k=([0-9]+) ]] && K=${BASH_REMATCH[2]}
 [ -e $O/ft/${n}_ema.pt ] || $PY $C/ft4.py $n 4 $O $a > $O/logs/ft_$n.log 2>&1 || { echo "$n TRAIN_FAIL" >> $O/logs/queue.log; continue; }
 K=$K $PY $C/embed_multi.py $O/emb $n:4:$O/ft/${n}_ema.pt > $O/logs/emb_$n.log 2>&1 && $PY $C/cmp.py $O/emb 4 $n >> $O/logs/results.txt 2>&1 && echo "$n OK" >> $O/logs/queue.log || echo "$n EVAL_FAIL" >> $O/logs/queue.log
done; echo QUEUE_DONE >> $O/logs/queue.log
