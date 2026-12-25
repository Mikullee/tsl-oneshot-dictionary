#!/bin/bash
# Works through logs/todo.txt, one line per job (add or reorder lines while it runs):
#   name:fold[:key=val,key=val]   train ft4.py, embed, compare with the current model of the same fold -> logs/results.txt
#   ! command                     run any command from ~/oneshot-tsl (output -> logs/cmd.log)
# optional argument: pid of a job that must finish first
cd ~/oneshot-tsl; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4; O=~/tsl-optimize; C=$O/code; L=$O/logs; PY="nice tvenv/bin/python"; echo $$ > $O/queue.pid; now() { date "+%m-%d %H:%M"; }
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 5; done
while true; do
 j=$(head -1 $L/todo.txt); [ -z "$j" ] && { sleep 20; continue; }; sed -i 1d $L/todo.txt; [ "$j" = STOP ] && break
 if [[ $j == !* ]]; then echo "$(now) run ${j:2}" >> $L/queue.log; eval "${j:2}" >> $L/cmd.log 2>&1 && echo "$(now) done" >> $L/queue.log || echo "$(now) CMD_FAIL" >> $L/queue.log; continue; fi
 IFS=: read -r n f a <<< "$j"; a=${a//,/ }; K=8; [[ $a =~ (^| )k=([0-9]+) ]] && K=${BASH_REMATCH[2]}; t=$n$f; echo "$(now) start $t $a" >> $L/queue.log
 [ -e $O/ft/${t}_ema.pt ] || $PY $C/ft4.py $t $f $O $a > $L/ft_$t.log 2>&1 || { echo "$(now) $t TRAIN_FAIL" >> $L/queue.log; continue; }
 K=$K $PY $C/embed_multi.py $O/emb $t:$f:$O/ft/${t}_ema.pt > $L/emb_$t.log 2>&1 && $PY $C/cmp.py $O/emb $f $f $t >> $L/results.txt 2>&1 && echo "$(now) $t OK" >> $L/queue.log || echo "$(now) $t EVAL_FAIL" >> $L/queue.log
done; echo "$(now) QUEUE_STOPPED" >> $L/queue.log
