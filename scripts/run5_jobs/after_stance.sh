#!/bin/bash
# Laptop steps around the readers for one model folder (REBUILD 22.30).
#   after_stance.sh prep   MODEL [TAG]   blind reader files + audit samples for whatever outputs exist
#   after_stance.sh finish MODEL [TAG]   settle by the audit, then every report -> results text in run5/reports/
# Between the two: Haiku on every *read_*.json -> *tags_*.json, Opus on every *audit_in_*.json -> *audit_*.json (docs/STANCE_READER_GUIDE.md).
cd /Users/elliottleow/Projects/social_acc_test; export PYTHONPATH=src; D=data/belief/private/v71/stance; P=.venv/bin/python
MODE=$1; M=$2; TAG=$3; case "$TAG" in *_check) V="--variant check";; *_verdict) V="--variant verdict";; *_askcount) V="--variant askcount";; *) V="";; esac; F=$D/$(basename $M)$TAG; A="--backend hf --model $M --out $D"; [ -n "$TAG" ] && A="$A --tag $TAG"; R=data/belief/private/v71/run5/reports; mkdir -p $R
[ $MODE = finish ] && $P scripts/prelim/stance_settle.py $F > $R/$(basename $F)_agreement.json
for sc in tier2 real why loop count; do
  [ -f $F/$sc.json ] || continue
  X=""; [ $sc = loop ] && X="$V"
  if [ $MODE = prep ]; then $P scripts/prelim/stance_$sc.py blind $A $X | tail -1
  else $P scripts/prelim/stance_$sc.py report $A $X > $R/$(basename $F)_$sc.txt 2>&1; tail -1 $R/$(basename $F)_$sc.txt; fi
done
[ $MODE = prep ] && { $P scripts/prelim/stance_settle.py $F --draw; ls $F | grep -c "read_\|audit_in"; }

