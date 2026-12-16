#!/bin/bash
# usage: ingest.sh PROFDIR NAME   -> ingests each session with an NTFF into PROFDIR/../ne_<NAME>_<i>
P=$1; N=$2; i=0
for S in $(dirname $(find $P -name "*.ntff") | sort -u); do
  ST=$P/../stage_${N}_$i; rm -rf $ST; mkdir -p $ST; cp $S/* $ST/; find $P/neffs -name "*.neff" -exec cp {} $ST/ \;
  timeout 1500 /opt/aws/neuron/bin/neuron-explorer view -d $ST --data-path $P/../ne_${N}_$i --display-name ${N}_$i --ingest-only > /dev/null 2>&1
  echo "INGESTED $S -> $P/../ne_${N}_$i"; i=$((i+1))
done
