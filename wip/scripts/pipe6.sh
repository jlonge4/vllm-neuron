#!/bin/bash
# usage: pipe6.sh ARM REV LABEL CONTROL   parity100 at c4 and c8 (twice if CONTROL=1), then bench3 cells
: "${W:?set W to the work dir}"; . "$W/env.sh"
unset PIP_CONSTRAINT
ARM=$1 REV=$2 LABEL=$3 CTRL=$4
PY=$V/venv/bin/python; R=$V/results
cd $V/vllm-neuron && git checkout -q . && git checkout -q $REV && echo "REV $(git log -1 --oneline)"
bash $V/switch.sh $ARM 4 2
L=$V/logs/serve_${ARM}_tp4.log
sleep 30
until grep -q "Application startup complete" $L; do
  if grep -q "Engine core initialization failed\|EngineCore failed" $L || [ "$(pgrep -f '[v]llm serve' | wc -l)" = 0 ]; then echo "SERVER_FAILED"; tail -40 $L; exit 1; fi
  sleep 20; done
echo "READY $(date +%H:%M:%S)"; grep -m1 "Graph extraction, compilation, and warmup completed" $L | cut -c1-200
c0=$(grep -ciE "compil" $L)
for c in 4 8; do
  $PY $V/parity100.py run $R/parity100_prompts.json $c $R/parity100_${LABEL}_c$c.json
  [ "$CTRL" = 1 ] && $PY $V/parity100.py run $R/parity100_prompts.json $c $R/parity100_${LABEL}rep_c$c.json
done
echo "PARITY_DONE compile lines $c0 -> $(grep -ciE compil $L)"
SLOG=$L $V/bench3.sh ${LABEL}_tp4lnc2 | grep -v BENCH_DONE
$PY $V/summ3.py $R/${LABEL}_tp4lnc2_isl*_c*.json
echo PIPE6_DONE $LABEL
