"""One line per bench JSON: p50/p90/p99 TTFT, p90/p99 TPOT, mean/p90/p99/max ITL, p90 E2E, tok/s. usage: summ3.py FILES"""
import json, os, re, sys
for f in sys.argv[1:]:
    d = json.load(open(f))
    m = re.search(r"_osl(\d+)_", os.path.basename(f)); osl = int(m.group(1)) if m else 512
    itl = [x for r in d.get("itls", []) for x in r]
    mx = max(itl) * 1e3 if itl else float("nan")
    ok = d["total_output_tokens"] == d["completed"] * osl
    print(f"{os.path.basename(f)[:-5]}: n={d['completed']} tok_ok={ok} TTFT p50/90/99 {d['p50_ttft_ms']:.1f}/{d['p90_ttft_ms']:.1f}/{d['p99_ttft_ms']:.1f} "
          f"TPOT p90/99 {d['p90_tpot_ms']:.1f}/{d['p99_tpot_ms']:.1f} ITL mean/p90/p99/max {d['mean_itl_ms']:.1f}/{d['p90_itl_ms']:.1f}/{d['p99_itl_ms']:.1f}/{mx:.1f} "
          f"E2E p90 {d['p90_e2el_ms']:.0f} tok/s {d['output_throughput']:.1f}", flush=True)
