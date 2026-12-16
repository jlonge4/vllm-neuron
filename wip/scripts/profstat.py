"""Dynamic per-step stats from an ingested device profile: for each NEFF, the median-duration execution's
instruction count per engine (both physical cores of rank 0) and DMA bytes read from / written to HBM.
usage: profstat.py NE_DIR"""
import glob, json, sys
import pandas as pd, pyarrow.dataset as ds
d = glob.glob(sys.argv[1] + "/profiles/global/*_nc_0_session_*@latest")[0]
ex = pd.read_parquet(f"{d}/ExecutionInfo.parquet")
ex["us"] = (ex.execution_end_ts - ex.execution_start_ts) / 1e3
ins = ds.dataset(sorted(glob.glob(f"{d}/Instruction_*.parquet")))
dma = ds.dataset(sorted(glob.glob(f"{d}/DmaPacketAggregated_*.parquet")))
for neff, g in ex.groupby("neff_name"):
    if neff.startswith("barrier"): continue
    g = g.sort_values("us"); r = g.iloc[len(g) // 2]; e = int(r.execution_index)
    t = ins.to_table(columns=["engine", "pcore_idx", "hbm_read_bytes", "hbm_write_bytes"], filter=ds.field("execution_index") == e).to_pandas()
    per = t.groupby("engine").size().to_dict()
    hbm_read = t.hbm_read_bytes.fillna(0).sum(); hbm_write = t.hbm_write_bytes.fillna(0).sum(); q = []
    print(json.dumps({"neff": neff, "n_exec": len(g), "exec": e, "us": round(r.us, 1), "instr_total": int(len(t)),
                      **{k: int(v) for k, v in per.items()}, "dma_rows": int(len(q)),
                      "hbm_read_GB": round(hbm_read / 1e9, 3), "hbm_write_GB": round(hbm_write / 1e9, 3)}), flush=True)
