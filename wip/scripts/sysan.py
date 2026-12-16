"""Ingest a system-profile capture dir and print nc_exec_running stats per model_id (rank 0 / first pcore)."""
import glob, json, os, subprocess, sys
import pandas as pd
cap, name = sys.argv[1], sys.argv[2]
data = cap + "_ne"
sess = sorted(set(os.path.dirname(p) for p in glob.glob(f"{cap}/**/ntrace.pb", recursive=True)))
print("sessions:", sess)
for i, s in enumerate(sess):
    dn = f"{name}_{i}"
    if not glob.glob(f"{data}/profiles/global/{dn}@latest/SystemProfileEvents.parquet"):
        subprocess.run(["/opt/aws/neuron/bin/neuron-explorer", "view", "-d", s, "--data-path", data,
                        "--display-name", dn, "--ingest-only"], check=False, stdout=subprocess.DEVNULL)
    f = f"{data}/profiles/global/{dn}@latest/SystemProfileEvents.parquet"
    if not os.path.exists(f):
        print("no parquet for", s); continue
    ev = pd.read_parquet(f)
    nc = ev[ev["name"] == "nc_exec_running"].copy()
    nc["model_id"] = nc["extra_attributes_json"].apply(lambda x: json.loads(x).get("model_id") if pd.notna(x) else None)
    for col in ("nc_idx", "pcore_idx"):
        if col in nc: print(col, sorted(nc[col].unique())[:16])
    pc = nc[nc["pcore_idx"] == nc["pcore_idx"].min()].sort_values("start_ts")
    print(f"session {s}: {len(pc)} exec on pcore {nc['pcore_idx'].min()}")
    order = pc.drop_duplicates("model_id")["model_id"].tolist()
    for mid in order:
        g = pc[pc["model_id"] == mid]["duration_ns"] / 1e3
        print(f"  model {mid}: n={len(g)} median={g.median():.0f} us p10={g.quantile(.1):.0f} p90={g.quantile(.9):.0f} "
              f"min={g.min():.0f} first5={[round(x) for x in g.head(5)]}")
    # sequence of model ids (run-length) for identification
    seq = []
    for m in pc["model_id"]:
        if seq and seq[-1][0] == m: seq[-1][1] += 1
        else: seq.append([m, 1])
    print("  runs:", [(order.index(m), n) for m, n in seq][:60])
