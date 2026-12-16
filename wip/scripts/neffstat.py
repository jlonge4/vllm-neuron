"""Static NEFF stats: file size, instructions per engine (from the asm debug info, one entry per
instruction in binary order), static DMA descriptors, compiler MAC count and HBM traffic estimate.
usage: neffstat.py NEFF..."""
import io, json, os, sys, tarfile

def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7F) << s; s += 7
        if c < 0x80: return r, i

def count_field3(b):
    i = n = 0
    while i < len(b):
        key, i = varint(b, i); f, w = key >> 3, key & 7
        if w == 2:
            ln, i = varint(b, i); i += ln
            if f == 3: n += 1
        elif w == 0: _, i = varint(b, i)
        elif w == 5: i += 4
        elif w == 1: i += 8
        else: raise ValueError(w)
    return n

ENG = {"PE": "PE", "DVE": "Vector", "Activation": "Scalar", "Pool": "GpSimd", "SP": "Sync"}
for f in sys.argv[1:]:
    b = open(f, "rb").read(); t = tarfile.open(fileobj=io.BytesIO(b[1024:]))
    names = t.getnames(); sgs = sorted({n.split("/")[0] for n in names if n.startswith("sg")})
    cnt = {v: 0 for v in ENG.values()}; desc = 0; dmaq = 0
    for sg in sgs:
        for e, lab in ENG.items():
            n = f"{sg}/debug_info_asm_{e}.dbg"
            if n in names: cnt[lab] += count_field3(t.extractfile(n).read())
            j = f"{sg}/{e}0.json"
            if j in names:
                d = json.load(t.extractfile(j))
                for q in d.get("dma", []): dmaq += 1; desc += len(q.get("desc", []))
    h = json.load(t.extractfile("hlo_stats.json")) if "hlo_stats.json" in names else {}
    print(json.dumps({"neff": os.path.basename(f), "MB": round(len(b) / 1e6, 2), "subgraphs": len(sgs),
                      "instr_total": sum(cnt.values()), **cnt, "dma_blocks": dmaq, "dma_desc": desc,
                      "hlo_MAC_G": round(h.get("HloMacCount", 0) / 1e9, 2), "hlo_traffic_GB": round(h.get("Traffic", 0) / 1e9, 3)}))
