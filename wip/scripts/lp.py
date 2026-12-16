"""Greedy 2-prompt run with top-5 logprobs. usage: lp.py OUT.json | lp.py --cmp A.json B.json"""
import json, random, sys, urllib.request
if sys.argv[1] == "--cmp":
    a, b = (json.load(open(f)) for f in sys.argv[2:4])
    for i, (x, y) in enumerate(zip(a, b)):
        n = next((k for k, (p, q) in enumerate(zip(x["tokens"], y["tokens"])) if p != q), len(x["tokens"]))
        d = [abs(p - q) for p, q in zip(x["lp"][:n], y["lp"][:n])]
        rel = [abs(p - q) / max(abs(p), 1e-3) for p, q in zip(x["lp"][:n], y["lp"][:n])]
        print(f"prompt {i}: identical prefix {n}/{len(x['tokens'])} tokens, max |dlogprob| {max(d):.4f}, "
              f"median rel {sorted(rel)[len(rel)//2]:.4f}")
    sys.exit()
rng = random.Random(1)
out = []
for isl in (1024, 1500):
    ids = [rng.randrange(1000, 30000) for _ in range(isl)]
    body = {"model": "NousResearch/Hermes-3-Llama-3.1-8B", "prompt": ids, "max_tokens": 64, "temperature": 0,
            "logprobs": 1, "ignore_eos": True}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["logprobs"]
    out.append({"tokens": r["tokens"], "lp": r["token_logprobs"]})
json.dump(out, open(sys.argv[1], "w"))
print("LP_SAVED", sys.argv[1])
