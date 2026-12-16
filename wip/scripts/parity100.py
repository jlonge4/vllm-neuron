"""Greedy parity on natural-language prompts.
usage: parity100.py prompts OUT_PROMPTS.json          build 100 chat prompts from Python stdlib docstrings
       parity100.py run PROMPTS.json C OUT.json        send them staggered at concurrency C, keep output token IDs
       parity100.py cmp A.json B.json                  identical count and first divergence index"""
import ast, json, os, random, sys, sysconfig, time

M = "NousResearch/Hermes-3-Llama-3.1-8B"
mode = sys.argv[1]

if mode == "prompts":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    root = sysconfig.get_paths()["stdlib"]
    docs = []
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d not in ("test", "tests", "idlelib", "site-packages", "__pycache__"))
        for f in sorted(fn):
            if not f.endswith(".py"):
                continue
            try:
                tree = ast.parse(open(os.path.join(dp, f), encoding="utf-8").read())
            except Exception:
                continue
            for node in [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]:
                d = ast.get_docstring(node)
                if d and len(d) > 400 and d.isascii():
                    docs.append((os.path.relpath(os.path.join(dp, f), root), d))
    rng = random.Random(0)
    asks = ["Explain in plain words what the following documentation describes.",
            "Summarize the following text in a few paragraphs.",
            "Write a short tutorial based on the following documentation.",
            "List the main points of the following text, then explain the most important one."]
    out = []
    for i in range(100):
        target = rng.randrange(150, 3300)
        j = rng.randrange(len(docs)); text, srcs = "", []
        while len(tok(text).input_ids) < target:
            src, d = docs[j % len(docs)]; text += d + "\n\n"; srcs.append(src); j += 1
        ids = tok(text).input_ids[1:target]
        body = tok.decode(ids)
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": asks[i % len(asks)] + "\n\n" + body}]
        p = tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False).input_ids
        out.append({"id": i, "sources": srcs[:3], "prompt_token_ids": p, "delay_s": round(rng.expovariate(1 / 0.4), 3)})
    json.dump(out, open(sys.argv[2], "w"))
    L = sorted(len(x["prompt_token_ids"]) for x in out)
    print("PROMPTS", len(out), "tokens min/med/max", L[0], L[50], L[-1])

elif mode == "run":
    import asyncio, httpx
    ps, c, outf = json.load(open(sys.argv[2])), int(sys.argv[3]), sys.argv[4]
    async def main():
        sem = asyncio.Semaphore(c)
        async with httpx.AsyncClient(timeout=1800) as cl:
            async def one(p, t_arr):
                await asyncio.sleep(t_arr)
                async with sem:
                    r = await cl.post("http://127.0.0.1:8000/v1/completions", json={
                        "model": M, "prompt": p["prompt_token_ids"], "max_tokens": 256, "temperature": 0,
                        "return_token_ids": True})
                    r.raise_for_status()
                    ch = r.json()["choices"][0]
                    return str(p["id"]), {"token_ids": ch["token_ids"], "finish_reason": ch["finish_reason"]}
            t, tasks = 0.0, []
            for p in ps:
                t += p["delay_s"]; tasks.append(one(p, t))
            return dict(await asyncio.gather(*tasks))
    t0 = time.time(); res = asyncio.run(main())
    json.dump({"concurrency": c, "max_tokens": 256, "temperature": 0, "outputs": res}, open(outf, "w"))
    print("SAVED", outf, len(res), f"{time.time()-t0:.0f}s")

elif mode == "cmp":
    a, b = (json.load(open(f))["outputs"] for f in sys.argv[2:4])
    same, diff = 0, []
    for k in sorted(a, key=int):
        x, y = a[k]["token_ids"], b[k]["token_ids"]
        if x == y: same += 1
        else: diff.append((int(k), next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))), len(x), len(y)))
    print(f"{os.path.basename(sys.argv[2])} vs {os.path.basename(sys.argv[3])}: {same}/{len(a)} identical")
    for k, i, n1, n2 in diff:
        print(f"  prompt {k}: first divergence at output token {i} (lengths {n1}, {n2})")
