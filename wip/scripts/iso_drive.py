"""Drive an idle 127.0.0.1:8000 server: prefill-alone steps, then mixed C=1024 B=4 steps over 4 running decodes.
usage: iso_drive.py MODE   MODE=timing (many steps) | prefill | mixed | decode (one short capture each)"""
import json, random, sys, threading, time, urllib.request
URL = "http://127.0.0.1:8000"
M = "NousResearch/Hermes-3-Llama-3.1-8B"
rng = random.Random(0)

def post(path, body=None, timeout=600):
    req = urllib.request.Request(URL + path, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}") if r.status == 200 else {}

def gen(isl, osl):
    ids = [rng.randrange(1000, 30000) for _ in range(isl)]
    t = time.time()
    out = post("/v1/completions", {"model": M, "prompt": ids, "max_tokens": osl, "min_tokens": osl,
                                   "temperature": 0, "ignore_eos": True})
    return time.time() - t, out["usage"]["completion_tokens"]

mode = sys.argv[1]
gen(1024, 4)  # warm
long_threads = []
def start_long(osl):
    th = threading.Thread(target=gen, args=(1024, osl)); th.start(); long_threads.append(th); time.sleep(0.02)

if mode == "timing":
    post("/start_profile")
    for _ in range(6):
        print("prefill alone", gen(1024, 1), flush=True); time.sleep(0.3)
    for _ in range(4):
        start_long(900)
    time.sleep(1.0)
    for _ in range(8):
        print("mixed", gen(1024, 1), flush=True)
    for th in long_threads: th.join()
    post("/stop_profile")
elif mode == "timing2":
    # as timing, plus mixed steps whose chunk has a cached prefix: a 2048-token prompt is split into a
    # first-segment chunk of 1024 and a second chunk of 1024 behind a 1024-token prefix
    post("/start_profile")
    for _ in range(6):
        print("prefill alone", gen(1024, 1), flush=True); time.sleep(0.3)
    for _ in range(4):
        start_long(1000)
    time.sleep(1.0)
    for _ in range(8):
        print("mixed", gen(1024, 1), flush=True)
    for _ in range(8):
        print("mixed 2-chunk", gen(2048, 1), flush=True)
    for th in long_threads: th.join()
    post("/stop_profile")
elif mode == "dev":
    post("/start_profile")
    for _ in range(2):
        print("prefill alone", gen(1024, 1), flush=True); time.sleep(0.3)
    for _ in range(4):
        start_long(200)
    time.sleep(0.3)
    for _ in range(2):
        print("mixed", gen(1024, 1), flush=True)
    post("/stop_profile")
    for th in long_threads: th.join()
elif mode in ("dev2", "dev3"):
    if mode == "dev2":
        post("/start_profile")
        for _ in range(2):
            print("prefill alone", gen(1024, 1), flush=True); time.sleep(0.3)
        for _ in range(4):
            start_long(200)
        time.sleep(0.3)
        for _ in range(2):
            print("mixed", gen(1024, 1), flush=True)
        post("/stop_profile")
        for th in long_threads: th.join()
        long_threads.clear()
        time.sleep(2)
    def gen_tokens():
        with urllib.request.urlopen(URL + "/metrics", timeout=10) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("vllm:generation_tokens_total"):
                    return float(line.split()[-1])
        return 0.0
    g0 = gen_tokens()
    for _ in range(8):
        start_long(900)
    # decode_b8 at KV about 1536: 1024 prompt + about 512 generated tokens per request
    while gen_tokens() - g0 < 8 * 500:
        time.sleep(0.02)
    post("/start_profile"); time.sleep(0.3); post("/stop_profile")
    print("decode_b8 capture after", gen_tokens() - g0, "generated tokens", flush=True)
    for th in long_threads: th.join()
elif mode == "dev4":
    post("/start_profile")
    for _ in range(8):
        start_long(900)
    for th in long_threads: th.join()
    post("/stop_profile")
elif mode == "prefill":
    post("/start_profile"); print(gen(1024, 1)); time.sleep(1); post("/stop_profile")
elif mode == "mixed":
    for _ in range(4): start_long(120)
    time.sleep(1.0)
    post("/start_profile"); print(gen(1024, 1)); time.sleep(0.05); post("/stop_profile")
    for th in long_threads: th.join()
elif mode == "decode":
    for _ in range(4): start_long(120)
    time.sleep(1.5)
    post("/start_profile"); time.sleep(0.2); post("/stop_profile")
    for th in long_threads: th.join()
print("DRIVE_DONE", mode)
