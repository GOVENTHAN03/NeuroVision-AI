import urllib.request, json

BASE = "http://127.0.0.1:8000"


def post(p, body):
    req = urllib.request.Request(
        BASE + p,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return json.load(urllib.request.urlopen(req))


av = json.load(urllib.request.urlopen(BASE + "/api/v1/models/available"))
print("available count =", len(av))
ok, fail = [], []
for m in av:
    mid = m["id"]
    try:
        r = post("/api/v1/inference/run", {"model_id": mid, "seed": 1})
        top = sorted(r["probabilities"].items(), key=lambda x: -x[1])[0]
        print("OK   %-20s pred=%-12s conf=%.3f top=%s(%.3f) ms=%s" % (
            mid, r["prediction"], r["confidence"], top[0], top[1], r["inference_ms"]))
        ok.append(mid)
    except Exception as e:
        print("FAIL %-20s %s" % (mid, str(e)[:120]))
        fail.append(mid)
print("\nOK (%d):" % len(ok), ok)
print("FAIL (%d):" % len(fail), fail)
