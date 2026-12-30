"""Does the checker catch broken plans?  Takes a stored plan, breaks it in twelve ways, and expects every broken plan to be rejected.   python test_check.py"""
import json, copy, os
import check as K
H = os.path.dirname(os.path.abspath(__file__)); NAME = "chakaria_n20_c10_0"; nan = float("nan")
I = json.load(open(os.path.join(H, "instances", NAME + ".json"))); S = json.load(open(os.path.join(H, "solutions", NAME + ".json")))
def leg(z, f, k): return z["flights"][f]["legs"][k]
def shorter(z):
    for f in z["flights"]:
        for l in f["legs"]: l["time"] *= .999
def allnan(z):
    for f in z["flights"]:
        for l in f["legs"]: l["acc"] = [[nan, nan]]*16
BAD = {
    "one NaN acceleration": lambda z: leg(z, 0, 2)["acc"].__setitem__(3, [nan, 0.]),
    "only NaN accelerations": allnan,
    "NaN time": lambda z: leg(z, 0, 1).__setitem__("time", nan),
    "infinite time": lambda z: leg(z, 0, 1).__setitem__("time", float("inf")),
    "negative time": lambda z: leg(z, 0, 1).__setitem__("time", -1.),
    "no accelerations": lambda z: leg(z, 0, 1).__setitem__("acc", []),
    "0.1% less acceleration": lambda z: leg(z, 0, 0)["acc"].__setitem__(0, [a*.999 for a in leg(z, 0, 0)["acc"][0]]),
    "all legs 0.1% shorter": shorter,
    "one target twice": lambda z: z["flights"][0]["targets"].__setitem__(0, z["flights"][0]["targets"][1]),
    "unknown target": lambda z: z["flights"][0]["targets"].__setitem__(0, 99),
    "missing flight": lambda z: z["flights"].pop(),
    "empty flight": lambda z: z["flights"].append(dict(targets=[], legs=[dict(time=0., acc=[[0, 0]])]))}
assert not K.check(I, S)["errors"]; bad = 0
for name, f in BAD.items():
    z = copy.deepcopy(S); f(z); r = K.check(I, z); bad += not r["errors"]; print(f"{name:<26}", "rejected" if r["errors"] else "ACCEPTED (wrong)", "|", (r["errors"] or [""])[0])
print("all broken plans rejected" if not bad else f"{bad} broken plans accepted")
