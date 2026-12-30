"""Replays a polished sortie from its accelerations only: integrates from rest at the base, checks |a|, |v|, and where every seed lands (true fall model)."""
import numpy as np, seeding_sim as S, experiments as E
def replay(g, tg, u10, sub=20):
    c = dict(E.base_cfg(), ball_density=E.PAY["density"]); p = np.zeros(2); v = np.zeros(2); vm = am = 0; miss = []; T = 0
    for k, (Tk, A) in enumerate(zip(g["leg"], g["acc"])):
        h = Tk/len(A); T += Tk
        for a in A:
            am = max(am, np.hypot(*a)); p = p + v*h + .5*a*h*h; v = v + a*h; vm = max(vm, np.hypot(*v))
        if k < len(tg):
            p = p + .6*v; T += .6
            o = S.fall_offsets(5., np.hypot(*v), np.array([np.arctan2(v[1], v[0])]), np.zeros(1), u10, np.zeros((1, 2)), mass=E.PAY["mass"], cfg=c)[0]; miss.append(np.hypot(*(p + o - tg[k])))
    return dict(T=T, amax=am, vmax=vm, miss=max(miss), home=np.hypot(*p), vend=np.hypot(*v))
