"""
Fly a waypoint mission in PX4 SITL (SIH quadcopter) and log the drone's state.

PX4 must already be running, for example:
    cd PX4-Autopilot/build/px4_sitl_default
    PX4_SIM_MODEL=sihsim_quadx PX4_SIM_SPEED_FACTOR=4 ./bin/px4 -d
The script talks to it over MAVLink (UDP 14540), the same way a ground station or
companion computer would.

Coordinates: x = east, y = north (metres), as in the planner. PX4 local NED is
converted back to this frame in the log.
"""
import math
import time

import numpy as np
from pymavlink import mavutil

R_EARTH = 6371000.0
CMD = mavutil.mavlink


def reproject(lat0, lon0, north, east):
    """PX4 MapProjection::reproject (azimuthal equidistant), degrees in/out."""
    la0, lo0 = math.radians(lat0), math.radians(lon0)
    xr, yr = north / R_EARTH, east / R_EARTH
    c = math.hypot(xr, yr)
    if c < 1e-12:
        return lat0, lon0
    s, co = math.sin(c), math.cos(c)
    lat = math.asin(co * math.sin(la0) + xr * s * math.cos(la0) / c)
    lon = lo0 + math.atan2(yr * s, c * math.cos(la0) * co - xr * math.sin(la0) * s)
    return math.degrees(lat), math.degrees(lon)


class Sitl:
    def __init__(self, url="udpin:127.0.0.1:14540", timeout=60):
        self.m = mavutil.mavlink_connection(url, source_system=245)
        hb = self.m.wait_heartbeat(timeout=timeout)
        if hb is None:
            raise RuntimeError("no heartbeat from PX4")
        self.ts, self.tc = self.m.target_system, self.m.target_component
        self.origin = None

    # ---------------------------------------------------------------- helpers
    def cmd(self, command, *p, wait=True):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(self.ts, self.tc, command, 0, *p)
        if not wait:
            return None
        t0 = time.time()
        while time.time() - t0 < 10:
            a = self.m.recv_match(type="COMMAND_ACK", blocking=True, timeout=1)
            if a is not None and a.command == command:
                return a.result
        return None

    def set_param(self, name, value, tries=4):
        for _ in range(tries):                   # PX4 sometimes drops the first request
            self.m.mav.param_set_send(self.ts, self.tc, name.encode(), float(value),
                                      CMD.MAV_PARAM_TYPE_REAL32 if isinstance(value, float)
                                      else CMD.MAV_PARAM_TYPE_INT32)
            t0 = time.time()
            while time.time() - t0 < 5:
                v = self.m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
                if v is not None and v.param_id == name:
                    return v.param_value
        raise RuntimeError(f"param {name} not confirmed")

    def interval(self, msg_id, hz):
        self.cmd(CMD.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, 1e6 / hz)

    def get_origin(self):
        for _ in range(5):
            self.cmd(CMD.MAV_CMD_REQUEST_MESSAGE, 49, wait=False)
            o = self.m.recv_match(type="GPS_GLOBAL_ORIGIN", blocking=True, timeout=3)
            if o is not None:
                self.origin = (o.latitude * 1e-7, o.longitude * 1e-7)
                return self.origin
        raise RuntimeError("no GPS_GLOBAL_ORIGIN")

    def setup(self, params):
        for k, v in params.items():
            self.set_param(k, v)
        self.interval(32, 50)      # LOCAL_POSITION_NED
        self.interval(245, 5)      # EXTENDED_SYS_STATE
        self.get_origin()

    # ---------------------------------------------------------------- mission
    def upload(self, items):
        """items: list of (command, frame, p1, p2, p3, p4, east, north, alt)."""
        n = len(items)
        self.m.mav.mission_clear_all_send(self.ts, self.tc, 0)
        self.m.recv_match(type="MISSION_ACK", blocking=True, timeout=3)
        self.m.mav.mission_count_send(self.ts, self.tc, n, 0)
        sent = set()
        t0 = time.time()
        while time.time() - t0 < 60:
            msg = self.m.recv_match(type=["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"],
                                    blocking=True, timeout=2)
            if msg is None:
                continue
            if msg.get_type() == "MISSION_ACK":
                if msg.type != 0:
                    raise RuntimeError(f"mission rejected, code {msg.type}")
                if len(sent) == n:
                    return
                continue
            s = msg.seq
            c, fr, p1, p2, p3, p4, e, nn, alt = items[s]
            lat, lon = reproject(self.origin[0], self.origin[1], nn, e)
            self.m.mav.mission_item_int_send(self.ts, self.tc, s, fr, c, 0, 1, p1, p2, p3, p4,
                                             int(round(lat * 1e7)), int(round(lon * 1e7)),
                                             alt, 0)
            sent.add(s)
        raise RuntimeError("mission upload timed out")

    def fly(self, items, max_sim_s=3600):
        """Upload, arm, fly AUTO.MISSION until landed and disarmed.
        Returns log dict: t (sim s), x, y (east, north), z (up), vx, vy, vz, and
        reached[seq] = sim time when PX4 reported the mission item reached."""
        self.upload(items)
        self.cmd(CMD.MAV_CMD_DO_SET_MODE, 1, 4, 4)                 # AUTO.MISSION
        res = None
        for _ in range(20):
            res = self.cmd(CMD.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            if res == 0:
                break
            time.sleep(1)
        if res != 0:
            raise RuntimeError(f"arming refused ({res})")
        rows, reached, t_last, armed_seen = [], {}, 0.0, False
        wall0 = time.time()
        while True:
            msg = self.m.recv_match(blocking=True, timeout=5)
            if msg is None:
                if time.time() - wall0 > 600:
                    raise RuntimeError("no data from PX4")
                continue
            ty = msg.get_type()
            if ty == "LOCAL_POSITION_NED":
                t_last = msg.time_boot_ms / 1000.0
                rows.append((t_last, msg.y, msg.x, -msg.z, msg.vy, msg.vx, -msg.vz))
            elif ty == "MISSION_ITEM_REACHED":
                reached.setdefault(msg.seq, t_last)
            elif ty == "HEARTBEAT" and msg.get_srcSystem() == self.ts:
                armed = bool(msg.base_mode & CMD.MAV_MODE_FLAG_SAFETY_ARMED)
                armed_seen |= armed
                if armed_seen and not armed:
                    break
            elif ty == "STATUSTEXT" and msg.severity <= 3:
                print("   PX4:", msg.text, flush=True)
            if rows and rows[-1][0] - rows[0][0] > max_sim_s:
                raise RuntimeError("flight too long")
        a = np.array(rows)
        return dict(t=a[:, 0], x=a[:, 1], y=a[:, 2], z=a[:, 3], vx=a[:, 4], vy=a[:, 5],
                    vz=a[:, 6], reached=reached)


    def fly_traj(self, traj, alt=5.0, lead=0.02, ff=None, aim=None):
        """Take off, then follow a time-parameterised trajectory in OFFBOARD mode
        (position + velocity + acceleration feed-forward, sent on every position
        message, i.e. 50 Hz in sim time), then land at home.
        traj: dict(t (s from 0), p, v, a  arrays (k, 2) in east/north).
        ff: optional drag and wind feed-forward, dict(k=drag N per m/s, m=mass kg,
            wind=(east, north) ESTIMATED wind in m/s). The acceleration sent is then
            a_plan + k/m * (v_plan - wind): the push the air will give, applied in advance."""
        z0, t_end = None, time.time() + 2.0          # ground level (local NED z) before take-off
        while time.time() < t_end or z0 is None:
            m = self.m.recv_match(type="LOCAL_POSITION_NED", blocking=True, timeout=1)
            if m is not None:
                z0 = m.z
        self.upload([(CMD.MAV_CMD_NAV_TAKEOFF, CMD.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                      0, 0, 0, 0.0, 0.0, 0.0, alt)])
        self.cmd(CMD.MAV_CMD_DO_SET_MODE, 1, 4, 4)
        for _ in range(20):
            if self.cmd(CMD.MAV_CMD_COMPONENT_ARM_DISARM, 1) == 0:
                break
            time.sleep(1)
        tt, P, Vv, Aa = traj["t"], traj["p"], traj["v"], traj["a"]
        T = tt[-1]
        mask = 0b100000000000                     # use pos, vel, acc, yaw; ignore yaw rate

        def send(i_or_none):
            if i_or_none is None:
                p, v, a = P[0], np.zeros(2), np.zeros(2)
            else:
                p, v, a = i_or_none
                if ff is not None:
                    a = a + ff["k"] / ff["m"] * (v - np.asarray(ff["wind"], float))
            if aim_off is not None:
                p = p + aim_off
            self.m.mav.set_position_target_local_ned_send(
                0, self.ts, self.tc, CMD.MAV_FRAME_LOCAL_NED, mask,
                p[1], p[0], z0 - alt, v[1], v[0], 0.0, a[1], a[0], 0.0, 0.0, 0.0)

        def sample(tau):
            tau = min(max(tau, 0.0), T)
            j = min(int(np.searchsorted(tt, tau, side="right")) - 1, len(tt) - 1)
            if j >= len(tt) - 1:
                return P[-1], Vv[-1], Aa[-1]
            w = (tau - tt[j]) / (tt[j + 1] - tt[j])
            return (P[j] + w * (P[j + 1] - P[j]), Vv[j] + w * (Vv[j + 1] - Vv[j]),
                    Aa[j] if w < 1 else Aa[j + 1])

        # aim: closed-loop lateral aiming before each in-flight release.
        #   dict(events=[(t_release, target_xy, unit_heading)], table=OffsetTable,
        #        K=gain, window=s before release, hold=s after release)
        # Inside the window the landing point is predicted from the current state; its
        # sideways error e (perpendicular to the heading) shifts the position set-point by
        # -K*e sideways, so the drone steers its seed onto the target line. The shift is
        # smoothed (first-order, 0.1 s) and fades out after the release.
        aim_off, aim_state = None, np.zeros(2)
        rows, phase, t_last, t_start, t_up, armed_seen, n_hold = [], "climb", 0.0, None, None, False, 0
        wall0 = time.time()
        while True:
            msg = self.m.recv_match(blocking=True, timeout=5)
            if msg is None:
                if time.time() - wall0 > 900:
                    raise RuntimeError("no data from PX4")
                continue
            ty = msg.get_type()
            if ty == "LOCAL_POSITION_NED":
                t_last = msg.time_boot_ms / 1000.0
                rows.append((t_last, msg.y, msg.x, z0 - msg.z, msg.vy, msg.vx, -msg.vz))
                if phase == "climb" and z0 - msg.z > 3.0 and abs(msg.vz) < 0.15:
                    # take-off finished (PX4's own height can drift a few decimetres from the
                    # ground level read before take-off, so do not wait for an exact 5 m)
                    t_up = t_up or t_last
                    if t_last - t_up > 2.0:      # settled: fly the trajectory at this height
                        z0 = msg.z + alt
                        phase = "prestream"
                elif phase == "climb":
                    t_up = None
                elif phase == "prestream":
                    send(None)
                    n_hold += 1
                    if n_hold == 25:
                        self.cmd(CMD.MAV_CMD_DO_SET_MODE, 1, 6, 0, wait=False)   # OFFBOARD
                    if n_hold >= 75:
                        phase, t_start = "track", t_last + 0.5
                elif phase == "track":
                    tau = t_last - t_start + lead
                    if aim is not None:
                        goal = np.zeros(2)
                        for te, tgt, u in aim["events"]:
                            if te - aim["window"] <= tau <= te + aim["hold"]:
                                nrm = np.array([-u[1], u[0]])
                                if tau <= te:
                                    land = np.array([msg.y, msg.x]) + aim["table"](
                                        z0 - msg.z, msg.vy, msg.vx).ravel()
                                    e = float((land - np.asarray(tgt)) @ nrm)
                                    aim["last"] = (-aim["K"] * e) * nrm
                                goal = aim.get("last", np.zeros(2))
                                break
                        else:
                            aim["last"] = np.zeros(2)
                        aim_state = aim_state + min(0.02 / 0.1, 1.0) * (goal - aim_state)
                        aim_off = aim_state
                    send(None if tau < 0 else sample(tau))
                    if tau > T + 2.0:
                        phase = "land"
                        self.cmd(CMD.MAV_CMD_DO_SET_MODE, 1, 4, 6, wait=False)  # AUTO.LAND
            elif ty == "HEARTBEAT" and msg.get_srcSystem() == self.ts:
                armed = bool(msg.base_mode & CMD.MAV_MODE_FLAG_SAFETY_ARMED)
                armed_seen |= armed
                if armed_seen and not armed:
                    break
                if phase == "track" and (msg.custom_mode >> 16) & 0xFF != 6:
                    print("   warning: not in OFFBOARD", flush=True)
            elif ty == "STATUSTEXT" and msg.severity <= 3:
                print("   PX4:", msg.text, flush=True)
        a = np.array(rows)
        return dict(t=a[:, 0], x=a[:, 1], y=a[:, 2], z=a[:, 3], vx=a[:, 4], vy=a[:, 5],
                    vz=a[:, 6], t_start=t_start, T=T)


def mission_items(points, alt=5.0):
    """points: list of (east, north, hold_s, accept_radius_m).
    Mission = take off at home, the points in order, back over home, land.
    Yaw is held at 0 (a seed dropper under the drone does not care where it faces)."""
    W, F = CMD.MAV_CMD_NAV_WAYPOINT, CMD.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT
    items = [(CMD.MAV_CMD_NAV_TAKEOFF, F, 0, 0, 0, 0.0, 0.0, 0.0, alt)]
    for e, n, hold, acc in points:
        items.append((W, F, hold, acc, 0, 0.0, e, n, alt))
    items.append((W, F, 0, 1.0, 0, 0.0, 0.0, 0.0, alt))
    items.append((CMD.MAV_CMD_NAV_LAND, F, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
    return items


PARAMS = dict(MPC_XY_CRUISE=5.0, MPC_ACC_HOR=3.0, MIS_TAKEOFF_ALT=5.0,
              NAV_RCL_ACT=0, NAV_DLL_ACT=0, COM_RCL_EXCEPT=4, COM_DISARM_LAND=1.0,
              MPC_Z_V_AUTO_UP=3.0, MPC_LAND_SPEED=1.5,
              SIH_KDV=0.3)   # linear drag 0.3 N per m/s for the 1 kg SIH quad (default 1.0 gives 5 m/s^2 of drag at 5 m/s)


if __name__ == "__main__":
    s = Sitl()
    s.setup(dict(PARAMS, SIH_WIND_E=0.0, SIH_WIND_N=0.0))
    pts = [(20, 0, 0, 1.0), (20, 20, 0, 1.0), (0, 20, 0, 1.0)]
    t0 = time.time()
    log = s.fly(mission_items(pts))
    print("wall s", round(time.time() - t0, 1), "sim s", round(log["t"][-1] - log["t"][0], 1),
          "reached", {k: round(v - log["t"][0], 2) for k, v in log["reached"].items()})
