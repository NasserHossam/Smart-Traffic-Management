"""Run one SUMO simulation with a signal controller and return traffic metrics.

Uses libsumo (SUMO's in-process TraCI API: same calls as traci, ~10x faster).
Every controller drives the lights through the same signal state machine, which always inserts
YELLOW + ALL_RED between two different greens and never ends a green before MIN_GREEN.
"""
import re
import time
from pathlib import Path
import numpy as np
import config  # noqa: F401  (first: disables pyarrow, see config.py)
import libsumo as traci
from config import (NET_DIR, STEP, MAX_TIME, YELLOW, ALL_RED, MIN_GREEN, TLS_IDS, PHASES,
                    SUMO_SEED)
from network import NET_FILE, NODES, ARMS

N_PHASES = len(PHASES)
TRANSITION = YELLOW + ALL_RED
SHORT_GREEN = 8  # s, greens shorter than this count as 'rapid switching'


def _arm_of(lane_id, j):
    """Compass arm (w/e/n/s) of the edge that a lane belongs to, seen from junction j."""
    src = lane_id.rsplit("_", 1)[0].split("_")[0]
    return next(d for d, nb in ARMS[j].items() if nb == src)


class Intersection:
    """Signal state machine + local observations for one junction."""

    def __init__(self, j):
        self.id = j
        links = traci.trafficlight.getControlledLinks(j)
        self.n_links = len(links)
        self.link_phase = []          # phase index that gives each link its green
        self.phase_lanes = [set() for _ in range(N_PHASES)]
        for lk in links:
            in_lane = lk[0][0]
            arm, lane_idx = _arm_of(in_lane, j), int(in_lane.rsplit("_", 1)[1])
            p = (0 if arm in "we" else 2) + (1 if lane_idx == 2 else 0)
            self.link_phase.append(p)
            self.phase_lanes[p].add(in_lane)
        self.phase_lanes = [sorted(s) for s in self.phase_lanes]
        self.lanes = sorted(set().union(*map(set, self.phase_lanes)))
        self.phase, self.green_time = 0, 0     # current (or target) green phase and its age
        self.trans_left, self.prev = 0, None    # remaining yellow/all-red time
        self.last_green_end = np.zeros(N_PHASES)  # time each phase was last green
        self.switches = 0
        self.green_lengths = []   # duration of every completed green
        self.max_red = 0.0        # longest time any phase waited for green
        self._apply()

    def state_string(self):
        if self.trans_left > ALL_RED:  # yellow of the previous phase
            return "".join("y" if p == self.prev else "r" for p in self.link_phase)
        if self.trans_left > 0:        # all red
            return "r" * self.n_links
        return "".join("G" if p == self.phase else "r" for p in self.link_phase)

    def _apply(self):
        traci.trafficlight.setRedYellowGreenState(self.id, self.state_string())

    @property
    def in_green(self):
        return self.trans_left == 0

    def request(self, new_phase, t):
        """Ask for a new green. Ignored during a transition or before MIN_GREEN."""
        if (not self.in_green or new_phase == self.phase or self.green_time < MIN_GREEN):
            return False
        self.prev, self.phase = self.phase, new_phase
        self.last_green_end[self.prev] = t
        self.green_lengths.append(self.green_time)
        self.trans_left, self.green_time = TRANSITION, 0
        self.switches += 1
        return True

    def tick(self, t):
        if self.trans_left > 0:
            self.trans_left -= STEP
        else:
            self.green_time += STEP
            self.last_green_end[self.phase] = t
        red = t - self.last_green_end
        red[self.phase] = 0.0
        self.max_red = max(self.max_red, float(red.max()))
        self._apply()

    def observe(self, t):
        """Per-phase measurements available to adaptive controllers (arrays of length 4)."""
        q = np.array([sum(traci.lane.getLastStepHaltingNumber(l) for l in ls) for ls in self.phase_lanes], float)
        n = np.array([sum(traci.lane.getLastStepVehicleNumber(l) for l in ls) for ls in self.phase_lanes], float)
        w = np.array([sum(traci.lane.getWaitingTime(l) for l in ls) for ls in self.phase_lanes], float)
        since = t - self.last_green_end
        since[self.phase] = 0.0
        return {"queue": q, "count": n, "wait": w, "since_green": since,
                "phase": self.phase, "green_time": self.green_time}


def _scheduled_departs(rou):
    txt = Path(rou).read_text()
    return {m.group(1): float(m.group(2)) for m in re.finditer(r'id="(v\d+)" type="car" depart="([\d.]+)"', txt)}


def run(rou_file, controller, max_time=MAX_TIME, record=None, abort_queue=None):
    """Simulate one scenario. `controller(inter, obs, t)` is called every second for each junction
    while it is green and returns the phase it wants (or None to keep the current one).
    Fixed-time controllers may instead implement `controller.fixed = True` and `phase_at(j, t)`.
    `record`, if given, is called every step as record(t) (used to log detector data).
    `abort_queue`: stop early once the network queue exceeds this (gridlock; used during evolution)."""
    t0 = time.perf_counter()
    traci.start(["sumo", "-n", str(NET_FILE), "-r", str(rou_file), "--seed", str(SUMO_SEED),
                 "--step-length", str(STEP), "--no-step-log", "true", "--no-warnings", "true",
                 "--time-to-teleport", "300", "--waiting-time-memory", "10000",
                 "--duration-log.disable", "true"])
    departs = _scheduled_departs(rou_file)
    inters = {j: Intersection(j) for j in TLS_IDS}
    all_lanes = [l for i in inters.values() for l in i.lanes]
    arrived = {}
    halt_sum = queue_sum = backlog_sum = 0.0
    max_queue, teleports, steps, q_series, aborted = 0.0, 0, 0, [], False
    t = 0.0
    while t < max_time:
        traci.simulationStep()
        t = traci.simulation.getTime()
        steps += 1
        for v in traci.simulation.getArrivedIDList():
            arrived[v] = t
        teleports += traci.simulation.getStartingTeleportNumber()
        q = sum(traci.lane.getLastStepHaltingNumber(l) for l in all_lanes)
        backlog = len(traci.simulation.getPendingVehicles())
        queue_sum += q
        q_series.append(q)
        max_queue = max(max_queue, q)
        backlog_sum += backlog
        halt_sum += q + backlog  # every stopped vehicle (or one unable to enter) waits 1 s
        if hasattr(controller, "on_step"):
            controller.on_step(t, inters)
        for j, inter in inters.items():
            if getattr(controller, "fixed", False):
                want = controller.phase_at(j, t)
                if want is not None and inter.in_green and want != inter.phase:
                    inter.request(want, t)
            elif inter.in_green:
                want = controller(inter, inter.observe(t), t)
                if want is not None:
                    inter.request(int(want), t)
            inter.tick(t)
        if record is not None:
            record(t)
        if abort_queue is not None and q > abort_queue:
            aborted = True
            break
        if t >= max(departs.values()) and traci.simulation.getMinExpectedNumber() == 0:
            break
    in_net = traci.vehicle.getIDList()
    traci.close()
    n = len(departs)
    tt = [arrived[v] - departs[v] for v in arrived] + [t - departs[v] for v in departs if v not in arrived and departs[v] <= t]
    return {
        "vehicles": n,
        "completed": len(arrived),
        "completion_rate": len(arrived) / n,
        "throughput_vph": 3600 * len(arrived) / t,
        "avg_wait_s": halt_sum / n,                       # stopped time per vehicle
        "avg_travel_time_s": float(np.mean(tt)),          # unfinished trips counted up to the end
        "avg_queue_veh": queue_sum / steps,               # halting vehicles on all approach lanes
        "max_queue_veh": max_queue,
        "avg_backlog_veh": backlog_sum / steps,           # vehicles unable to enter the network
        "teleports": teleports,
        "switches": sum(i.switches for i in inters.values()),
        "short_green_frac": float(np.mean([g < SHORT_GREEN for i in inters.values() for g in i.green_lengths] or [0])),
        "mean_green_s": float(np.mean([g for i in inters.values() for g in i.green_lengths] or [0])),
        "max_red_s": max(i.max_red for i in inters.values()),
        "aborted": aborted,
        "sim_time_s": t,
        "wall_time_s": time.perf_counter() - t0,
        "left_in_network": len(in_net),
        # network queue averaged per minute (for plots)
        "queue_per_min": [float(np.mean(q_series[i:i + 60])) for i in range(0, len(q_series), 60)],
    }


class FixedTime:
    """Fixed-time plan: the same green durations at both junctions; junction J2 shifted by `offset`.
    greens: list of 4 green durations (s); each green is followed by YELLOW + ALL_RED.
    A per-junction plan can be given as greens={'J1': [...], 'J2': [...]} (same cycle length)."""
    fixed = True

    def __init__(self, greens, offset=0.0):
        self.greens = greens if isinstance(greens, dict) else {j: list(greens) for j in TLS_IDS}
        self.offset = {"J1": 0.0, "J2": float(offset)}
        self.cycle = {j: sum(g) + N_PHASES * TRANSITION for j, g in self.greens.items()}

    def phase_at(self, j, t):
        pos = (t - self.offset[j]) % self.cycle[j]
        for p, g in enumerate(self.greens[j]):
            if pos < g:
                return p
            pos -= g + TRANSITION
            if pos < 0:
                return (p + 1) % N_PHASES  # inside the transition: already heading to p+1
        return 0
