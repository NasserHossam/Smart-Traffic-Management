"""Build the road network: a two-intersection arterial corridor (SUMO netconvert).

           N1            N2
           |             |
   W ---- J1 ---300m--- J2 ---- E        arterial: W <-> E (50 km/h)
           |             |
           S1            S2

Every approach has 3 lanes: lane 0 = right + through, lane 1 = through, lane 2 = left only.
Both junctions are signalised with 4 protected phases (EW through, EW left, NS through, NS left).
"""
import subprocess
from pathlib import Path
import sumo  # eclipse-sumo pip package: provides the SUMO binaries
from config import NET_DIR

SUMO_BIN = Path(sumo.SUMO_HOME) / "bin"
NET_FILE = NET_DIR / "corridor.net.xml"
SPEED = 13.89  # m/s = 50 km/h
LANES = 3

NODES = {"W": (-300, 0), "J1": (0, 0), "J2": (300, 0), "E": (600, 0),
         "N1": (0, 300), "S1": (0, -300), "N2": (300, 300), "S2": (300, -300)}
# Neighbours of each junction by compass direction
ARMS = {"J1": {"w": "W", "e": "J2", "n": "N1", "s": "S1"},
        "J2": {"w": "J1", "e": "E", "n": "N2", "s": "S2"}}
# For a vehicle ENTERING from arm d: (straight, left, right) exit arms
TURNS = {"w": ("e", "n", "s"), "e": ("w", "s", "n"), "n": ("s", "e", "w"), "s": ("n", "w", "e")}


def edge(a, b):
    return f"{a}_{b}"


def incoming_edges(j):
    """{arm: edge id} of the 4 edges entering junction j."""
    return {d: edge(nb, j) for d, nb in ARMS[j].items()}


def build():
    nod = ["<nodes>"]
    for n, (x, y) in NODES.items():
        t = "traffic_light" if n in ARMS else "dead_end"
        nod.append(f'  <node id="{n}" x="{x}" y="{y}" type="{t}"/>')
    nod.append("</nodes>")
    pairs = {tuple(sorted((j, nb))) for j in ARMS for nb in ARMS[j].values()}
    edg = ["<edges>"]
    for a, b in sorted(pairs):
        for u, v in ((a, b), (b, a)):
            edg.append(f'  <edge id="{edge(u, v)}" from="{u}" to="{v}" numLanes="{LANES}" speed="{SPEED}"/>')
    edg.append("</edges>")
    con = ["<connections>"]
    for j, arms in ARMS.items():
        for d, nb in arms.items():
            s, l, r = (arms[x] for x in TURNS[d])
            fe = edge(nb, j)
            con += [f'  <connection from="{fe}" to="{edge(j, r)}" fromLane="0" toLane="0"/>',
                    f'  <connection from="{fe}" to="{edge(j, s)}" fromLane="0" toLane="0"/>',
                    f'  <connection from="{fe}" to="{edge(j, s)}" fromLane="1" toLane="1"/>',
                    f'  <connection from="{fe}" to="{edge(j, l)}" fromLane="2" toLane="2"/>']
    con.append("</connections>")
    files = {"nod": nod, "edg": edg, "con": con}
    for k, lines in files.items():
        (NET_DIR / f"corridor.{k}.xml").write_text("\n".join(lines))
    cmd = [str(SUMO_BIN / "netconvert"), "-n", str(NET_DIR / "corridor.nod.xml"),
           "-e", str(NET_DIR / "corridor.edg.xml"), "-x", str(NET_DIR / "corridor.con.xml"),
           "--no-turnarounds", "true", "--tls.default-type", "static", "-o", str(NET_FILE)]
    subprocess.run(cmd, check=True)
    return NET_FILE


if __name__ == "__main__":
    print("written", build())
