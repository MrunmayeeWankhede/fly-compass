"""Full eight-neuron ring, simulated as a real circuit in KiCad's SPICE engine.

Run:   python ring_sim.py           (needs KiCad, numpy and matplotlib)
Makes: ring_sim.png

Every neuron is the circuit drawn in one-neuron/, plus its neighbour,
shared-inhibition and button resistors. The op-amps can be near-perfect or can
have the limits printed in the MCP6004 datasheet (Microchip DS20001733L).

Activity 0 to 1 in fly_compass.py is 0 to 2.5 V here (FS). The supplies are
+2.5 V and -2.5 V. The clipping op-amps run from 0 V and +2.5 V, so their own
output limits do the clip(input, 0, 1).
"""
import ctypes as ct
import multiprocessing as mp
import os
import sys

import numpy as np

import fly_compass as model

NGSPICE = "/Applications/KiCad/KiCad.app/Contents/PlugIns/sim/libngspice.0.dylib"
N, FS = 8, 2.5

# Resistors in ohms. The self-to-neighbour balance (2.8 to 1) comes from the fly
# connectome (fly_connectome.py); the overall size, inhibition and drive were
# chosen so the ring works. The first design, still in fly_compass.py, used
# self 165k, next 71.5k and inh_out 17.8k.
# The shared-inhibition amplifier has a small gain
# (12.4k / 100k), so it cannot run out of voltage even with all eight neurons
# fully on. The 40.2k resistors make up for that: 100/40.2 * 12.4/100 = 0.31.
R = dict(feedback=100e3, self=76.8e3, next=215e3, drive=332e3, button=100e3,
         invert=100e3, smooth=100e3, inh_in=100e3, inh_fb=12.4e3, inh_out=40.2e3)
C_SMOOTH = 1e-6

# Op-amp limits: open-loop gain, bandwidth (Hz), how close the output gets to
# each supply (V), largest input offset (V)
IDEAL = dict(gain=1e6, gbw=1e6, swing=0.0, offset=0.0)
MCP6004 = dict(gain=10 ** (88 / 20), gbw=1e6, swing=0.025, offset=0.0045)

# Not modelled: noise, temperature, slew rate, supply noise.


def netlist(opamp, tol=0.0, cap_tol=0.0, presses=(), seconds=10.0, seed=None,
            inhib=1.0, start=None, ideal_offset=False):
    """SPICE text for one board. presses: list of (start, end, neuron 0-7)."""
    rng = np.random.default_rng(seed)
    r = lambda name: R[name] * (1 + rng.uniform(-tol, tol))
    off = lambda: 0.0 if ideal_offset else rng.uniform(-1, 1) * opamp["offset"]
    pole = opamp["gbw"] / opamp["gain"]
    L = ["fly compass ring",
         ".subckt opamp inp inn vcc vee out params: OFF=0",
         "Voff inp a dc {OFF}",
         "G1 0 x a inn 100u",
         "R1 x 0 %g" % (opamp["gain"] / 100e-6),
         "C1 x 0 %g" % (100e-6 / (2 * np.pi * pole * opamp["gain"])),
         "E1 y 0 x 0 1", "R2 y out 100",
         "Elo lo 0 vee 0 1", "Vlo lo2 lo %g" % opamp["swing"], "D1 lo2 x dlim",
         "Ehi hi 0 vcc 0 1", "Vhi hi hi2 %g" % opamp["swing"], "D2 x hi2 dlim",
         ".model dlim D N=0.01", ".ends",
         "Vp vdd 0 %g" % FS, "Vn vss 0 %g" % -FS]
    for i in range(N):
        pts = [(0.0, 0.0)]                       # button line: +FS own, -FS others
        for a, b, n in presses:
            v = FS if n == i else -FS
            pts += [(a, 0.0), (a + 1e-3, v), (b, v), (b + 1e-3, 0.0)]
        if pts[1:] and pts[1][0] == 0.0:
            pts = pts[1:]
        L.append("Vb%d b%d 0 PWL(%s)" % (i, i, " ".join("%g %g" % p for p in pts)))
        L += ["Rb%d b%d s%d %g" % (i, i, i, r("button")),
              "Rd%d vdd s%d %g" % (i, i, r("drive")),
              "Rs%d r%d s%d %g" % (i, i, i, r("self")),
              "Rl%d r%d s%d %g" % (i, (i - 1) % N, i, r("next")),
              "Rr%d r%d s%d %g" % (i, (i + 1) % N, i, r("next")),
              "Ri%d inh s%d %g" % (i, i, r("inh_out")),
              "Rf%d s%d amp%d %g" % (i, i, i, r("feedback")),
              "XA%d 0 s%d vdd vss amp%d opamp OFF=%g" % (i, i, i, off()),
              "Rg%d amp%d q%d %g" % (i, i, i, r("invert")),
              "Rh%d q%d clip%d %g" % (i, i, i, r("invert")),
              "XB%d 0 q%d vdd 0 clip%d opamp OFF=%g" % (i, i, i, off()),
              "Rt%d clip%d c%d %g" % (i, i, i, r("smooth")),
              "Ct%d c%d 0 %g ic=%g" % (i, i, C_SMOOTH * (1 + rng.uniform(-cap_tol, cap_tol)),
                                       FS * (0 if start is None else start[i])),
              "XC%d c%d r%d vdd vss r%d opamp OFF=%g" % (i, i, i, i, off()),
              "Rn%d r%d t %g" % (i, i, r("inh_in"))]
    L += ["Rn t inh %g" % (r("inh_fb") * inhib),
          "XI 0 t vdd vss inh opamp OFF=%g" % off(),
          ".options method=gear reltol=1e-4",
          ".save " + " ".join("v(r%d)" % i for i in range(N)) + " v(inh)",
          ".tran 5m %g 0 20m uic" % seconds, ".end"]
    return L


class _Vec(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("type", ct.c_int), ("flags", ct.c_short),
                ("real", ct.POINTER(ct.c_double)), ("comp", ct.c_void_p), ("length", ct.c_int)]


_lib, _keep, _log = None, [], []


def _spice():
    global _lib
    if _lib is None:
        _lib = ct.CDLL(NGSPICE)
        text = ct.CFUNCTYPE(ct.c_int, ct.c_char_p, ct.c_int, ct.c_void_p)
        stop = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_bool, ct.c_bool, ct.c_int, ct.c_void_p)
        _keep.extend([text(lambda s, i, u: (_log.append(s.decode(errors="replace")), 0)[1]),
                      text(lambda s, i, u: 0), stop(lambda *a: 0)])
        _lib.ngGet_Vec_Info.restype = ct.POINTER(_Vec)
        _lib.ngSpice_Init(*_keep, None, None, None, None)
    return _lib


def run(lines, seconds):
    """Simulate; returns times and activity (0 to 1), one column per neuron."""
    s = _spice()
    _log.clear()
    s.ngSpice_Circ((ct.c_char_p * (len(lines) + 1))(*[x.encode() for x in lines], None))
    s.ngSpice_Command(b"run")

    def vec(name):
        p = s.ngGet_Vec_Info(name.encode())
        if not p or not p.contents.length:
            raise RuntimeError("no result for %s:\n%s" % (name, "\n".join(_log[-15:])))
        return np.ctypeslib.as_array(p.contents.real, (p.contents.length,)).copy()

    t = vec("time")
    if t[-1] < 0.999 * seconds:
        raise RuntimeError("stopped early at %.3f s:\n%s" % (t[-1], "\n".join(_log[-15:])))
    out = np.array([vec("r%d" % i) for i in range(N)]).T / FS
    s.ngSpice_Command(b"destroy all")
    s.ngSpice_Command(b"remcirc")
    return t, out


# One long run per board: press each button once for 0.5 s, then wait 10 s.
# The order includes moves of 1, 2, 3 and 4 steps around the ring.
ORDER, PRESS, HOLD = (0, 1, 3, 6, 2, 7, 5, 4), 0.5, 10.0


def board(args):
    """Final activity after each button's 10 s wait: array [button, neuron]."""
    opamp, tol, cap_tol, seed = args
    slot = PRESS + HOLD
    presses = [(0.1 + k * slot, 0.1 + k * slot + PRESS, n) for k, n in enumerate(ORDER)]
    total = 0.1 + slot * N
    t, r = run(netlist(opamp, tol, cap_tol, presses, total, seed), total)
    end = np.empty((N, N))
    for k, n in enumerate(ORDER):
        when = 0.1 + (k + 1) * slot - 0.01
        end[n] = [np.interp(when, t, r[:, i]) for i in range(N)]
    return end


def held(end):
    """Pass test: the bump's centre is within half a step of the button, its
    peak is above 0.5, and neurons three or more steps away are below 0.1.
    (The centre, not the peak: here three neurons are equally bright.)"""
    angle = 2 * np.pi * np.arange(N) / N
    turn = np.exp(1j * (angle[None, :] - angle[:, None]))
    centre = np.angle((end * turn).sum(-1)) / (2 * np.pi / N)
    far = np.where(model.DIST >= 3, end, 0).max(-1)
    return (abs(centre) < 0.5) & (end.max(-1) > 0.5) & (far < 0.1)


def boards(pool, opamp, tol, cap_tol=0.10, count=200):
    return np.array(pool.map(board, [(opamp, tol, cap_tol, s) for s in range(count)], chunksize=5))


def main():
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # Same button presses as fly_compass.py, with every resistor exactly on value.
    presses = [(0.5, 1.0, 1), (5.0, 5.5, 5)]
    t, ideal = run(netlist(IDEAL, presses=presses), 10)
    t2, real = run(netlist(MCP6004, presses=presses, ideal_offset=True), 10)
    model.DT = 0.001
    inhib = R["feedback"] / R["inh_out"] * R["inh_fb"] / R["inh_in"]
    gain = lambda name: R["feedback"] / R[name]
    weights = gain("self") * (model.DIST == 0) + gain("next") * (model.DIST == 1) - inhib
    want = model.simulate(presses, 10, weights, gain("drive"))
    grid = (np.arange(len(want)) + 1) * model.DT
    on_grid = lambda tt, r: np.array([np.interp(grid, tt, r[:, i]) for i in range(N)]).T
    ideal, real = on_grid(t, ideal), on_grid(t2, real)
    k = int(4.9 / model.DT)
    print("near-perfect op-amps, largest difference from the model: %.3f" % abs(ideal - want).max())
    for name, r in (("model", want), ("near-perfect op-amps", ideal), ("MCP6004 limits, no offset", real)):
        print("bump at 4.9 s, %-26s" % name, np.round(r[k], 2) + 0.0)

    # 200 boards each: resistors off by up to tol, capacitors by up to 10 %,
    # and every op-amp with its own offset inside the datasheet limit.
    tols = [1, 5, 10]
    with mp.Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        ends = [boards(pool, MCP6004, x / 100) for x in tols]
    good = [int(held(e).all(1).sum()) for e in ends]
    for x, g, e in zip(tols, good, ends):
        print("+/-%d%% resistors, MCP6004 limits: %d of 200 boards hold all 8 headings; "
              "%.1f%% of headings held; weakest peak %.2f" % (x, g, 100 * held(e).mean(), e.max(-1).min()))

    blue, orange, ink, soft = "#257de0", "#f47230", "#191919", "#666666"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": soft, "xtick.color": soft,
                         "ytick.color": soft, "axes.edgecolor": "#cccccc", "axes.titlesize": 11,
                         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(8, 6.8), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    ax = fig.add_subplot(gs[0, :])
    ramp = LinearSegmentedColormap.from_list("blue", ["#f3f7fc", blue, "#0b2f5c"])
    im = ax.imshow(np.clip(real[::10], 0, 1).T, aspect="auto", origin="lower", extent=[0, 10, 0.5, 8.5],
                   cmap=ramp, vmin=0, vmax=1, interpolation="nearest")
    ax.set(xlabel="Time (s)", ylabel="Neuron in ring", yticks=range(1, 9), ylim=(0.5, 9.5))
    ax.set_title("The simulated circuit remembers the last button pressed")
    for a, n in ((0.5, 2), (5.0, 6)):
        ax.plot([a, a + 0.5], [8.75, 8.75], color=ink, lw=3, solid_capstyle="butt")
        ax.text(a + 0.6, 8.98, "press button %d" % n, va="center")
    fig.colorbar(im, ax=ax, label="Activity (0 to 1)", ticks=[0, 0.5, 1]).outline.set_visible(False)

    x8, w = np.arange(1, 9), 0.36
    ax = fig.add_subplot(gs[1, 0])
    ax.bar(x8 - 0.2, want[k], w, color=blue, label="Python model")
    ax.bar(x8 + 0.2, real[k], w, color=orange, label="Circuit, MCP6004 limits")
    ax.set(xlabel="Neuron in ring", ylabel="Activity at 4.9 s", xticks=x8, ylim=(0, 1.3), yticks=[0, 0.5, 1])
    ax.set_title("Three neurons hold the bump")
    ax.legend(frameon=False, loc="upper right", fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    x3 = np.arange(len(tols))
    ax.bar(x3, good, 0.5, color=orange)
    for x, v in zip(x3, good):
        ax.text(x, v + 4, str(v), ha="center", fontsize=9)
    ax.set(xlabel="Resistor tolerance", ylabel="Working boards out of 200", ylim=(0, 220),
           yticks=[0, 50, 100, 150, 200])
    ax.set_xticks(x3)
    ax.set_xticklabels(["±%d%%" % x for x in tols])
    ax.set_title("Simulated circuits that pass")
    fig.savefig("ring_sim.png", dpi=200)


if __name__ == "__main__":
    main()
