"""Eight-neuron model of the fruit fly compass ring.

Run:   python fly_compass.py        (needs numpy and matplotlib)
Makes: fly_compass.png

Each neuron follows   TAU * dr/dt = -r + clip(input, 0, 1)
where 0 and 1 stand for the lowest and highest output of its amplifier.
Change the numbers under SETTINGS and run it again.
"""
import numpy as np
import matplotlib.pyplot as plt

# ---------------- SETTINGS ----------------
N = 8            # neurons in the ring
TAU = 0.1        # seconds: 100 kohm x 1 uF
R_F = 100.0      # kohm, feedback resistor in every neuron
R_SELF = 165.0   # kohm, neuron to itself        (strength about 0.6)
R_NEXT = 71.5    # kohm, neuron to each neighbour (strength about 1.4)
R_INHIB = 143.0  # kohm, shared quieting signal   (strength about 0.7)
R_DRIVE = 332.0  # kohm, constant background push (about 0.3)
DT = 0.005       # seconds per simulation step
# ------------------------------------------
SELF, NEXT, INHIB, DRIVE = (R_F / r for r in (R_SELF, R_NEXT, R_INHIB, R_DRIVE))

idx = np.arange(N)
DIST = np.abs(idx[:, None] - idx[None, :])
DIST = np.minimum(DIST, N - DIST)          # steps apart around the ring


def ring(inhib=INHIB):
    """Connection strengths: W[i, j] is the effect of neuron j on neuron i."""
    return SELF * (DIST == 0) + NEXT * (DIST == 1) - inhib


def button(target):
    """Pressing a button pushes its neuron up and all the others down."""
    return np.where(idx == target, 1.0, -1.0)


def simulate(presses, seconds, W=None, drive=DRIVE):
    """presses: list of (start time, end time, neuron 0-7)."""
    W = ring() if W is None else W
    steps = int(round(seconds / DT))
    r, out = np.zeros(N), np.zeros((steps, N))
    for k in range(steps):
        push = sum((button(n) for a, b, n in presses if a <= k * DT < b), np.zeros(N))
        r = r + DT / TAU * (-r + np.clip(W @ r + drive + push, 0, 1))
        out[k] = r
    return out


def boards_test(tol, boards=200, seconds=10.0, seed=7):
    """Random boards with every resistor off by up to +/-tol, and up to
    +/-1 % of full scale of amplifier offset. Returns boards x 8 True/False:
    does the bump stay where the button put it?"""
    rng = np.random.default_rng(seed)
    e = lambda *shape: 1 + rng.uniform(-tol, tol, shape)
    W = (SELF * (DIST == 0) + NEXT * (DIST == 1)) * e(boards, N, N)
    W = W - INHIB * e(boards, 1, N) * e(boards, N, 1)
    drive = DRIVE * e(boards, N) + rng.uniform(-0.01, 0.01, (boards, N))
    r = np.zeros((boards, N, N))           # board, button pressed, neuron
    push = np.array([button(n) for n in idx])
    for k in range(int(round((0.5 + seconds) / DT))):
        u = r @ np.swapaxes(W, 1, 2) + drive[:, None, :] + (push if k * DT < 0.5 else 0)
        r = r + DT / TAU * (-r + np.clip(u, 0, 1))
    far_quiet = np.where(DIST >= 3, r, 0).max(-1) < 0.1
    return (r.argmax(-1) == idx) & (r.max(-1) > 0.5) & far_quiet


def main():
    demo = simulate([(0.5, 1.0, 1), (5.0, 5.5, 5)], 10.0)
    knob = np.arange(0, 151, 10)
    active = [(simulate([(0, 0.5, 0)], 15, ring(INHIB * k / 100))[-1] > 0.1).sum() for k in knob]
    peak = [simulate([(0, 0.5, 0)], 15, ring(INHIB * k / 100))[-1].max() for k in knob]
    tols = [1, 2, 5, 10]
    tests = [boards_test(t / 100) for t in tols]
    good = [int(t.all(1).sum()) for t in tests]

    print("strengths: self %.2f, neighbour %.2f, quieting %.2f, drive %.2f" % (SELF, NEXT, INHIB, DRIVE))
    print("bump at 4.9 s:", np.round(demo[int(4.9 / DT)], 2))
    print("bump at 9.9 s:", np.round(demo[int(9.9 / DT)], 2))
    for k, a, p in zip(knob, active, peak):
        print("quieting %3d%%: %d neurons active, peak %.2f" % (k, a, p))
    for t, g, x in zip(tols, good, tests):
        print("+/-%d%% parts: %d of 200 boards hold all 8 headings; %.1f%% of headings held" % (t, g, 100 * x.mean()))

    fig = plt.figure(figsize=(7.2, 6.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    ax = fig.add_subplot(gs[0, :])
    im = ax.imshow(demo.T, aspect="auto", origin="lower", extent=[0, 10, 0.5, 8.5],
                   cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.set(xlabel="Time (s)", ylabel="Neuron in ring", yticks=range(1, 9), ylim=(0.5, 9.5))
    ax.set_title("The bump stays after the button is released")
    for a, n in ((0.5, 2), (5.0, 6)):
        ax.plot([a, a + 0.5], [8.75, 8.75], color="black", lw=3, solid_capstyle="butt")
        ax.text(a + 0.6, 8.98, "press button %d" % n, va="center")
    fig.colorbar(im, ax=ax, label="Activity (0 to 1)", ticks=[0, 0.5, 1])

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(knob, active, "o-", color="#1F5FA8", ms=5)
    ax.set(xlabel="Quieting signal (% of design)", ylabel="Active neurons",
           xlim=(-6, 156), ylim=(0, 8.6), yticks=range(0, 9, 2), xticks=range(0, 151, 25))
    ax.set_title("Weak quieting spreads the bump")
    ax.grid(axis="y", color="0.9"); ax.set_axisbelow(True)

    ax = fig.add_subplot(gs[1, 1])
    p = np.array(good) / 200
    z = 1.96                                # Wilson 95 % interval
    mid = (p + z*z/400) / (1 + z*z/200)
    half = z * np.sqrt(p*(1-p)/200 + z*z/160000) / (1 + z*z/200)
    ax.errorbar(range(4), 100 * p, yerr=100 * np.array([np.maximum(p-(mid-half), 0), np.maximum(mid+half-p, 0)]),
                fmt="o", color="#1F5FA8", ms=6, capsize=3)
    ax.set(xlabel="Resistor tolerance", ylabel="Working boards (%)",
           xlim=(-0.5, 3.5), ylim=(-4, 106), yticks=range(0, 101, 25))
    ax.set_xticks(range(4)); ax.set_xticklabels(["±%d%%" % t for t in tols])
    ax.set_title("Use 1% resistors")
    ax.grid(axis="y", color="0.9"); ax.set_axisbelow(True)
    return fig


if __name__ == "__main__":
    fig = main()
    fig.savefig("fly_compass.png", dpi=200)
