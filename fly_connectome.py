"""Compare the ring's connection strengths with a real fly's wiring.

Run:   python fly_connectome.py     (needs numpy, pandas and matplotlib)
Makes: fly_connectome.png

Data: hemibrain connectome v1.2 (Janelia, one adult female fly), file
exported-traced-adjacencies-v1.2.tar.gz from storage.googleapis.com/hemibrain.
Only the compass cells were kept, in connectome/. To rebuild that folder:
      python fly_connectome.py --extract FOLDER_WITH_THE_UNPACKED_CSV_FILES

Method: the 46 E-PG neurons (which hold the bump) are split into eight groups
by position. For each group, count the synapses reaching E-PGs 0 to 4 steps
away, directly or through one cell in between. Each count is divided by all the
traced synapses the receiving cell gets, and the two halves of a two-step path
are multiplied. This treats every synapse as equally strong, which is a guess.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

import fly_compass as model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "connectome")
N = 8
# Cells in the middle of a two-step path. Signs follow the transmitters found
# by Turner-Evans et al. 2020: acetylcholine excites; glutamate (Delta7) and
# GABA (ring neurons) quiet.
EXCITE = {"P-EG": ["PEG"], "P-EN1": ["PEN_a(PEN1)"], "P-EN2": ["PEN_b(PEN2)"]}
QUIET = {"Delta7": ["Delta7"], "Ring neurons": None}      # None: every ER type


def extract(folder):
    n = pd.read_csv(os.path.join(folder, "traced-neurons.csv")).fillna("")
    c = pd.read_csv(os.path.join(folder, "traced-total-connections.csv"))
    names = ["EPG"] + sum((v for v in (*EXCITE.values(), *QUIET.values()) if v), [])
    keep = n[n.type.isin(names) | n.type.str.match(r"ER\d")].copy()
    keep["total_input"] = keep.bodyId.map(c.groupby("bodyId_post").weight.sum()).fillna(0).astype(int)
    epg = set(n[n.type == "EPG"].bodyId)
    ids = set(keep.bodyId)
    c = c[c.bodyId_pre.isin(ids) & c.bodyId_post.isin(ids)
          & (c.bodyId_pre.isin(epg) | c.bodyId_post.isin(epg))]
    os.makedirs(DATA, exist_ok=True)
    keep.to_csv(os.path.join(DATA, "neurons.csv"), index=False)
    c.to_csv(os.path.join(DATA, "connections.csv"), index=False)
    print("saved %d neurons and %d connections" % (len(keep), len(c)))


def group(instance, pairing):
    """Heading 0-7. Around the ring the E-PG positions run L1 R8 L2 R7 L3 R6 ...
    so each L can be paired with the R on either side (pairing 0 or 1)."""
    side, k = re.search(r"_([LR])(\d)$", instance).groups()
    return (int(k) - 1) % N if side == "L" else (8 + pairing - int(k)) % N


def by_distance(neurons, links, pairing):
    """Strength reaching a neuron from the group 0-4 steps away, for each path."""
    total = neurons.set_index("bodyId").total_input
    epg = neurons[neurons.type == "EPG"]
    g = np.array([group(i, pairing) for i in epg.instance])

    def share(pre, post, scale=True):
        m = links.pivot_table(index="bodyId_pre", columns="bodyId_post", values="weight", aggfunc="sum")
        m = m.reindex(index=pre, columns=post).fillna(0)
        return (m / total.reindex(post).values if scale else m).values

    def fold(p):
        k = np.array([[p[np.ix_(g == a, g == b)].sum(0).mean() for b in range(N)] for a in range(N)])
        return np.array([k[model.DIST == d].mean() for d in range(5)])

    ids = epg.bodyId.values
    out = {"Direct": fold(share(ids, ids))}
    for name, types in {**EXCITE, **QUIET}.items():
        sel = neurons.type.isin(types) if types else neurons.type.str.match(r"ER\d")
        mid = neurons[sel].bodyId.values
        out[name] = fold(share(ids, mid) @ share(mid, ids))
    return out, fold(share(ids, ids, scale=False))


def analyse():
    neurons = pd.read_csv(os.path.join(DATA, "neurons.csv"))
    links = pd.read_csv(os.path.join(DATA, "connections.csv"))
    runs = [by_distance(neurons, links, p) for p in (0, 1)]
    paths = {k: (runs[0][0][k] + runs[1][0][k]) / 2 for k in runs[0][0]}
    counts = (runs[0][1] + runs[1][1]) / 2
    up = sum(paths[k] for k in ("Direct", *EXCITE))
    loops = sum(paths[k] for k in EXCITE)
    down = sum(paths[k] for k in QUIET)
    return paths, counts, up, loops, down


RING = np.array([1, 2, 2, 2, 1])            # how many neurons sit at each distance
OURS_UP = np.array([model.SELF, model.NEXT, 0, 0, 0])
OURS_DOWN = np.full(5, model.INHIB)


def scaled(kernel, target):
    """One multiplier, so the total over the ring equals our design's total."""
    return kernel * (target * RING).sum() / (kernel * RING).sum()


def headings_held(up, down, seconds=10):
    """Press each button for 0.5 s, wait, and check the bump's centre is still
    within half a step of that button and the far neurons are quiet. The
    connections are up to 1 % off, as on a real board: a perfectly even ring can
    balance on a bump that any real board would lose."""
    uneven = 1 + np.random.default_rng(1).uniform(-0.01, 0.01, (N, N))
    w, ok, last = (up[model.DIST] - down[model.DIST]) * uneven, 0, None
    angle = 2 * np.pi * np.arange(N) / N
    for n in range(N):
        r = model.simulate([(0, 0.5, n)], 0.5 + seconds, w)[-1]
        centre = np.angle((r * np.exp(1j * (angle - angle[n]))).sum()) / (2 * np.pi / N)
        ok += bool(abs(centre) < 0.5 and r.max() > 0.5 and r[model.DIST[n] >= 3].max() < 0.1)
        last = r if n == 0 else last
    return ok, last


def main():
    import matplotlib.pyplot as plt
    paths, counts, up, loops, down = analyse()
    fly_up, fly_loops, fly_down = scaled(up, OURS_UP), scaled(loops, OURS_UP), scaled(down, OURS_DOWN)
    show = lambda v: "  ".join("%5.2f" % x for x in v)
    print("steps away around the ring:            0      1      2      3      4")
    print("E-PG to E-PG synapses per neuron   ", "  ".join("%5.1f" % x for x in counts))
    for k, v in paths.items():
        print("%-13s share of input, x1000 " % k, show(v * 1000))
    print("Exciting: our design                ", show(OURS_UP))
    print("Exciting: fly, scaled               ", show(fly_up))
    print("Exciting: fly, two-step paths only  ", show(fly_loops))
    print("Quieting: our design                ", show(OURS_DOWN))
    print("Quieting: fly, scaled               ", show(fly_down))
    model.DT = 0.01
    for name, u, d in (("our design", OURS_UP, OURS_DOWN), ("fly pattern", fly_up, fly_down),
                       ("fly, two-step excitation only", fly_loops, fly_down),
                       ("fly-like, rebalanced", np.array([1.30, 0.465, 0, 0, 0]), np.full(5, 0.31))):
        ok, r = headings_held(u, d)
        print("%-30s holds %d of 8 headings; bump:" % (name, ok), np.round(r, 2) + 0.0)

    ink, soft = "#191919", "#666666"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": soft, "xtick.color": soft,
                         "ytick.color": soft, "axes.edgecolor": "#cccccc", "axes.titlesize": 11,
                         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), layout="constrained", sharey=True)
    x = np.arange(5)
    for ax, ours, fly, title in ((axes[0], OURS_UP, fly_up, "Exciting: the fly favours itself, not neighbours"),
                                 (axes[1], OURS_DOWN, fly_down, "Quieting: broad in both")):
        for dx, v, c, lab in ((-0.2, ours, "#257de0", "Our design"), (0.2, fly, "#f47230", "Fly, scaled")):
            ax.bar(x + dx, v, 0.36, color=c, label=lab)
            for a, b in zip(x + dx, v):
                if b > 0:
                    ax.text(a, b + 0.03, "%.1f" % b, ha="center", fontsize=8.5)
        ax.set(xticks=x, ylim=(0, 2.2), yticks=[0, 0.5, 1, 1.5, 2], xlabel="Steps away around the ring")
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    axes[0].set_ylabel("Strength")
    fig.savefig("fly_connectome.png", dpi=200)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--extract":
        extract(sys.argv[2])
    else:
        main()
