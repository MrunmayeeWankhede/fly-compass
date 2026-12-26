# Fly compass

A circuit board design that remembers a direction the way a fruit fly's brain does. It is a
design study: the board has been drawn, checked and simulated, but never built.

![The finished board in 3D](images/board-3d.png)

*KiCad has no 3D model for the knob, so only its holes show in the centre.*

## The idea

A fruit fly has a ring of brain cells, called E-PG neurons, that act as a compass. One patch of
the ring is active at a time, and its position marks the fly's heading. The patch, or "bump",
stays in place even when nothing is pushing it.

This board copies that with eight electronic neurons in a ring. Press one of eight buttons and
the lights around it come on. Let go and they stay on: the board remembers the direction.

## How it works

- **Each neuron excites itself and its two neighbours**, so a bump keeps itself going.
- **One shared signal quiets every neuron**, more strongly when more are active. This stops
  the bump from spreading around the ring.
- **A small constant push** goes to every neuron.
- **A button** quiets all eight neurons but pushes its own twice as hard, so the bump moves there.
- **The knob** weakens the shared quieting. Turn it down and the bump widens, until all eight
  neurons switch on and the direction is lost.

There is no processor or software on the board. The memory is in the loop of amplifiers.

## What came from the fly

The hemibrain connectome is a map of the connections in one fly's brain. Its 46 E-PG neurons
were sorted into eight groups. Each group excites itself 2.8 times as strongly as each neighbour,
and the board's resistors use that same balance.

Only that balance comes from the fly. The overall strength, the quieting and the constant push
were chosen so that the ring works. Counting synapses also assumes they are all equally strong,
which is a guess.

![Wiring compared with the fly](fly_connectome.png)

*"Our design" in this chart is the first version, before it was changed to match the fly. The
board now uses 1.3 for itself, 0.47 for each neighbour and 0.31 for the shared quieting. That
keeps the fly's balance at a lower overall strength.*

## Results

These are simulations of the finished schematic, including the amplifiers' real limits. Each
simulated board had slightly wrong part values, as real parts do.

| Test | Result |
|---|---|
| Boards with 1% resistors that held all 8 directions | 200 of 200 |
| Boards with 5% resistors that held all 8 directions | 188 of 200 |
| 1% resistors, USB at 4.5 V and at 5.25 V | 50 of 50 at each |
| Bump forms at power-on and the next button moves it | 60 of 60 |
| KiCad's schematic check (ERC) | nothing reported |
| KiCad's board check (DRC) | nothing reported |

The bump covers three neurons. The middle one marks the direction. The picture below is from the
earlier ring simulation, before the buttons, lights and knob were designed. That is why its
5% count (194) differs from the table.

![The ring remembers the last button](ring_sim.png)

## The board

- 110 mm square, four copper layers, 213 parts, all on the front.
- One neuron was laid out and wired, then copied around the ring in 45 degree turns.
- Powered by 5 V from USB-C, split into +2.5 V and -2.5 V.
- The neighbour connections and the shared signals run in circles on the back.

![The back of the board](images/board-back.png)

## Not done or not known

- Nothing has been built or measured.
- Electrical noise, heat, the USB power parts and the copper tracks were not simulated.
- The exact LED and fuse are not chosen, and the other part choices are proposals.
- The board has not been compared with a real manufacturer's limits.
- The bump does not turn when the board moves. That is an idea for version two.
- A quick search found no other analog board with resistor values taken from a connectome. That
  is not proof that none exists.

## Files

| File | What it is |
|---|---|
| `fly-compass-board/` | The KiCad project: open `fly-compass-board.kicad_pro` |
| `fly-compass-board/manufacturing/gerbers.zip` | Copper, mask, printing and drill files for a board maker |
| `fly-compass-board/manufacturing/parts-list.csv` | Every part, with quantities |
| `fly-compass-board/manufacturing/positions.csv` | Where a machine would place the 204 surface parts |
| `fly-compass-board/manufacturing/schematic.pdf` | The schematic, to read without KiCad |
| `one-neuron/` | The first single-neuron drawing |
| `fly_compass.py` | The first model of the ring, with the first design's strengths |
| `ring_sim.py` | Circuit simulation of the ring with the chosen strengths |
| `fly_connectome.py` | The comparison with the fly's wiring |

## Data credit

Fly wiring data: [hemibrain connectome v1.2](https://www.janelia.org/project-team/flyem/hemibrain),
Janelia FlyEM, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes: only the compass cells and their connections were kept, in `connectome/`.
The data is described in this paper: https://elifesciences.org/articles/57443

## References

- Fly compass region connectome: https://doi.org/10.7554/eLife.66039
- Connectome-based model of the compass circuit: https://www.biorxiv.org/content/10.1101/2025.05.26.655406v1
- Lu.i electronic neuron PCB: https://github.com/giant-axon/lu.i-neuron-pcb
- Software fly compass on a microcontroller: https://github.com/CircuitGhost/drosophila-connectome-esp32
