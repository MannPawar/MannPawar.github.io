# Mann Pawar

Personal site: https://mannpawar.github.io

Researcher in applied machine learning on behavioral data: modeling and supporting how people behave and decide.

Static files, no build step. `index.html` is the home page and `read.html` is everything on one plain page, for quick reading and
for browsers that can't run the home page.

## The home page

The portrait grows from one dot, and each project has a pattern of its own. Every one is a small neural cellular automaton: a grid of
cells that all run the same network, each looking only at its neighbors. Tear a piece off and the cells around the hole regrow it.
The method follows Mordvintsev et al., [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) (Distill, 2020), and
Niklasson et al., [Self-Organising Textures](https://distill.pub/selforg/2021/textures/) (Distill, 2021).

- The portrait network has 20,160 parameters. Its cells also know where they sit in the picture; without that it only made a blur.
- Each pattern network has 7,776 parameters. It learned from one drawn example, by matching small patches (sliced Wasserstein distance).
- `grow.js` runs them live on the graphics chip with WebGL2 and no libraries. `weights.js` holds the trained weights.

To train them again (PyTorch and a CUDA graphics card), then write `weights.js`:

    python training/prepare.py assets/portrait.jpg
    python training/learn.py face4 4500 --school 500 --batch 4 --steps 64 100
    python training/weave.py 2400 all
    python training/weave.py 1600 chess valorant
    python training/export.py face4 all chess

## The island

`island/` is a place that exists only inside a neural network. Its memory is 64 numbers. One half of the network changes them when the
visitor moves; the other half turns them into a view, working out for every pixel which way the surface faces, how near it is and what it
is. The page holds no map, no 3D model and no game engine. The network has 6,257,820 parameters (`dream.bin`, 7 MB, downloaded only when
someone opens the island).

- `dream.js` runs the network: the memory on the processor, the drawing on the graphics chip with WebGL2. No libraries.
- `world.js` is walking, the landmarks and their cards. `inside.js` is the look inside the memory.
- Each landmark has an address, such as `island/#scanner`, and opens the matching project screen on the home page.

It learned from an island written in code (`island/training/island.py`), which the page never runs. To train it again (PyTorch and a CUDA
graphics card), from `island/training`:

    python dream.py sight.pt 80
    python steps.py sight.pt walk.pt 25 10000
    python export.py walk.pt ..

The published network had more training than this: it was trained in several rounds, each starting from the last.
"Dreamer", the poem at the open book, is by Mann Pawar.

## The swarm

HIVE MIND's screen opens "Think with a swarm" (`swarm.js`, `swarm.css`): 49 simulated people pull a puck toward an answer together with
the visitor, who can set how often their hunches are right. The rules are in `swarm-sim.js`. It is a simplified model, not the commercial
Swarm AI algorithm or any study's method. Its chart is measured by `node training/swarm-curve.mjs 6000 760 640`: the swarm does no better
than a show of hands. Nothing is stored or sent.

## Ideas and methods

These inspired the site. No code was taken from them.

- Portrait: [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), Mordvintsev, Randazzo, Niklasson and Levin, Distill, 2020 ([code](https://github.com/distillpub/post--growing-ca))
- Project backgrounds: [Self-Organising Textures](https://distill.pub/selforg/2021/textures/), Niklasson, Mordvintsev, Randazzo and Levin, Distill, 2021 ([code](https://github.com/distillpub/post--selforg-textures))
- Island: [neural-simulators](https://github.com/JordyKieto/neural-simulators), [tiny-world-model](https://github.com/ayush29feb/tiny-world-model), [tinywmcraft](https://github.com/Maharishiva/tinywmcraft), [pacworld](https://github.com/Sudish30/pacworld), and [World Models](https://worldmodels.github.io/), Ha and Schmidhuber, 2018
- Looking inside the island's memory: [grid_and_place](https://github.com/grasp-lyrl/grid_and_place) and [grid-pattern-formation](https://github.com/ganguli-lab/grid-pattern-formation)

## Picture credits

- Wren Building and Lord Botetourt statue, c. 1905–1926, postcard by Louis Kaufman & Sons, public domain (Wikimedia Commons)
- Rajabai Clock Tower, photo by Deepak Bhandari, Pexels licence
- Harvard Medical School, Boston, Mass., postcard by Detroit Publishing Co., 1913–18, New York Public Library, public domain (Wikimedia Commons)
- The Chess Players, Thomas Eakins, 1876, The Metropolitan Museum of Art, CC0
- Beth Israel Deaconess Medical Center, East Campus, photo by Tim Pierce, CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/), cropped and shown in greyscale (Wikimedia Commons)
- Portrait: Mann Pawar's own photo

All archival pictures are shown in greyscale.
