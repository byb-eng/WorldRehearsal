# WorldRehearsal

**A Training-Free Agent System for Control and Memory in Video World Models**

[Project page](https://worldrehearsal.github.io/) · [Interactive video comparisons](https://worldrehearsal.github.io/#explore) · [Runtime guide](docs/runtime.md)

Pretrained video world models can synthesize convincing scenes, yet often
drift from the requested camera motion or alter the world when the camera
returns. WorldRehearsal puts an agent in charge of planning and maintaining
the world state while a frozen video model generates the observations. The
agent rehearses each instruction in a coarse 3D scene, sends the generator a
rendered reference and prompt, and uses the resulting observations to update
its world state and retrieve evidence on later steps.

[![Reference and generation highlights](assets/worldrehearsal-highlights.webp)](assets/worldrehearsal-highlights.mp4?raw=true)

## Method

[![WorldRehearsal architecture showing scene construction, motion rehearsal, video generation, and the observation feedback loop](https://worldrehearsal.github.io/assets/images/method.svg)](https://worldrehearsal.github.io/#method)

## Results

The paper evaluates the harness on WBench and WorldMark across five frozen
video backbones. The gains below are measured in points and averaged equally
across backbones relative to their corresponding baselines.

| Benchmark | Navigation | Memory |
| --- | ---: | ---: |
| WBench | **+15.89** overall navigation | **+8.33** gated spatial consistency |
| WorldMark | **+47.78** across four navigation metric families | **+65.51** Revisit-Z |

Image quality is largely preserved on average, with changes varying by backbone.
The project page includes synchronized reference and generation videos and
comparisons with the unassisted backbones.

## Repository layout

```text
WorldRehearsal/
├── harness/
│   ├── scripts/
│   │   ├── scene_harness/    Scene construction, rendering, and observation updates
│   │   ├── world_harness/    World state, camera geometry, and visual memory
│   │   ├── wbench_harness/   Task motion and reference preparation
│   │   └── append_only_v2/   Registration of observations from successive segments
│   ├── far/                 Distant-background rendering
│   ├── profiles/            Native model conditioning profiles
│   └── release.json         Source checksums for the demo harness
├── backend_workers/         Native workers and generator input/output contracts
├── tests/                   Offline controller, memory, prompt, and camera checks
└── docs/                    Model timing, runtime inputs, and deployment prerequisites
```

Start with the [shared controller](harness/scripts/shared_harness_controller.py)
for the segment loop and the [view-memory module](harness/scripts/world_harness/view_memory.py)
for how the agent selects evidence. The controller supports MiniMax-H3,
LTX-2.5, Wan2.2-Fun-5B, Wan2.1-Fun-V1.1-1.3B, and Cosmos3-Nano through a
common harness with model-specific generation interfaces.

## Check the demo release

From the repository root, use Python 3.11 to verify the packaged source and run
the offline tests. These checks use synthetic fixtures and run without a GPU.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-checks.txt
python harness/scripts/shared_harness_entry.py --verify
python harness/scripts/shared_harness_controller.py --help
PYTHONPATH=harness/scripts:harness/far/scripts python -m unittest discover -s tests
PYTHONPATH=harness/scripts:harness/far/scripts python -m unittest test_far_harness
```

The demonstration release is based on the November 13, 2026 v2.1 integration.
Live generation requires a prepared scene, perception services, and an
existing generator worker with compatible model weights. The
[runtime guide](docs/runtime.md) describes the inputs to that path.
