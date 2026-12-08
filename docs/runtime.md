# Runtime guide

WorldRehearsal uses a common segment controller for each backbone. It checks
the camera trajectory against the native model timing, assembles reference
and prompt inputs, waits for a generator worker, and advances the scene state
from the generated observations.

## Code paths

| Stage | Source |
| --- | --- |
| Set up a fresh run and advance segments | [Shared controller](../harness/scripts/shared_harness_controller.py) |
| Install shared scene, foreground, memory, and model hooks | [Shared runtime](../harness/scripts/shared_harness_runtime.py) |
| Construct a reference, author a prompt, and review a segment | [Conditioning pipeline](../harness/scripts/scene_harness/conditioning.py) |
| Maintain persistent scene records | [SceneStore](../harness/scripts/scene_harness/store.py) |
| Select historical evidence for the agent | [View memory](../harness/scripts/world_harness/view_memory.py) |
| Transfer generator requests and check native delivery | [Worker interfaces](../backend_workers/) |
| Render distant geometry from the current camera | [Far-background runtime](../harness/far/scripts/far_runtime.py) |

The renderer's [C++ rasterizer](../harness/scripts/memobench_mesh_raster.cpp)
is compiled by the Python renderer on first use. The offline checks in the
README exercise source integrity and the Python contracts.

## Model timing

Each prepared segment must supply one camera sample per native video frame.
The rates below come from the [model contracts](../harness/scripts/model_contracts.py).

| Backbone | Controller key | Frames per segment | FPS | Backend configuration |
| --- | --- | ---: | ---: | --- |
| MiniMax-H3 | `h3` | 124 | 24 | `worker_profile` |
| LTX-2.5-22B | `ltx` | 129 | 24 | `native_ltx_queue` |
| Wan2.2-Fun-5B | `wan22` | 129 | 24 | `native_nano_service` |
| Wan2.1-Fun-V1.1-1.3B | `wan13` | 81 | 16 | `native_nano_service` |
| Cosmos3-Nano | `nano` | 121 | 24 | `native_nano_service` |

`native_nano_service` is the controller's queue field for both Wan variants
and Cosmos3-Nano. The selected model key determines the worker contract.

## Prepared inputs

The controller takes a JSON file through `--config`. Provide `root` for the
output directory, `task_case` for the prepared task directory, `model` for the
backbone, `perspective` for the viewpoint, and `controller_template` for the
local service and transport configuration. Supply the backend field in the
table above. The worker and perception services must be configured for the
deployment environment.

The task directory contains `config.json` with the segment camera arrays,
`t01/input/initial.png`, and `t01/reference/planned_world.json` with the
initial world and its geometry paths. First-person runs require `foreground`
with a prepared foreground receipt. Third-person runs require `actor_plan`
with the actor and camera trajectory. The
[shared runtime](../harness/scripts/shared_harness_runtime.py) validates these
inputs before generation.

Once the task and services are in place, `--prepare-only` binds the source and
task to the output directory and checks the run configuration. Starting
generation then uses the same configuration and the configured workers.

```sh
python harness/scripts/shared_harness_controller.py --config /path/to/run.json --prepare-only
```

The repository contains the demonstration harness and worker interfaces.
Live runs still require site-specific GPU environments, model weights,
perception endpoints, and task data. Some worker modules retain the original
experiment's deployment assumptions. The project page provides the published
video demonstrations.
