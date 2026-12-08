"""Create the same replay protocol for any compatible static-scene bundle/videos."""
import argparse
from pathlib import Path

import av
import numpy as np

from world_harness.core import write, sha
from .store import verify_world

POLICY=dict(harness_version='harness_v1',world_update_policy='all_reviewed_support_layered_scene_v1',generation_seed=42,frames=None,previous_extra_frame=None,fit_views=[1,3,4,5],validation_views=[2],
    alignment_relative_tolerance=.05,plane_relative_tolerance=.03,depth_relative_tolerance=.08,
    protected_pixel_regression_max=.01,history_relative_change_max=.05,min_coverage_gain=.01,
    max_operations=None,selection_policy='all_major_regions_v1',selection_focus='spatial_entities_v1',
    entity_update_policy='coarse_entity_expansion_v1',extraction_policy='vlm_sam_mask_first_v1',max_draft_attempts=4,plane_grid_resolution=160,
    geometry_adaptation='frozen_world_observation_fit_v1',publication_standard='coarse_reference',allow_single_view=True)


def configure(world, initial, videos, output):
    from world_harness.core import read
    verify_world(read(world));records=[]
    for video in videos:
        video=Path(video).resolve()
        with av.open(str(video)) as stream:
            meta=stream.streams.video[0];fps=float(meta.average_rate)
            count=sum(1 for _ in stream.decode(video=0))
        records.append(dict(path=str(video),sha256=sha(video),frames=count,fps=fps,geometry_cache=None))
    if not records or min(r['frames'] for r in records)<5:raise ValueError('At least five video frames required')
    if len({(r['frames'],r['fps']) for r in records})!=1:
        raise ValueError('This replay adapter requires equal segment frame counts and rates')
    frames=np.linspace(0,records[0]['frames']-1,5).astype(int).tolist()
    policy=dict(POLICY,frames=frames,previous_extra_frame=frames[-2])
    output=Path(output).resolve()
    config=dict(output=str(output),base_world=str(Path(world).resolve()),initial_image=str(Path(initial).resolve()),
                policy=policy,videos=records,scope='offline scene maintenance development; not causal video-generation validation')
    if (output/'config.json').exists():raise FileExistsError('Use a new replay directory')
    write(output/'config.json',config)
    from .agent_config import ensure
    ensure(output)
    return output/'config.json'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--world',required=True);p.add_argument('--initial',required=True)
    p.add_argument('--videos',nargs='+',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(configure(a.world,a.initial,a.videos,a.output))
