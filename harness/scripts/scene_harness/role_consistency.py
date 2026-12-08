"""Execute explicit camera-only geometry policy without altering agent evidence."""
from pathlib import Path
ACTORS={'car','taxi','taxicab','bus','truck','van','motorcycle','bicycle','cyclist',
        'pedestrian','person','people','man','woman','child','elephant','turtle','animal',
        'boat','train','steam train','yellow taxi','yellow car','vehicle'}
POLICY='camera_navigation_secondary_actor_geometry_omission_v1'

def geometry_role(decision,scope):
    if scope=='camera_navigation_only' and decision['label'].strip().lower() in ACTORS:
        return 'background_dynamic'
    return decision['reference_role']

def correct(page,images,context,schema,instructions,config,response):
    # Compatibility entry: no second judge, no semantic resampling and no changed response.
    return response,Path(page)/'response.json'
