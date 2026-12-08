"""High-recall coarse entity maintenance, selected at observation boundaries."""
from pathlib import Path
from world_harness.core import read, sha

MODE='coarse_entity_expansion_v1'


def enabled(policy):
    return policy.get('entity_update_policy')==MODE


DISCOVERY='''
Favor recall: enumerate ALL visible objects and identifiable attached components useful
for locating the camera or recognizing this place, not just the most distinctive one.
There is no object-count quota. Ordinary objects can be useful spatial references.
Include partially seen or thin attached components when their visible extent is clear.
Do not merge every component into its host building or discard it for imperfect depth;
the later agent and geometry stages handle association and placement. Still avoid
undifferentiated background surfaces, tiny texture details, and invented objects.
'''

PLANNING='''
The update objective is to supply the next segment with MORE of the observed useful
entities. Actively add missing entities and complete missing parts on each new view.
Inventory all feasible VLM candidates; do not stop after choosing one easy object.
For every region report proxy_coverage: missing, partial, sufficient, or unknown,
judged from OLD PROXY renderings against observations, not merely an existing ID.
An existing host identity does NOT prove that its newly visible components exist in
the proxy. Never declare a wholly missing component covered by its host's ID.
Check the visible extent of each principal entity BEFORE selecting small components.
An identifiable large structure is not generic background just because it is attached
or occupies much of the image. Compare its silhouette and extent in the old render.
If substantial observed support is missing, propose a scoped completion as well as
useful attached components. An existing ID alone is not sufficient coverage.
Retaining a partial proxy is allowed when current evidence cannot support completion;
explain the concrete missing mask/localization/visibility evidence. Do not retain a
clearly incomplete principal entity merely to prioritize easier small additions.
Existing background scaffold may remain partial; it is not an expansion target.
Give every edited physical instance a matching inventory row with its operation ID;
do not group several instance operations under a different inventory ID.
Use a separate stable ID for a distinguishable attached component absent from the
proxy; it need not be freestanding. Use a scoped replacement when completing the
same entity, preserving its old support outside the edit. Do not replace a whole
building just to add a component. Never duplicate an already represented entity.
Single localized views, approximate depth, thin surfaces and minor attachment gaps
are acceptable for coarse reference. Uncertain historical correspondence alone is
not a reason to omit a clearly visible missing component: inspect the old proxy.
After rejection, correct the failed instance, support polygon or edit scope and keep
other useful operations. Do not relabel a missing candidate as reuse just because
its first placement failed. Reconsider unresolved candidates from prior rounds if
they are visible now; use current localized support, not invented old coordinates.
An empty update needs evidence that all useful visible entities are already covered
or cannot be localized/segmented. It is not a successful expansion. Fully covered
return views reuse geometry; never manufacture duplicate objects to meet a quota.
'''

REVIEW='''
Judge usefulness as a coarse spatial reference, not architectural reconstruction.
Accept recognizable observed components at approximately the right image location
and scale, even with rough depth, disconnected attachment, thin/partial surfaces or
minor floating edges. An attached component is not a duplicate merely because its
host already exists. Do not require physical welding or a complete host surface.
Reject wrong instances, gross image-space misplacement/scale, clearly duplicated
entities, destruction of old structures, or large unsupported foreground occluders.
If rejecting, name the failed region IDs and a concrete minimal correction; preserve
unaffected additions. Compare each entity in its actual support views. Missing from
an earlier view through occlusion or camera motion is not grounds for rejection.
'''


def unresolved_candidates(root,number):
    """Carry failed candidates forward without treating rejection as trusted geometry."""
    rows=[]
    if number<2:return rows
    for path in sorted((Path(root)/'rounds'/f't{number-1:03d}'/'attempts').glob('*/plan.json')):
        plan=read(path)
        for op in plan.get('operations',[]):
            rows.append(dict(region_id=op['region_id'],description=op['description'],
                source_plan=str(path.resolve()),source_sha256=sha(path),
                status='previous proposal; inspect current proxy before deciding coverage'))
    return rows
