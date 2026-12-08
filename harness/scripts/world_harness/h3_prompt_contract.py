"""Model-facing writing contract; geometry and agent evidence stay separate.

Based on MiniMax's Ref2VA writing guide, with a project-specific separation of
coarse spatial reference and photographic appearance. This is not a controller
for the renderer and does not promise that H3 will execute the requested motion.
"""
import re

LEGACY_POLICY = 'h3_spatial_reference_prompt_v1'
POLICY = 'h3_spatial_reference_prompt_v2'
SECTIONS = ('subject_definitions', 'summary', 'retention_analysis',
            'detailed_description', 'overall_soundscape', 'non_diegetic_music')


def contract(profile='ref2va', policy=POLICY):
    if profile not in ('ref2va', 'plain_diagnostic'):
        raise ValueError('Unknown H3 prompt profile')
    if policy not in (POLICY, LEGACY_POLICY):
        raise ValueError('Unknown H3 prompt policy')
    result = dict(policy=policy, profile=profile,
        image_role='Picture 1: actual opening view and observed photographic appearance',
        video_role='Video 1: coarse spatial placement, camera path and timing; only explicitly represented object motion',
        spatial_limits='Approximate silhouettes, scale, depth and occlusion order only where supported by actual reference geometry; not measured physical truth',
        appearance_source='Current RGB and only the explicitly admitted, object-bound memory evidence',
        excluded_video_roles=['color', 'texture', 'material', 'lighting', 'identity', 'written text',
                              'exact anatomy', 'fine deformation', 'surface style'],
        omitted_objects='Omission or a fixed coarse proxy does not authorize deletion or frozen natural activity',
        incidental_traffic='independent_incidental_traffic_v1: ongoing road travel may exit view; camera returns do not restore old traffic positions',
        history_image='Separate target-end condition only if explicitly supplied; not a new Picture label',
        audio_generation=False)
    if policy == POLICY:
        result.update(summary_prefix='[keyframe completion + reference generation]',
            retention='one labeled line per defined reference, with a fixed relationship marker',
            detail_words_guidance=[350,500],
            length_policy='official normal range; evidence limitations recorded, never invent details to fill it',
            static_landmark_predictions=False)
    return result


AUTHOR_INSTRUCTIONS = '''
MODEL-FACING PROMPT CONTRACT:
The structured input and your reasoning are for the harness. segment_prompt is
the video description H3 receives. Keep audit explanations in findings/reason.

Assign input roles explicitly. <Picture 1> supplies the actual opening view and
photographic appearance. <Video 1> supplies spatial layout, relative object
placement, camera movement and timing, plus object trajectories actually
represented in it. Coarse geometry limits surface detail; it does NOT make the
shown camera motion, progression or spatial placement optional. Ask to follow
the reference motion throughout, including its extent and ending view. Do not
qualify spatial following as "only coarse guidance" or "approximate placement".
It is not a source of colors, textures,
lighting, identity, lettering, fine anatomy or realistic surface appearance.
Use a short concrete reference-role statement in the prompt: real photographic
surfaces come from <Picture 1>, while <Video 1> guides spatial motion. In the
reference definitions/retention section explicitly exclude transfer of the grid,
gray proxy surfaces and simplified silhouettes as the finished visual style.
Do not describe the reference as a real video whose scenery must be copied or
continued. This task is keyframe completion + reference generation. No third
asset or numbered picture may be invented. An extra return_end image, when
supplied, is an endpoint condition, not a neutral historical Picture 2.

Separate camera motion from subject motion. Translate the commanded movement
into normal visual language: pull back/push forward, turn/pan, translate sideways,
etc., distinguishing translation from rotation and zoom. Use a fixed viewpoint
or field of view only when supported by the supplied path. Leave camera-induced
landmark displacement, entry/exit and occlusion to the reference video. Do NOT
narrate predicted movements of named static objects, even hedged as "may move"
or "could leave the frame". Do not add a guessed landmark choreography or
duplicate the reference as speculative prose. Explicit requested subject actions
and supported natural actor activity remain separate from camera-induced motion.
Keep uncertain correspondences in findings/reason, not segment_prompt. World coordinates,
transformation matrices and exact geometric distances remain in the plan, not
the final text. Preserve the intended direction, timing and task; do not add
camera tracking, cuts, pauses, new events or a new cinematic style.

For actors, describe supported natural activity independently from camera motion.
Missing or stationary coarse geometry does not mean a stationary person/car,
removal, rigid cutout or fixed limb pose. Explicit tracked motion controls only
the aspects it represents. Do not invent paths, contacts or task events. Use
current clothing/location to disambiguate actors; unresolved identity stays in
findings rather than in a lecture to H3. Keep offscreen/uncertain historical
appearances out even when phrased as a prohibition. Admitted memory describes
the correct object when it becomes relevant, not a rewind of scene state.

For incidental road traffic supported as driving by the current scene/task,
describe continued travel along the road, independently of camera motion;
vehicles may leave the frame and need not reappear on a camera return. Do not
preserve their initial screen arrangement or require them to accompany a camera
pullback. Keep parked/stopped vehicles distinct when there is evidence for that
state. A return revisits fixed places, not an earlier traffic configuration.
Do not invent a precise speed, route, turn or vehicle identity from one image.

Do not include engineering terms such as frozen trajectory, canonical IDs,
human rigs, root trajectories, confidence, backend, memory-policy names, tool
names or reconstruction instructions in segment_prompt. Standard film motion
terms are welcome when they describe visible behavior. Avoid empty adjectives,
contradictory prohibitions and invented details added only to reach a word count.

For prompt_contract.profile=ref2va use exactly these six English section headings
in order: subject_definitions:, summary:, retention_analysis:,
detailed_description:, overall_soundscape:, non_diegetic_music:.
Use the official reference-label roles and retention markers. Specify which
aspects of Video 1 are retained; fully_preserved applies only to its defined
spatial role, never its synthetic appearance. Begin summary with exactly
[keyframe completion + reference generation]. Define each reference on its own
line. Give each defined reference its own retention line, using its literal
angle-bracket label and one fixed marker: fully_preserved, partially_preserved,
attribute_transfer, or weak_reference. For example:
<Picture 1> ([Shot 1] first frame): fully_preserved - the actual opening image.
<Video 1> (camera progression and spatial layout): fully_preserved - its defined spatial role, excluding grid and proxy appearance.
If separately tracking reusable scene/actor appearance, define a <Subject N>
from supplied assets and reuse that meaning; this is not another input file.
Do not create subject labels merely to repeat every object in the image.
detailed_description starts with
brief observed style/context then [Shot 1]; use a single continuous shot for a
single continuous action. The official generation guide normally recommends
350-500 English words in this body, including grounded opening composition,
observed appearance and lighting, requested camera action and supported activity.
Do not pad with predictions, repeated commands or unsupported scene details.
If supplied evidence cannot support that detail, record the limitation in
findings/reason; do not silently present an abbreviated diagnostic as full compliance.
The remaining sections may be concise. Audio generation is disabled in this
project: set both audio fields to N/A and add no dialogue or music.

For profile=plain_diagnostic, express the SAME input-role distinction and action
requirements in concise flowing prose, without the six headings. This profile
is an explicit experiment, not the default production format.
'''

GUARD_INSTRUCTIONS = '''
Also enforce prompt_contract: Video 1 supplies spatial/camera guidance only,
within its coarse representational limits. The prompt must distinguish this
from Picture 1 photographic appearance, exclude synthetic grid/proxy appearance
transfer, and not freeze/delete actors merely because reference omits motion.
For incidental driving traffic, reject demands to preserve its initial screen
arrangement, accompany the retreating camera, or restore historical traffic on
return. This does not require moving a vehicle supported as parked/stopped.
Reject invented visual evidence, conflicting camera descriptions, numeric world
coordinates and internal implementation/audit language in the final prompt.
Reject speculative camera-induced choreography of named static landmarks
(predicted displacement, entrance, exit or occlusion), even if hedged with
"may" or "could". The reference supplies these changes directly. Reject wording
that uses coarse appearance as a reason to relax reference motion, progression,
extent or spatial placement. Keep correspondence uncertainty in audit fields.
Do not demand arbitrary length or additional visual details absent from evidence.
Check the declared profile's structure and asset labels. Allowed current visual
facts and reliable upcoming memories are different: an upcoming object's identity
need not be visible now, but it needs supported object/trajectory correspondence;
commanded projection alone must not override unresolved observed trajectory drift.
Reject wrong or unsupported geometry implications, such as claimed reference
motion for an object absent from it. This is an input audit, not a quality score.
For the v2 contract, also check the exact summary task prefix, one retention
entry per defined reference and fixed relationship markers. The official normal
body length is guidance, not permission to invent content; require any material
departure to be acknowledged in findings/reason. Preserve identity as visibility
changes, not the opening composition or continuous visibility of every object.
The supplied deterministic_prompt_format is the program's result for these
syntactic rules. Do not invent a conflicting grammar. The exact allowed visual
markers are fully_preserved, partially_preserved, attribute_transfer and
weak_reference. In particular, <Picture 1> ([Shot 1] first frame): fully_preserved
is VALID: it preserves the defined opening-frame role, not every later frame.
Likewise fully_preserved for Video 1's defined spatial role does not copy its
excluded proxy appearance. Reject an actual contradictory instruction, not a
hypothetical risk: "where visible" and "as visibility changes" preserve identity
without freezing composition. If no moving actor is identifiable, do not demand
invented motion or reject evidence-bounded ambient activity as too conditional.
Do not reject on style preferences or require a new event merely to add detail.
'''


def validate_prompt(prompt, prompt_contract):
    """Structural/asset checks only; semantic roles require the visual guard."""
    if prompt_contract != contract(prompt_contract.get('profile'), prompt_contract.get('policy')):
        raise ValueError('Unknown or modified H3 prompt contract')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Empty model-facing prompt')
    labels = set(re.findall(r'<(?:Picture|Video|Audio)\s+\d+>', prompt))
    if labels != {'<Picture 1>', '<Video 1>'}:
        raise ValueError('Prompt must use actual Picture 1 and Video 1 only')
    if prompt_contract['profile'] == 'ref2va':
        headings = re.findall(r'^('+'|'.join(SECTIONS)+r'):[ \t]*', prompt, flags=re.M)
        if headings != list(SECTIONS):
            raise ValueError('H3 Ref2VA prompt requires all six ordered sections')
        for i, name in enumerate(SECTIONS):
            body = prompt.split(name+':', 1)[1]
            if i+1 < len(SECTIONS):
                body = body.split(SECTIONS[i+1]+':', 1)[0]
            if not body.strip():
                raise ValueError('Empty prompt section: '+name)
        if re.findall(r'\[Shot\s+\d+\]', prompt) == [] or '[Shot 1]' not in prompt:
            raise ValueError('Continuous segment must identify Shot 1')
        for name in SECTIONS[-2:]:
            value = prompt.split(name+':', 1)[1].strip().splitlines()[0].strip()
            if value != 'N/A':
                raise ValueError('Audio-disabled prompt must use N/A: '+name)
        if prompt_contract['policy'] == POLICY:
            sections = split_sections(prompt)
            if not sections['summary'].startswith(prompt_contract['summary_prefix']):
                raise ValueError('H3 summary requires keyframe completion + reference generation prefix')
            defined = re.findall(r'^\s*(<(?:Picture|Video|Subject)\s+\d+>)',
                                 sections['subject_definitions'], flags=re.M)
            if len(defined)!=len(set(defined)) or not {'<Picture 1>','<Video 1>'} <= set(defined):
                raise ValueError('Define each actual reference on a separate line')
            used = set(re.findall(r'<(?:Picture|Video|Subject)\s+\d+>',prompt))
            if used != set(defined):
                raise ValueError('Undefined or missing reference labels')
            retained = []
            for line in sections['retention_analysis'].splitlines():
                if not line.strip():continue
                match = re.match(r'^\s*(<(?:Picture|Video|Subject)\s+\d+>)(?:\s*\([^\n]*\))?\s*:\s*'
                                 r'(fully_preserved|partially_preserved|attribute_transfer|weak_reference)\s*[-–—]\s*\S',line)
                if not match:raise ValueError('Retention requires one labeled line with a fixed relationship marker')
                retained.append(match[1])
            if sorted(retained)!=sorted(defined):
                raise ValueError('Retention must cover each defined reference exactly once. Defined='+repr(defined)+'; retained='+repr(retained)+'. Missing='+repr(sorted(set(defined)-set(retained)))+'; unexpected='+repr(sorted(set(retained)-set(defined)))+'. Preserve each actual input and correct its own retention line; do not invent or delete references to pass.')
    return prompt


def split_sections(prompt):
    matches=list(re.finditer(r'^('+'|'.join(SECTIONS)+r'):[ \t]*',prompt,flags=re.M))
    return {m[1]:prompt[m.end():matches[i+1].start() if i+1<len(matches) else len(prompt)].strip()
            for i,m in enumerate(matches)}


def format_audit(prompt, prompt_contract):
    validate_prompt(prompt,prompt_contract)
    sections=split_sections(prompt)
    words=len(re.findall(r"\b[A-Za-z]+(?:['-][A-Za-z]+)*\b",sections.get('detailed_description','')))
    return dict(policy=prompt_contract['policy'],profile=prompt_contract['profile'],
        structural_checks_passed=True,detailed_description_words=words,
        official_normal_range=[350,500],within_normal_range=350<=words<=500,
        length_is_guidance=True,semantic_quality_verified=False)
