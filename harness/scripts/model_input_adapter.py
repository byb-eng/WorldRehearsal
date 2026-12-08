"""Versioned model knowledge used inside harness authorship and rendering.

The actual backend selects the profile; an agent does not guess the model.
Profiles are copied and hash-bound to each campaign before generation.
"""
import hashlib
import json
import re
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_profile(path, backend):
    profile = json.loads(Path(path).read_text())
    if profile['backend'] != backend:
        raise ValueError('Model adapter/backend mismatch')
    if profile['reference']['policy'] not in ('ltx_translation_no_grid_rotation_grid_v1', 'ltx_all_no_grid_v1'):
        raise ValueError('Unsupported reference adapter')
    return profile


def plain_prompt(text):
    match = re.search(r'^detailed_description:\s*(.*?)(?=^\w+:\s*$|\Z)', text, re.M | re.S)
    body = match.group(1).strip() if match else text.strip()
    # Never drop a sentence merely because it contains a keyword: that used to
    # remove the intended turn direction along with a reference-role clause.
    # Shot labels belong to the inherited audit contract, not LTX's prose.
    # Remove only this presentation token, never the surrounding motion sentence.
    body = re.sub(r'\[Shot\s+\d+\]\s*', '', body)
    body = body.replace('<Picture 1>', 'the starting image').replace('<Video 1>', 'the coarse control video')
    return body + '\n'


def validate_short(text):
    body = plain_prompt(text)
    words = len(body.split())
    if not 20 <= words <= 180:
        raise ValueError(f'LTX short prose needs 20–180 words, received {words}; shorten supported content without deleting task motion')
    checked = re.sub(r'\bgridded\s+windows?\b', 'window panes', body, flags=re.I)
    if re.search(r'<(?:Picture|Video|Subject)\s+\d+>|\[Shot\s+\d+\]|retention_analysis|fully_preserved|soundscape', checked, re.I):
        raise ValueError('LTX detailed_description must be plain prose without H3 tags or audit headings')
    return body


def author_instructions(profile):
    return '\nMODEL-SPECIFIC INPUT POLICY (final specialization):\n' + profile['prompt']['author_instructions']


def install(profile_path, backend):
    """Install once before harness execution, preserving its world updater."""
    from scene_harness import conditioning, live
    from world_harness.core import read, write
    from ltx_motion_grid_policy import install as reference_adapter
    profile_path = Path(profile_path).resolve()
    profile = load_profile(profile_path, backend)
    profile_hash = digest(profile_path)
    reference_adapter(profile['reference']['policy'])
    old_prepare = live.prepare

    def prepare(root, task_case, number):
        from ltx_motion_grid_policy import classify
        task = read(Path(task_case) / 'config.json')['segments'][number-1]
        decision = classify(task['cameras'])
        record = dict(backend=backend, profile_id=profile['id'], profile_sha256=profile_hash,
                      task_instruction=task['instruction'], reference_decision=decision,
                      selection='actual backend configuration + task camera trajectory',
                      knowledge_path=str(profile_path))
        path = Path(root)/f't{number:03d}'/'model_adapter.json'
        if path.exists() and read(path) != record:
            raise ValueError('Frozen model profile changed')
        write(path, record)
        return old_prepare(root, task_case, number)

    live.prepare = prepare
    original = conditioning.agent

    def agent(folder, context, images, schema, instructions, validator, **kwargs):
        stage = Path(folder).name
        # Output reviewers get the same selected knowledge; judgments remain
        # based on actual generated evidence, not presumed profile success.
        context = dict(context, model_input_profile=profile,
                       model_input_profile_sha256=profile_hash,
                       generation_backend=backend, historical_image_conditioning_available=False)
        if stage in ('agent_memory', 'agent_preflight'):
            instructions += '\nThe selected video model receives the current RGB and coarse video only. Historical images are evidence for YOUR memory, not additional model images. Set use_image_memory=false; never invent Picture 2. Preserve natural current actor activity separately from camera motion.'
            if stage == 'agent_memory':
                context['image_memory_candidate_eligible'] = False
            instructions += author_instructions(profile)
            if stage == 'agent_preflight':
                instructions += '\nFormatting bridge: segment_prompt must STILL contain all six outer contract sections. Keep <Picture 1> and <Video 1> in subject_definitions and retention_analysis. Put the required literal [Shot 1] in the Picture 1 retention line, e.g. <Picture 1> ([Shot 1] first frame): fully_preserved - actual opening appearance. Only detailed_description is sent to LTX. Short LTX prose does NOT mean returning a plain segment_prompt without its outer audit sections. Never add a seventh section.'
        original_validator = validator

        def validate(value, request):
            result = original_validator(value, request)
            if stage == 'agent_preflight' and value.get('ready_for_generation') and value.get('alignment') != 'conflict':
                validate_short(value['segment_prompt'])
            return result

        return original(folder, context, images, schema, instructions, validate, **kwargs)

    conditioning.agent = agent
    return profile
