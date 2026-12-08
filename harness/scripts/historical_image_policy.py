"""Historical RGB is agent evidence only, for every generation backend."""
POLICY = 'historical_images_agent_only_v1'
INSTRUCTIONS = '''Historical images are available ONLY to the agent for retrieval,
identity/state reasoning and grounded prompt authorship. No video model receives
an additional historical image, an endpoint/return_end image or historical VAE
tokens. Set use_image_memory=false for every model, even at an exact revisit.
The current segment opening image and the coarse reference remain normal inputs.
Describe only relevant appearance supported by current RGB or permitted history;
do not mention unavailable Picture 2 or an image-memory condition in model prose.'''


def reject_generation_memory(memory):
    if memory is not None:
        raise ValueError('Historical images are agent-only; additional generation image conditioning is forbidden')


def reject_conditioning_request(request):
    if request.get('memory_image') is not None or request.get('use_image_memory', False):
        raise ValueError('Historical image conditioning is forbidden for every model')
