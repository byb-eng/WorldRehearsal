"""Prepare one deterministic, native-sized baseline input; no agent/model calls."""
from pathlib import Path
import json
from PIL import Image
from model_contracts import profile
from inference_contract import pixel_transform,apply_pixel_transform
from input_bundle import validate,sha

def prepare(destination,model,image_path,prompt_record,*,expected_image_sha256,pixel_policy='center_crop'):
 destination=Path(destination);image_path=Path(image_path)
 if sha(image_path)!=expected_image_sha256:raise ValueError('Source image changed')
 if destination.exists():raise ValueError('Fresh input namespace required; do not overwrite prior inputs')
 if prompt_record.get('agent_used') is not False:raise ValueError('Baseline must use the deterministic benchmark compiler')
 p=profile(model)
 with Image.open(image_path) as image:
  recipe=pixel_transform(image.size,(p['width'],p['height']),policy=pixel_policy)
  native=apply_pixel_transform(image,recipe)
 destination.mkdir(parents=True);native.save(destination/'initial.png')
 (destination/'prompt.txt').write_text(prompt_record['text'])
 (destination/'prompt_provenance.json').write_text(json.dumps(prompt_record,ensure_ascii=False,indent=2)+'\n')
 (destination/'pixel_transform.json').write_text(json.dumps(dict(recipe=recipe,source_image=str(image_path.resolve()),source_sha256=expected_image_sha256),indent=2)+'\n')
 gate=validate(destination,model,'baseline')
 gate.update(source_image_sha256=expected_image_sha256,prompt_provenance_sha256=sha(destination/'prompt_provenance.json'),pixel_transform_sha256=sha(destination/'pixel_transform.json'),execution='prepared_only_not_submitted')
 (destination/'input_receipt.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2)+'\n')
 return gate
