"""Regression checks for wrong asset attribution and unsupported prompt format."""
import unittest
from copy import deepcopy
from world_harness.h3_prompt_contract import contract, validate_prompt, LEGACY_POLICY, format_audit


VALID_PROMPT = '''subject_definitions:
<Picture 1> supplies the opening photograph.
<Video 1> supplies spatial motion only.
summary:
[keyframe completion + reference generation] Continue the corridor view.
retention_analysis:
<Picture 1> ([Shot 1] first frame): fully_preserved - Keep the photographic surfaces.
<Video 1> (spatial motion): fully_preserved - Keep the camera progression.
detailed_description:
Photographic scene. [Shot 1] The camera moves forward through the corridor.
overall_soundscape: N/A
non_diegetic_music: N/A'''


class PromptContractTests(unittest.TestCase):
    def test_unprovided_historical_picture_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'actual Picture'):
            validate_prompt(VALID_PROMPT+'\nRestore <Picture 2>.', contract())

    def test_missing_reference_label_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'actual Picture'):
            validate_prompt(VALID_PROMPT.replace('<Video 1>', 'a video'), contract())

    def test_spoofed_reference_appearance_contract_is_rejected(self):
        changed=deepcopy(contract());changed['video_role']='Copy photographic appearance'
        with self.assertRaisesRegex(ValueError, 'modified'):
            validate_prompt(VALID_PROMPT, changed)

    def test_free_prose_cannot_silently_replace_production_format(self):
        prompt='Start with <Picture 1>. Use <Video 1> for motion.'
        with self.assertRaisesRegex(ValueError, 'six ordered'):
            validate_prompt(prompt, contract())
        validate_prompt(prompt, contract('plain_diagnostic'))

    def test_section_reordering_is_rejected(self):
        prompt=VALID_PROMPT.replace('summary:', 'TEMP:').replace('retention_analysis:', 'summary:').replace('TEMP:', 'retention_analysis:')
        with self.assertRaisesRegex(ValueError, 'six ordered'):
            validate_prompt(prompt, contract())

    def test_official_retention_marker_and_multiline_audio_are_valid(self):
        prompt=VALID_PROMPT
        prompt=prompt.replace('overall_soundscape: N/A','overall_soundscape:\nN/A')
        prompt=prompt.replace('non_diegetic_music: N/A','non_diegetic_music:\nN/A')
        validate_prompt(prompt, contract())

    def test_missing_task_prefix_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'summary requires'):
            validate_prompt(VALID_PROMPT.replace('[keyframe completion + reference generation] ',''),contract())

    def test_missing_retention_marker_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'fixed relationship'):
            validate_prompt(VALID_PROMPT.replace('fully_preserved -','Fully preserve'),contract())

    def test_omitted_reference_retention_is_rejected(self):
        prompt=VALID_PROMPT.replace('<Video 1> (spatial motion): fully_preserved - Keep the camera progression.','')
        with self.assertRaisesRegex(ValueError,'exactly once'):validate_prompt(prompt,contract())

    def test_old_submitted_contract_is_still_verified_as_old(self):
        prompt=VALID_PROMPT.replace('[keyframe completion + reference generation] ','').replace('fully_preserved -','Retain')
        validate_prompt(prompt,contract(policy=LEGACY_POLICY))
        with self.assertRaises(ValueError):validate_prompt(prompt,contract())

    def test_length_is_recorded_not_filled_with_inventions(self):
        report=format_audit(VALID_PROMPT,contract())
        self.assertFalse(report['within_normal_range'])
        self.assertFalse(report['semantic_quality_verified'])


if __name__ == '__main__':unittest.main()
