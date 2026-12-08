"""Bind actual upstream mask choices; never impersonate a visual approval."""
from pathlib import Path
from world_harness.core import read, write, sha, fingerprint
from .mask_first import verify_catalog

POLICY = 'upstream_mask_selection_no_post_review_v1'


def reference(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def verify(binding, parent, candidate):
    if sha(binding['path']) != binding['sha256']:
        raise ValueError('Mask admission changed')
    receipt = read(binding['path'])
    if (receipt['policy'] != POLICY or receipt['parent_revision'] != parent
            or receipt['candidate_sha256'] != fingerprint(candidate)):
        raise ValueError('Mask admission belongs to another update')
    for key in ('catalog', 'hierarchy'):
        item = receipt[key]
        if sha(item['path']) != item['sha256']:
            raise ValueError('Selected mask evidence changed')
    catalog = verify_catalog(receipt['catalog']['path'])
    selected = {(r['view'], r['candidate_id']) for r in catalog['selected']}
    for view in read(receipt['hierarchy']['path']):
        for region in view['regions']:
            for mask_id in region['mask_ids']:
                if (view['view'], mask_id) not in selected:
                    raise ValueError('Builder used an unselected mask')
    return receipt


def create(parent, candidate, catalog, hierarchy, path):
    receipt = dict(policy=POLICY, parent_revision=parent,
                   candidate_sha256=fingerprint(candidate),
                   catalog=reference(catalog), hierarchy=reference(hierarchy),
                   semantic_authority='upstream mask-selection agent',
                   post_build_semantic_review=False, metric_truth_verified=False)
    write(path, receipt)
    binding = reference(path)
    verify(binding, parent, candidate)
    return binding
