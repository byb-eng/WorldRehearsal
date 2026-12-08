"""Cursor pagination for the deployed H3 video API; never creates requests."""
from urllib.parse import urlencode


def iter_video_jobs(session, url, *, page_size=100, timeout=30):
    """Enumerate all jobs. Caller holds the shared request lock when checking idleness.

    A failed/malformed page is not evidence that the worker is idle. Reject repeated
    cursors and records rather than silently treating an incomplete scan as complete.
    """
    if type(page_size) is not int or not 1 <= page_size <= 100:
        raise ValueError('Video page size must be 1..100')
    cursor, seen = None, set()
    while True:
        query = dict(limit=page_size, order='desc')
        if cursor is not None:
            query['after'] = cursor
        response = session.get(url.rstrip('/') + '/v1/videos?' + urlencode(query), timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        records = payload.get('data')
        if not isinstance(records, list) or type(payload.get('has_more')) is not bool:
            raise ValueError('Malformed video listing page')
        ids = [item.get('id') if isinstance(item, dict) else None for item in records]
        if any(not isinstance(i, str) or not i for i in ids):
            raise ValueError('Missing video job identity')
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError('Video pagination repeated a job')
        if records and (payload.get('first_id') != ids[0] or payload.get('last_id') != ids[-1]):
            raise ValueError('Video pagination cursor does not match records')
        if payload['has_more'] and not records:
            raise ValueError('Video pagination has more but made no progress')
        seen.update(ids)
        yield from records
        if not payload['has_more']:
            return
        cursor = ids[-1]


def all_video_jobs(session, url, **kwargs):
    return list(iter_video_jobs(session, url, **kwargs))
