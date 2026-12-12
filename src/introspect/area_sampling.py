from bisect import bisect_right
from itertools import accumulate


def area_positions(start, end, stride, limit=None):
    """Choose evenly spaced positions from the original stride grid."""
    positions = range(start + (-start % stride), end, stride)
    if limit is None or len(positions) <= limit:
        return positions
    return tuple(positions[i * (len(positions) - 1) // (limit - 1)] for i in range(limit))


def message_position_ranges(spans, stride, limit):
    """Sample the existing grid across each assistant message and retain channel labels."""
    ranges = []
    for start, end, channel in spans:
        if channel in ('cot', 'assistant', 'assistant-end'):
            ranges.append((area_positions(start, end, stride), channel))
        if channel == 'assistant-end':
            yield from sample_message_ranges(ranges, limit)
            ranges.clear()
    yield from sample_message_ranges(ranges, limit)


def sample_message_ranges(ranges, limit):
    offsets = list(accumulate((len(points) for points, _ in ranges), initial=0))
    total = offsets[-1]
    ranks = area_positions(0, total, 1, limit)
    if 4 < limit < total:
        # Keep the four original samples and bisect the widest remaining gaps.
        ranks = list(area_positions(0, total, 1, 4))
        while len(ranks) < limit:
            gap = max(range(len(ranks) - 1), key=lambda i: ranks[i + 1] - ranks[i])
            ranks.insert(gap + 1, (ranks[gap] + ranks[gap + 1]) // 2)
    for rank in ranks:
        idx = bisect_right(offsets, rank) - 1
        points, channel = ranges[idx]
        yield (points[rank - offsets[idx]],), channel
