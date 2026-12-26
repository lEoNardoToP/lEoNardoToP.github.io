def merge_intervals(intervals):
    pairs = []
    for pair in intervals:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Expected a pair")
        start, end = pair
        if type(start) is not int or type(end) is not int or start > end:
            raise ValueError("Invalid endpoints")
        pairs.append((start, end))
    out = []
    for start, end in sorted(pairs):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out
