"""Label-availability purge shared by classifier and paired paper evaluations."""
from bisect import bisect_right

if __package__:
    from .offline_feedback import check
else:
    from offline_feedback import check


def purge(rows, boundary, times, gap):
    idx = bisect_right(times, boundary) - gap - 1
    check(idx >= 0)
    return [r for r in rows if r["at"] < boundary and r["available"] < times[idx]]
