"""Reproduce the two-round comparisons and Table 2 using scored paired records."""
import json
from collections import defaultdict
from random import Random
from statistics import mean, pvariance

from comparisons_article import keyed, paired_rounds, pool, scored_panel

EPS = 1e-10


def intervals(observations):
    """Resample whole groups sharing the same deadline, with equal weight per question."""
    groups = defaultdict(list)
    for date, *values in observations:
        groups[date].append(values)
    dates = sorted(groups)
    chunks = [(len(groups[d]), *map(sum, zip(*groups[d]))) for d in dates]
    rng = Random(28)
    samples = [[] for _ in chunks[0][1:]]
    for _ in range(10_000):
        n, *sums = map(sum, zip(*(rng.choice(chunks) for _ in dates)))
        for sample, total in zip(samples, sums):
            sample.append(total/n)
    bounds = []
    for sample in samples:
        sample.sort()
        bounds.append((sample[249], sample[9749]))
    return bounds


def selection(revisions, threshold):
    a, b = [{k for k, pair in enumerate(revisions) if abs(pair[j]) > threshold/100 + EPS}
            for j in (0, 1)]
    return [len(a), len(b), len(a & b), len(a ^ b)]


def calculate_rounds():
    panel = scored_panel()
    dates = {q:r['date'] for q,r in keyed('questions', panel).items()}
    pairs = paired_rounds(panel)
    revisions, arithmetic, losses = [], [], []
    range_check = [[], []]
    opposite = []
    same_middle, individual, benefit = [], [], []
    narrower = []
    for k, (a, b) in pairs.items():
        assert all(sorted(v) == v and 0 < min(v) and max(v) < 1 for v in (a, b))
        y = int(panel[k]['outcome'])
        assert dates[k] and y in (0, 1)
        a3, b3, a5, b5 = pool(a[1:4]), pool(b[1:4]), pool(a), pool(b)
        revisions.append((b3 - a3, b5 - a5))
        arithmetic.append((mean(b[1:4]) - mean(a[1:4]), mean(b) - mean(a)))
        individual.append(mean((v - y)**2 for v in b) - mean((v - y)**2 for v in a))
        benefit.append(pvariance(b) - pvariance(a))
        if abs(b3 - a3) > EPS and abs(b5 - a5) > EPS and (b3 - a3)*(b5 - a5) < 0:
            opposite.append(k)
        dt = (b3 - y)**2 - (a3 - y)**2
        df = (b5 - y)**2 - (a5 - y)**2
        losses.append((dates[k], dt, df, df - dt, (b5 - y)**2 - (b3 - y)**2))
        range_check[a[-1] - a[0] > .05 + EPS].append(dt)
        if a[-1] - a[0] > b[-1] - b[0] + EPS:
            narrower.append(revisions[-1])
            if a[1:4] == b[1:4]:
                same_middle.append((df, (b5 - y)**2 - (a3 - y)**2, abs(b5 - a3) <= EPS))

    improved = [(diff, exact) for df, diff, exact in same_middle if df < -EPS]
    both = [(abs(a), abs(b)) for a, b in revisions if min(abs(a), abs(b)) > EPS]
    added = [abs(b) for a, b in revisions if abs(a) <= EPS and abs(b) > EPS]
    table = [selection(revisions, x) for x in (0, .1, .25, 1)]
    assert len(both) == table[0][0] and len(added) == table[0][-1]
    return {
        'n': len(pairs),
        'narrower': len(narrower),
        'narrower_changed': selection(narrower, 0)[:2],
        'narrower_pp': [100*mean(map(abs, group)) for group in zip(*narrower)],
        'same': len(same_middle),
        'better': len(improved),
        'worse': sum(df > EPS for df, _, _ in same_middle),
        'recovered': sum(exact for _, exact in improved),
        'less_accurate': sum(diff > EPS for diff, _ in improved),
        'more_accurate': sum(diff < -EPS for diff, _ in improved),
        'opposite': sorted(opposite),
        'table': table,
        'both_pp': [100*mean(group) for group in zip(*both)],
        'added_pp': 100*mean(added),
        'all_pp': [100*mean(map(abs, group)) for group in zip(*revisions)],
        'dates': len({row[0] for row in losses}),
        'delta': [mean(group) for group in list(zip(*losses))[1:]],
        'ci': intervals(losses),
        'spread': [(len(group), mean(group)) for group in range_check],
        'arithmetic': selection(arithmetic, .1),
        'individual': mean(individual),
        'benefit': mean(benefit),
        'average': mean(individual) - mean(benefit),
    }


if __name__ == '__main__':
    print(json.dumps(calculate_rounds(), indent=2))
