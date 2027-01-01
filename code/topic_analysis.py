"""Reproduce the topic, horizon, reference and confidence comparisons on the scored panel."""
from collections import defaultdict
from datetime import date
from fractions import Fraction
from statistics import mean

from comparisons_article import keyed, scored_panel
from round_analysis import intervals


def rows():
    panel = scored_panel()
    labels = timing = keyed('questions', panel)
    quotes = keyed('quotes', panel)
    assert panel.keys() == labels.keys() == timing.keys()
    assert {q for q, r in labels.items() if r['quote'] == 'contract'} == quotes.keys()
    for q,r in panel.items():
        spec, t = labels[q], timing[q]
        assert spec['cohort'] == r['cohort']
        days = (date.fromisoformat(t['date']) - date.fromisoformat(t['forecast_date'])).days
        assert 1 <= days <= 50
        models = list(r.values())[4:]
        assert len(models) == 12
        model = sum(map(Fraction, models)) / len(models)  # preserve ties for isotonic fitting
        team, y = float(r['Weles']), int(r['outcome'])
        bench = float(quotes[q]['price']) if q in quotes else float(model)
        w, b = (team-y)**2, (float(model)-y)**2
        yield dict(id=q, date=t['date'], days=days, price=spec['target']=='asset',
                   kind=spec['quote'], aligned=t['aligned']=='1',
                   y=y, team=team, model=model, w=w, b=b, gap=w-b, reference=(bench-y)**2,
                   confidence=max(team, 1-team), hit=int((team >= .5) == y),
                   halfway=((team+.5)/2-y)**2-w)


def figure2_values():
    return [(r['date'], r['id'], -r['gap']) for r in rows() if r['kind']=='none']


def isotonic(group):
    """Minimum in-sample Brier score over nondecreasing maps of the model mean."""
    tied = defaultdict(list)
    for r in group:
        tied[r['model']].append(r['y'])
    blocks = []
    for _, values in sorted(tied.items()):
        h, n = sum(values), len(values)
        while blocks and blocks[-1][0]*n > h*blocks[-1][1]:
            old_h, old_n = blocks.pop()
            h, n = h+old_h, n+old_n
        blocks.append((h, n))
    bound = sum(Fraction(h*(n-h), n) for h,n in blocks) / len(group)
    assert bound <= mean((r['model']-r['y'])**2 for r in group)
    return float(bound)


def calculate_topics():
    data = list(rows())
    groups = {'all':data, 'aligned':[r for r in data if r['aligned']],
              'no_contract':[r for r in data if r['kind']!='contract'],
              'priced_contract':[r for r in data if r['kind']=='contract' and r['price']],
              'stock':[r for r in data if r['kind']=='stock'],
              'neither':[r for r in data if r['kind']=='none']}
    for price, target in [(True, 'asset'), (False, 'other')]:
        groups[target] = [r for r in data if r['price']==price]
    groups['other_aligned'] = [r for r in groups['other'] if r['aligned']]
    for short, label in [(True,'short'), (False,'long')]:
        for target in ('all', 'asset', 'other'):
            groups[target+'_'+label] = [r for r in groups[target] if (r['days']<=7)==short]
    out = {}
    for key,g in groups.items():
        stats = {k:mean(r[k] for r in g) for k in ('w','b','gap','confidence','halfway','reference')}
        stats.update(n=len(g), hits=sum(r['hit'] for r in g), wins=sum(r['gap'] < -1e-10 for r in g),
                     dates=len({r['date'] for r in g}))
        if key in ('all','aligned','neither','no_contract','asset','other'):
            stats['gap_ci'],stats['halfway_ci'] = map(list, intervals(
                [(r['date'],r['gap'],r['halfway']) for r in g]))
        if key in ('other','other_aligned'):
            stats['isotonic'] = isotonic(g)
        if key in ('all','neither'):
            stats['without_q266'] = mean(r['gap'] for r in g if r['id']!='Q266')
        out[key] = stats
    out['neither']['year_end'] = sum(r['date']=='2026-12-31' for r in groups['neither'])
    out['asset']['flip_q008'] = mean(
        (r['team']-(1-r['y']))**2 - (float(r['model'])-(1-r['y']))**2
        if r['id']=='Q008' else r['gap'] for r in groups['asset'])
    # Weight component means by the marginal distribution in the full panel.
    for label in ('short','long'):
        out['all_'+label]['standardized'] = sum(
            out[k+'_'+label]['gap']*out[k]['n'] for k in ('asset','other'))/len(data)
    for k in ('asset','other'):
        out[k]['standardized'] = sum(
            out[k+'_'+label]['gap']*out['all_'+label]['n'] for label in ('short','long'))/len(data)
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(calculate_topics(), indent=2))
