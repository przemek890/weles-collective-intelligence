"""Reproduce the within-question comparisons for the manuscript."""
from collections import Counter
import csv
from math import exp, log
from statistics import mean, median
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "data"


def read(name):
    with (HERE/name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def keyed(name, panel=None):
    """Index by question ID and optionally restrict to the scored sample."""
    rows = read(name + '.csv')
    by_id = {r['id']: r for r in rows}
    assert len(by_id) == len(rows)
    if panel is None:
        return by_id
    return {q:r for q,r in by_id.items() if q in panel}


def paired_rounds(panel=None):
    """Use only the questions with two complete, comparable vote lists."""
    return {q: (json.loads(row['first_votes']), sorted(json.loads(row['final_votes'])))
            for q, row in keyed('rounds', panel).items() if row['first_votes']}


def stage_records(panel):
    rounds = keyed('rounds', panel)
    return {q: dict(row, synthesis=rounds[q]['final_votes'])
            for q, row in keyed('stages', panel).items() if row['roles']}


def scored_panel():
    panel = keyed('panel')
    assert all(r['outcome'] in ('0', '1') for r in panel.values())
    return panel


def pool(xs):
    ps = [max(.001, min(.999, p)) for p in xs]
    return 1/(1+exp(-mean(log(p/(1-p)) for p in ps)))


def brier(rows, field):
    return mean((float(r[field])-int(r['outcome']))**2 for r in rows)


def calculate():
    panel = scored_panel()
    rounds = paired_rounds(panel)
    out = {}
    out['yes']=sum(int(r['outcome']) for r in panel.values())
    stages=stage_records(panel).values()
    losses=[]
    for r in stages:
        row=panel[r['id']]
        y=int(row['outcome'])
        initial=json.loads(r['initial'])
        syn=sorted(json.loads(r['synthesis']))
        assert len(initial)>=2 and len(syn) in (3,5) and round(float(r['final']),4)==float(row['Weles'])
        assert all(0<=x<=1 for x in initial+syn)
        raw=pool(syn[1:4] if len(syn)==5 else syn)
        losses.append([(x-y)**2 for x in (mean(initial),median(initial),raw,float(r['final']))])
    out['stages']=dict(
        zip(('mean','median','pooled','final'),map(mean,zip(*losses))), n=len(stages),
        three=sum(len(json.loads(r['synthesis']))==3 for r in stages),
        five=sum(len(json.loads(r['synthesis']))==5 for r in stages))
    out['overlap']=len({r['id'] for r in stages} & rounds.keys())
    pairs = []
    for q,(a,b) in rounds.items():
        assert all(len(v)==5 and sorted(v)==v and 0<=v[0]<=v[-1]<=1 for v in (a,b))
        pairs.append((a,b,int(panel[q]['outcome'])))
    narrower = [(a,b,y) for a,b,y in pairs if (a[-1]-a[0])-(b[-1]-b[0])>1e-10]
    unchanged = [(a,b,y) for a,b,y in narrower if a[1:4]==b[1:4]]
    out['same_recovered']=sum(
        (pool(b)-y)**2 < (pool(a)-y)**2-1e-10 and
        abs(pool(b)-pool(a[1:4]))<1e-10 for a,b,y in unchanged)
    for kind, group in [('all', pairs), ('narrower',narrower), ('same_middle',unchanged)]:
        for name, sl in [('three',slice(1,4)), ('five',slice(None))]:
            delta = [(pool(b[sl])-y)**2-(pool(a[sl])-y)**2 for a,b,y in group]
            out[f'all_{kind}_{name}'] = dict(
                n=len(group),better=sum(x < -1e-10 for x in delta),
                worse=sum(x > 1e-10 for x in delta),same=sum(abs(x)<=1e-10 for x in delta),change=mean(delta))
    contracts = keyed('quotes', panel).keys()
    for label,excluded in [('quoted',set(panel)-contracts), ('unquoted',contracts),
                           ('observed', set())]:
        rows=[r for k,r in panel.items() if k not in excluded]
        fields=list(rows[0])[4:]
        assert len(fields)==12
        diff=[]
        for q,(a,b) in rounds.items():
            if q in excluded: continue
            if a[-1]-a[0]>b[-1]-b[0]+1e-10:
                y=int(panel[q]['outcome'])
                diff.append((pool(b[1:4])-y)**2-(pool(a[1:4])-y)**2)
        out[label]=dict(n=len(rows),team=brier(rows,'Weles'),
            reference=mean((mean(float(r[k]) for k in fields)-int(r['outcome']))**2 for r in rows),
            pairs=len(rounds.keys()-excluded),same=sum(abs(x)<=1e-10 for x in diff),
            narrower=len(diff),better=sum(x < -1e-10 for x in diff),worse=sum(x>1e-10 for x in diff),change=mean(diff))
    prices = keyed('asset-prices')
    assert set(prices) == {q for q,r in keyed('questions').items() if r['quote']=='stock'}
    assets = [dict(panel[q], **r) for q,r in prices.items()]
    out['assets'] = dict(n=len(assets), team=brier(assets,'Weles'), reference=brier(assets,'price_probability'))
    fs = [dict(r, outcome=panel[r['question']]['outcome']) for r in keyed('futuresearch').values()]
    for name, rows in [('paired',fs), ('without_insurer',[r for r in fs if r['id']!='W26-060'])]:
        out[name]=dict(n=len(rows),team=brier(rows,'Weles'),reference=brier(rows,'FutureSearch'))
    from contracts import contracts as contract_data
    matched = list(contract_data())
    for venue in ('kalshi','polymarket','combined'):
        subset = [r for r in matched if venue in ('combined',r[1])]
        def loss(index):
            return round(mean((r[index]-r[2])**2 for r in subset),4)
        out[venue] = dict(n=len(subset), team=loss(3), reference=loss(5))
    others = [r for k,r in panel.items() if k not in contracts]
    def hit(r,v):
        return (float(v)>=.5)==bool(int(r['outcome']))
    out['without_quote'] = dict(Counter(('1' if hit(r,r['Weles']) else '0')+
        ('1' if hit(r,mean(float(r[k]) for k in fields)) else '0') for r in others))
    out['hits'] = {k:sum(hit(r,r[k]) for r in panel.values()) for k in ['Weles',*fields]}
    out['fs_hits'] = {k:sum(hit(r,r[k]) for r in fs) for k in ['Weles','FutureSearch']}
    out['fs_hits_strict'] = sum((float(r['FutureSearch'])>.5)==bool(int(r['outcome'])) for r in fs)
    out['full']={name:brier(list(panel.values()),name) for name in ['Weles',*fields]}
    out['full']['average']=mean((mean(float(r[k]) for k in fields)-int(r['outcome']))**2 for r in panel.values())
    return out


def study():
    from round_analysis import calculate_rounds
    from stage_analysis import calculate_stages, synthesis_summary
    from topic_analysis import calculate_topics
    out=calculate()
    out['synthesis'] = synthesis_summary(scored_panel(), keyed('calibration'))
    out['round_details']=rd=calculate_rounds()
    out['stage_details']=sd=calculate_stages()
    out['topics']=topics=calculate_topics()
    labels = keyed('questions', scored_panel())
    counts=Counter((r['target'],r['quote']) for r in labels.values())
    rows=[[counts[t,q] for q in ('contract','stock','none')] for t in ('asset','other')]
    out['table1']=[v+[sum(v)] for v in rows]
    out['table1'].append(list(map(sum,zip(*out['table1']))))
    assert out['table1'][-1]==[out['combined']['n'],out['assets']['n'],topics['neither']['n'],topics['all']['n']]
    assert rd['better']==out['all_same_middle_five']['better']
    assert rd['recovered']==out['same_recovered']
    assert rd['narrower']==out['all_narrower_three']['n']
    assert sd['complete']['final']==out['stages']['final']
    assert abs(topics['all']['w']-out['full']['Weles'])<1e-12
    assert abs(topics['all']['b']-out['full']['average'])<1e-12
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(study(), indent=2, sort_keys=True))
