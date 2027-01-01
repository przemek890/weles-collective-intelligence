"""Reconstruct synthesis, writer substitution, role contrasts and calibration."""
import json
from math import exp, log
from statistics import mean, median, variance

from comparisons_article import keyed, paired_rounds, pool, scored_panel, stage_records
from round_analysis import intervals


def pooled(votes):
    ordered = sorted(votes)
    assert len(votes) in (3, 5)
    return pool(ordered[1:-1] if len(votes)==5 else ordered)


def logit(p):
    p = max(.001, min(.999, p))
    return log(p/(1-p))


def mapped(x, row):
    if not row:
        return x
    t = logit(x)
    term = float(row['slope'])*t + float(row['intercept'])
    if row['weight']:
        term += float(row['weight'])*(logit(float(row['price']))-t)
    return 1/(1+exp(-term))


def role_data(panel):
    stages = stage_records(panel)
    roles = {}
    for q,r in stages.items():
        labels = json.loads(r['roles'])
        assert len(set(labels)) == len(labels)
        roles[q] = dict(zip(labels, json.loads(r['initial']), strict=True))
    return roles


def role_pairs(roles=None):
    if roles is None:
        roles = role_data(scored_panel())
    return {q:(r['primary'],r['counter']) for q,r in roles.items()
            if 'primary' in r and 'counter' in r}


def synthesis_summary(panel, cal):
    rounds = keyed('rounds')
    assert rounds.keys() == panel.keys() and cal.keys() <= panel.keys()
    profiles = {size: dict(team_size=size, rounds=n_rounds, retained='middle_three' if size==5 else 'all_three',
                           questions=0, recalibrated=0)
                for size,n_rounds in ((5,2), (3,1))}
    for q,r in rounds.items():
        size = int(r['team_size'])
        profile = profiles[size]
        assert int(r['round_count']) == profile['rounds']
        if r['first_votes']:
            assert size == 5
        votes = json.loads(r['final_votes'])
        assert len(votes) == size and all(0 <= p <= 1 for p in votes), q
        raw = pooled(votes)
        if q in cal:
            row = cal[q]
            assert bool(row['weight']) == bool(row['price'])
            assert abs(float(row['raw']) - raw) < 1e-10, q
        assert round(mapped(raw, cal.get(q)), 4) == float(panel[q]['Weles']), q
        profile['questions'] += 1
        profile['recalibrated'] += int(q in cal)
    assert sum(p['questions'] for p in profiles.values()) == len(panel)
    assert sum(p['recalibrated'] for p in profiles.values()) == len(cal)
    assert len(paired_rounds(panel)) == 120
    return dict(protocols=list(profiles.values()))


def calculate_stages():
    panel = scored_panel()
    dates = keyed('questions', panel)
    cls = dates
    quotes = keyed('quotes', panel)
    models = list(next(iter(panel.values())))[4:]
    assert len(models)==12 and panel.keys()==dates.keys()==cls.keys()
    cal = keyed('calibration', panel)
    roles = role_data(panel)
    stages = stage_records(panel)
    extra = {q:r for q,r in keyed('stages', panel).items() if not r['roles']}
    y = {q:int(r['outcome']) for q,r in panel.items()}
    def summary(data):
        return dict(n=len(data), **{k:mean(r[k] for r in data) for k in data[0]})
    def contrast(values):
        rows = [(dates[q]['date'],v) for q,v in values.items()]
        lo,hi = intervals(rows)[0]
        return dict(n=len(rows),dates=len({dt for dt,v in rows}),delta=mean(values.values()),lo=lo,hi=hi)
    losses = {}
    changed = differ = 0
    for q,r in {**stages, **extra}.items():
        initial = json.loads(r['initial'])
        final = float(r['final'])
        assert round(final,4)==float(panel[q]['Weles'])
        assert len(initial)>=2 and all(0<=v<=1 for v in initial)
        med = median(initial)
        def loss(v):
            return (v-y[q])**2
        scores = dict(models=loss(mean(float(panel[q][k]) for k in models)),final=loss(final),
                      median=loss(med),average=loss(mean(initial)),random=mean(map(loss,initial)))
        if q in stages:
            votes = json.loads(r['synthesis'])
            raw = pooled(votes)
            assert abs(mapped(raw,cal.get(q))-final)<1e-10, q
            if q in cal:
                assert abs(float(cal[q]['raw'])-raw)<1e-10
            alt = mapped(pooled([med,*votes[1:]]),cal.get(q))
            scores.update(raw=loss(raw),swap=loss(alt))
            differ += abs(med-votes[0])>1e-10
            changed += abs(alt-final)>1e-10
        losses[q] = scores
    all_stages = {q:losses[q] for q in stages}
    out = {'complete':summary(list(all_stages.values())),
           'initial':summary([{k:v for k,v in r.items() if k not in ('raw','swap')} for r in losses.values()])}
    out['median_vs_final']=contrast({q:a['median']-a['final'] for q,a in losses.items()})
    out['by_topic'] = {t:summary([r for q,r in all_stages.items() if cls[q]['target']==t]) for t in ('asset','other')}
    for name,lhs,rhs in [('voice','random','average'),('final','final','average'),
                         ('writer','swap','final'),('versus_models','average','models'),
                         ('median','final','median')]:
        out[name]=contrast({q:r[lhs]-r[rhs] for q,r in all_stages.items()})
    out['writer'].update(differ=differ,changed=changed,better=sum(r['swap']<r['final']-1e-10 for r in all_stages.values()))
    none = [q for q in stages if cls[q]['quote']=='none']
    assert all(q not in cal and len(json.loads(stages[q]['synthesis']))==3 for q in none)
    out['none']=summary([all_stages[q] for q in none])
    out['none']['improved']=sum(losses[q]['final']<losses[q]['average']-1e-10 for q in none)
    out['none']['tied']=sum(abs(losses[q]['final']-losses[q]['average'])<=1e-10 for q in none)
    correction = {}
    explicit = 0
    for q,r in cal.items():
        raw,final = float(r['raw']),float(r['final'])
        assert round(final,4)==float(panel[q]['Weles'])
        assert abs(mapped(raw,r)-final)<1e-10
        if r['weight']:
            explicit += 1
            assert abs(float(quotes[q]['price'])-float(r['price']))<1e-10
        correction[q] = dict(raw=(raw-y[q])**2,final=(final-y[q])**2,
                             before=raw-y[q],after=final-y[q])
    out['cal']=summary(list(correction.values()))
    out['cal'].update(explicit=explicit,overlap=len(cal.keys() & paired_rounds(panel).keys()))
    out['adjustment']=contrast({q:r['final']-r['raw'] for q,r in correction.items()})
    sizes=[]
    common = ('primary','counter','history','osint','markets')
    bias=[]
    for q,r in roles.items():
        if set(common)<=r.keys():
            bias.append([r[name]-y[q] for name in common])
        v=list(r.values())
        if len(v)>=9:
            sizes.append([(mean(v)-y[q])**2 + (len(v)-k)*variance(v)/(len(v)*k) for k in (1,3,9)])
    out['sizes'] = dict(n=len(sizes),scores=list(map(mean,zip(*sizes))))
    biases=list(map(mean,zip(*bias)))
    out['bias']=dict(n=len(bias),low=min(biases),high=max(biases),avg=mean(biases))
    pairs=role_pairs(roles)
    gaps=[round(100*abs(a-b),8) for a,b in pairs.values()]
    out['roles']=dict(n=len(pairs),equal=gaps.count(0),mean=mean(gaps),median=median(gaps),
                      opposite=sum((a-.5)*(b-.5)<0 for a,b in pairs.values()),
                      boundary=sum(.5 in v for v in pairs.values()),
                      primary=mean((a-y[q])**2 for q,(a,b) in pairs.items()),
                      counter=mean((b-y[q])**2 for q,(a,b) in pairs.items()),
                      average=mean(((a+b)/2-y[q])**2 for q,(a,b) in pairs.items()),
                      gain=mean((a-b)**2/4 for a,b in pairs.values()),
                      share=sum(g*g for g in gaps if g>20)/sum(g*g for g in gaps),
                      large=sum(g>20 for g in gaps))
    spreads={q:r for q,r in quotes.items() if r['bid'] and r['ask']}
    assert spreads.keys()<=quotes.keys()
    out['spreads']={}
    for cutoff in (5,7):
        group=[q for q,r in spreads.items() if round(100*(float(r['ask'])-float(r['bid'])),8)<=cutoff]
        out['spreads'][str(cutoff)] = dict(n=len(group),total=len(spreads),
            gap=mean((float(panel[q]['Weles'])-y[q])**2-(float(quotes[q]['price'])-y[q])**2 for q in group))
    return out


if __name__=='__main__':
    print(json.dumps(calculate_stages(),indent=2))
