"""Reproduce the English manuscript's four tables and forecast comparisons offline."""
import argparse
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'code'))
from comparisons_article import keyed, read, scored_panel, study
from contracts import contracts


def scores(pairs):
    """Report mean Brier loss, log loss and accuracy at a 50% YES threshold."""
    pairs = list(pairs)
    assert pairs and all(0 <= p <= 1 and y in (0, 1) for p, y in pairs)
    correct = [p if y else 1 - p for p, y in pairs]
    return [
        round(mean((p - y)**2 for p, y in pairs), 4),
        round(mean(-math.log(max(1e-6, min(1 - 1e-6, p))) for p in correct), 4),
        round(mean((p >= .5) == bool(y) for p, y in pairs), 4),
    ]


def record(columns, values):
    return dict(zip(columns.split(), map(str, values), strict=True))


def asset_probability(row, question):
    stamp, issued = date.fromisoformat(row['bar_end']), date.fromisoformat(row['forecast'])
    assert stamp <= issued and row['direction'] in ('up', 'down') and row['touch'] in ('0', '1')
    assert issued.isoformat() == question['forecast_date']
    years = float(row['years_to_expiry'])
    assert abs(years * 365 - (date.fromisoformat(question['date']) - stamp).days) < 1
    price, level = float(row['price']), float(row['level'])
    sd = float(row['sigma']) * math.sqrt(years)
    assert min(price, level, sd) > 0
    z = (math.log(price / level) - sd**2 / 2) / sd
    above = .5 * (1 + math.erf(z / math.sqrt(2)))
    up = row['direction'] == 'up'
    tail = above if up else 1 - above
    if row['touch'] == '1':
        return 1.0 if (price >= level if up else price <= level) else min(1.0, 2 * tail)
    return tail


def comparisons():
    panel = keyed('panel')
    confirmed = scored_panel()
    metadata = keyed('questions')
    assert confirmed.keys() == metadata.keys()
    assert len({r['question'] for r in metadata.values()}) == len(confirmed)
    assert len(panel) == len(confirmed) == 214
    for name in ('calibration', 'stages', 'asset-prices', 'quotes'):
        assert keyed(name).keys() <= confirmed.keys(), name
    for q, r in metadata.items():
        assert r['cohort'] == panel[q]['cohort'] and r['source'] and r['verified_at']
        checked = date.fromisoformat(r['verified_at'])
        assert bool(r['settled_at']) == r['source'].startswith('https://api.elections.kalshi.com/')
        if r['settled_at']:
            api = 'https://api.elections.kalshi.com/trade-api/v2/'
            assert r['source'].startswith((api+'markets/', api+'historical/markets/'))
            assert checked >= date.fromisoformat(r['settled_at'])
        assert r['forecast_date'] < r['date']
        assert r['aligned'] in ('0', '1')
    for q, asset in keyed('asset-prices').items():
        assert round(asset_probability(asset, metadata[q]), 4) == float(asset['price_probability']), q
    labels = read('settings.csv')
    settings = {r['model']: r['benchmark_label'] for r in labels}
    assert len(labels) == len(settings) and all(settings.values())
    special = {'Kimi K3': 'max', 'Grok 4.7': 'high fast', 'Muse Wonder': 'high'}
    assert all(label == special.get(m, 'medium') for m,label in settings.items())
    assert len(settings) == 13 and set(settings) == set(list(next(iter(panel.values())))[3:])
    assert all(0 <= float(r[m]) <= 1 for m in settings for r in panel.values())
    models = []
    for model, label in settings.items():
        gap = mean(abs(float(r[model]) - float(r['Weles'])) for r in panel.values())
        loss = scores((float(r[model]), int(r['outcome'])) for r in confirmed.values())
        models.append(record('model benchmark_label resolved forecasts gap_pp brier log_loss hit_rate',
                             [model, label, len(confirmed), len(panel), round(100 * gap, 1), *loss]))
    models.sort(key=lambda r: (float(r['brier']), r['model']))

    quotes = keyed('quotes')
    assert set(quotes) <= set(confirmed)
    groups = {'all': [], 'market': [], 'other': []}
    for q, r in confirmed.items():
        average = mean(float(r[k]) for k in settings if k != 'Weles')
        benchmark = float(quotes[q]['price']) if q in quotes else average
        row = (int(r['outcome']), float(r['Weles']), average, benchmark)
        groups['all'].append(row)
        groups['market' if q in quotes else 'other'].append(row)
    article = []
    for name, rows in groups.items():
        team, average, hybrid = [scores((r[j], r[0]) for r in rows) for j in (1, 2, 3)]
        article.append(record('group n yes weles loss hit mean12 mean_loss mean_hit market_or_mean',
                              [name, len(rows), sum(r[0] for r in rows), *team, *average, hybrid[0]]))

    markets = []
    matched = list(contracts())
    assert len(matched) == len(quotes)
    for venue in ('kalshi', 'polymarket', 'combined'):
        sample = [r for r in matched if venue in ('combined', r[1])]
        for name, j in [('market', 5), ('Weles', 3)]:
            metrics = scores((r[j], r[2]) for r in sample)
            markets.append(record('venue forecast n brier log_loss hit_rate', [venue, name, len(sample), *metrics]))
    pairs = keyed('futuresearch')
    assert len(pairs) == 15 == len({r['question'] for r in pairs.values()})
    assert all(r['Weles'] == confirmed[r['question']]['Weles'] for r in pairs.values())
    future = []
    for name in ('Weles', 'FutureSearch'):
        metrics = scores((float(r[name]), int(confirmed[r['question']]['outcome'])) for r in pairs.values())
        future.append(record('model pairs brier log_loss hit_rate', [name, len(pairs), *metrics]))
    return dict(models=models, article=article, markets=markets, futuresearch=future)


def manuscript_tables(stats):
    t1 = [['Forecast target', 'Contract', 'Asset only', 'Neither', 'Total']]
    for label, cells in zip(['Asset price', 'Other event', 'Total'], stats['table1'], strict=True):
        t1.append([label, *map(str, cells)])
    t2 = [['Change > threshold (pp)', 'Middle three', 'All five', 'Both rules', 'One rule only']]
    for limit, row in zip(['0', '0.10', '0.25', '1.00'], stats['round_details']['table'], strict=True):
        t2.append([limit, *map(str, row)])
    t3 = [['Days', 'Questions', 'Weles', 'Model mean', 'Market']]
    for lo, hi, label in [(1, 7, '1–7'), (8, 30, '8–30'), (31, 50, '31–50'), (1, 50, 'All')]:
        group = [r for r in contracts() if lo <= r[0] <= hi]
        losses = [mean((r[j] - r[2])**2 for r in group) for j in (3, 4, 5)]
        t3.append([label, str(len(group)), *(f'{x:.3f}' for x in losses)])
    t4 = [['Contrast', 'n', 'Dates', 'Mean Δ', 'Lower', 'Upper']]
    for key, label in [('voice', 'Vote − mean'), ('final', 'Final − mean'), ('adjustment', 'Final − raw')]:
        r = stats['stage_details'][key]
        cells = [f'{r[k]:.5f}'.replace('-', '−') for k in ('delta', 'lo', 'hi')]
        t4.append([label, str(r['n']), str(r['dates']), *cells])
    return [t1, t2, t3, t4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures', action='store_true', help='Also draw Figures 1–4 with Matplotlib.')
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O so data checks are enabled.')
    manifest = json.loads((ROOT / 'source_manifest.json').read_text(encoding='utf-8'))
    inputs = {p.relative_to(ROOT).as_posix() for p in (ROOT / 'data').glob('*.csv')} | {'expected.json'}
    if len(manifest) != len(inputs) or {item['path'] for item in manifest} != inputs:
        raise SystemExit('Input files differ from source_manifest.json.')
    for item in manifest:
        if hashlib.sha256((ROOT / item['path']).read_bytes()).hexdigest() != item['sha256']:
            raise SystemExit(f"SHA-256 mismatch for {item['path']}.")
    # Section 6.3 reports operating modes for the subset with session records.
    modes = {}
    questions = set()
    for r in read('role_modes.csv'):
        questions.add(r['id'])
        modes.setdefault(r['role'], set()).add(r['mode'])
    assert len(questions) == 58 and questions <= scored_panel().keys()
    assert {role for role, labels in modes.items() if len(labels) > 1} == {'regional'}
    stats = study()
    actual = comparisons()
    tables = manuscript_tables(stats)
    expected = json.loads((ROOT / 'expected.json').read_text(encoding='utf-8'))
    for name, value in dict(actual, tables=tables).items():
        if value != expected[name]:
            raise SystemExit(f'Unexpected values in {name}. Check the data and code against the original archive.')
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    for name, rows in actual.items():
        with (out / (name + '.csv')).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    for number, rows in enumerate(tables, 1):
        with (out / f'table{number}.csv').open('w', encoding='utf-8', newline='') as f:
            csv.writer(f, lineterminator='\n').writerows(rows)
    (out / 'results.json').write_text(json.dumps(stats, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    main_row = actual['article'][0]
    print(f"Verified Tables 1–4 and all comparisons for {main_row['n']} questions.")
    print(f"Brier score for Weles {main_row['weles']}, model average {main_row['mean12']}.")
    if args.figures:
        subprocess.run([sys.executable, '-B', str(ROOT / 'code/figures.py')], check=True)
    print('Output written to', out)


if __name__ == '__main__':
    main()
