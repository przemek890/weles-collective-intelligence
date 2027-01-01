"""Generate the horizon groups used in Table 3 and Figure 3."""
import csv
from pathlib import Path
from statistics import mean
from datetime import date

ROOT = Path(__file__).resolve().parents[1]


def contracts():
    folder = ROOT/'data'
    with (folder/'panel.csv').open(encoding='utf-8', newline='') as f:
        panel = {q:(int(y),float(w),mean(map(float,models)))
                 for c,q,y,w,*models in list(csv.reader(f))[1:] if y and all(models)}
    with (folder/'questions.csv').open(encoding='utf-8', newline='') as f:
        dates = {r['id']:r for r in csv.DictReader(f)}
    with (folder/'quotes.csv').open(encoding='utf-8', newline='') as f:
        for q,venue,value,forecast,quote,bid,ask,bid_ask_at,basis,interval in list(csv.reader(f))[1:]:
            if q not in panel:
                continue
            assert 0 <= float(value) <= 1 and date.fromisoformat(quote) <= date.fromisoformat(forecast)
            if venue == 'kalshi':
                assert bid_ask_at == quote and interval in ('60', '1440')
                assert basis in ('midpoint', 'last_trade') and dates[q]['settled_at']
                if basis == 'midpoint':
                    assert abs(float(value) - (float(bid)+float(ask))/2) < 1e-10
            else:
                assert venue == 'polymarket' and basis == 'history' and not interval
            assert bool(bid) == bool(ask) == bool(bid_ask_at)
            if bid_ask_at:
                assert date.fromisoformat(bid_ask_at) <= date.fromisoformat(forecast) and 0 <= float(bid) <= float(ask) <= 1
            issued = date.fromisoformat(forecast)
            assert issued.isoformat()==dates[q]['forecast_date']
            days = (date.fromisoformat(dates[q]['date'])-issued).days
            yield days,venue,*panel[q],float(value)
