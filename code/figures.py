"""Recreate the four English manuscript figures as vector PDFs."""
import json
from statistics import mean

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from comparisons_article import keyed, scored_panel, stage_records
from contracts import ROOT, contracts
from stage_analysis import mapped, pooled, role_pairs
from topic_analysis import figure2_values

OUT = ROOT / 'results'
ink, sea, grey, line, muted = '#163344', '#006b75', '#66717c', '#d5dfe3', '#506577'

mpl.rcParams.update({
    'font.size': 10, 'pdf.fonttype': 42,
    **{f'axes.spines.{side}': False for side in ('top', 'right', 'left', 'bottom')},
    'axes.labelcolor': '#213949', 'text.color': '#152f41',
    'xtick.color': '#415668', 'ytick.color': '#415668',
    'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.axisbelow': True,
})


def save(fig, number):
    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / f'fig{number}.pdf', dpi=450, bbox_inches='tight', pad_inches=.06,
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def figure1():
    """Reconstruct the copper forecast from the research and synthesis votes."""
    q = 'Q039'
    panel = scored_panel()
    stage = stage_records(panel)[q]
    roles = json.loads(stage['roles'])
    initial = json.loads(stage['initial'])
    adjustment = keyed('calibration', panel)[q]
    raw = pooled(json.loads(stage['synthesis']))
    final = mapped(raw, adjustment)
    assert abs(raw - float(adjustment['raw'])) < 1e-10
    assert abs(final - float(stage['final'])) < 1e-10
    assert round(final, 4) == float(panel[q]['Weles'])

    labels = {
        'primary': 'Primary sources', 'counter': 'Counterargument', 'history': 'History',
        'osint': 'Open sources', 'data': 'Data', 'regional': 'Regional', 'media': 'News',
        'institutions': 'Institutions', 'adversarial': 'Falsification', 'markets': 'Markets',
    }
    estimates = sorted(zip(initial, roles, strict=True), key=lambda pair: pair[0])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.45), width_ratios=[1.13, 1])
    fig.subplots_adjust(left=.16, right=.96, top=.86, bottom=.14, wspace=.31)
    for ax, title in zip((a, b), ('Research roles', 'Forecast stages')):
        ax.text(0, 1.073, title, transform=ax.transAxes, weight='bold', color=ink, fontsize=11.2)
        ax.tick_params(labelsize=9)
    ticks = [0, .2, .4, .6]
    a.set(xlim=(0, .65), xticks=ticks, ylim=(-.6, len(estimates) - .4),
          yticks=range(len(estimates)), yticklabels=[labels[role] for _, role in estimates])
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    a.grid(axis='x', color=line, lw=.6)
    for i, (p, _) in enumerate(estimates):
        a.hlines(i, 0, p, color='#aabcc5', lw=1.1)
        a.plot(p, i, 'o', color=ink, ms=5.1)
        a.text(p + .023, i, f'{p:.0%}', va='center', color=ink, fontsize=8.6,
               bbox=dict(facecolor='white', edgecolor='none', pad=.3))
    b.set(xlim=(-.55, 2.55), ylim=(0, .7), yticks=ticks,
          xticks=range(3), xticklabels=['Mean', 'Pool', 'Final'])
    b.yaxis.set_major_formatter(PercentFormatter(1, 0))
    b.grid(axis='y', color=line, lw=.6)
    stages = [mean(initial), raw, final]
    b.bar(range(3), stages, width=.58, color=['#a6b6c0', grey, sea])
    for i, p in enumerate(stages):
        b.text(i, p + .024, f'{p:.1%}', ha='center', color=sea if i == 2 else ink,
               fontsize=9.6, weight='bold')
    save(fig, 1)


def figure2():
    values = sorted(gap for date, question, gap in figure2_values())
    n = len(values)
    fig, ax = plt.subplots(figsize=(7.35, 3.45))
    fig.subplots_adjust(left=.1, right=.985, bottom=.18, top=.87)
    ax.grid(axis='y', color=line, lw=.65)
    ax.bar(range(1, n + 1), values, color=[sea if x > 0 else grey for x in values], width=.79)
    ax.axhline(0, color=ink, lw=.85)
    ax.set(xlim=(.35, n + .65), xticks=[1, 20, 40, 60, n],
           xlabel='Questions in order of increasing score difference',
           ylabel='Difference in Brier scores')
    labels = [('Lower score for Weles', sea, sum(x > 0 for x in values)),
              ('Lower score for the model average', grey, sum(x < 0 for x in values))]
    ax.legend([mpl.patches.Patch(color=c) for _, c, _ in labels],
              [f'{text} (n = {count})' for text, _, count in labels],
              frameon=False, loc='lower center', ncol=2, bbox_to_anchor=(.5, 1.01),
              handlelength=1, fontsize=9.4)
    save(fig, 2)


def figure3():
    rows = list(contracts())
    fig, axs = plt.subplots(1, 2, figsize=(7.45, 4.3), sharey=True)
    fig.subplots_adjust(top=.88, wspace=.12, bottom=.21)
    ticks = [0, .25, .5, .75, 1]
    for ax, j, label in zip(axs, [4, 3], ['Mean of 12 model runs', 'Weles']):
        ax.grid(color=line, lw=.6)
        ax.plot([0, 1], [0, 1], color='#64748b', ls='--', lw=1.1)
        for long, c, marker in [(False, '#7c8791', 'o'), (True, sea, '^')]:
            sub = [x for x in rows if (x[0] > 7) == long]
            ax.scatter([x[5] for x in sub], [x[j] for x in sub], s=38 if long else 28,
                       alpha=.88, color=c, marker=marker, edgecolor='white', linewidth=.45)
        ax.set(xlabel='Market price', xlim=(-.04, 1.04), ylim=(-.04, 1.04),
               aspect='equal', xticks=ticks, yticks=ticks)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.tick_params(labelsize=8.7)
        ax.text(0, 1.06, label, transform=ax.transAxes, weight='bold', fontsize=11.2)
    axs[0].set_ylabel('Forecast probability')
    fig.legend(handles=[
        Line2D([], [], marker='o', ms=6, color='#7c8791', ls='', label='1–7 days'),
        Line2D([], [], marker='^', ms=7, color=sea, ls='', label='8–50 days'),
    ], loc='lower center', ncol=2, handlelength=1.6, handletextpad=.45,
       columnspacing=1.9, frameon=False, fontsize=9.3)
    save(fig, 3)


def figure4():
    pairs = list(role_pairs().values())
    gaps = [round(100 * abs(a - b), 8) for a, b in pairs]
    bins = [0, 1, 5, 10, 20, 100]
    counts = [gaps.count(0)] + [sum(lo < gap <= hi for gap in gaps)
                                for lo, hi in zip(bins, bins[1:])]
    assert sum(counts) == len(pairs)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.45, 3.65))
    fig.subplots_adjust(top=.85, wspace=.34, bottom=.18, right=.98)
    for ax, title in zip((a, b), ('Paired estimates', 'Absolute gap (pp)')):
        ax.text(0, 1.075, title, transform=ax.transAxes, weight='bold', fontsize=10.4)
    ticks = [0, .25, .5, .75, 1]
    a.set(xlim=(-.04, 1.04), ylim=(-.04, 1.04), xticks=ticks, yticks=ticks,
          xlabel='Primary sources', ylabel='Counterarguments')
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.grid(color=line, lw=.6)
    a.plot([0, 1], [0, 1], ls='--', color=muted, lw=1.1)
    a.scatter(*zip(*pairs), s=28, c=sea, alpha=.8, edgecolor='white', linewidth=.45)
    b.set(xlim=(0, max(counts) + 4), ylim=(-.55, 5.55), yticks=range(6),
          yticklabels=['>20', '(10, 20]', '(5, 10]', '(1, 5]', '(0, 1]', 'Tie'],
          xticks=range(0, max(counts) + 4, 5), xlabel='Questions')
    b.grid(axis='x', color=line, lw=.6)
    b.barh(range(6), counts[::-1], color=[sea]*5 + [grey], height=.62)
    for j, count in enumerate(counts[::-1]):
        b.text(count + .6, j, str(count), va='center', weight='bold', size=9, color=ink,
               bbox=dict(facecolor='white', edgecolor='none', pad=.3))
    save(fig, 4)


if __name__ == '__main__':
    figure1()
    figure2()
    figure3()
    figure4()
