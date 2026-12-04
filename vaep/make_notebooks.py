"""Generate the VAEP evaluation and event-review notebooks from the saved train.py outputs.

    python -m vaep.make_notebooks --execute --output vaep/outputs/models/notebooks
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

SETUP = """from pathlib import Path
from io import BytesIO
import hashlib
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

workspace = next(p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p / 'vaep/train.py').exists())
if str(workspace) not in sys.path:
    sys.path.insert(0, str(workspace))
vaep = workspace / 'vaep'
run = Path(os.environ.get('VAEP_MODELS', vaep / 'outputs/models'))
raw = Path(os.environ.get('VAEP_SNAPSHOT', vaep / 'data/raw/snapshot'))
groups = {'male': 'Men', 'female': 'Women'}
reports = {g: json.loads((run / g / 'complete.json').read_text()) for g in groups}
recipes = {g: json.loads((run / g / 'recipe.json').read_text()) for g in groups}
frozen = {g: json.loads((run / g / 'frozen_models.json').read_text()) for g in groups}

def show_figure(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format='png', dpi=140, bbox_inches='tight')
    display(Image(data=buffer.getvalue()))
    plt.close(fig)
"""

def results_cells():
    return [
        md("""# VAEP evaluation (3 previous actions, 10-action outlook)

Two NCAA Division I CatBoost pipelines estimate scoring and conceding probabilities separately for men's and women's matches. Each state uses the current converted action and its two predecessors. Each label covers the current action and nine following actions in the same period and conversion segment. The pipeline uses a custom Wyscout v3 action representation.

Training uses available eligible matches through 2023. Fall 2024 is the development diagnostic and Fall 2025 is the single held-out test season. The 40 previously reviewed men's matches are excluded from test metrics and remain eligible for event scoring. Fall 2026 is scoring-only."""),
        code(SETUP),
        md("""## Held-out probability accuracy

Brier loss is mean squared error between a probability and a binary outcome. The constant baseline for each head uses that head's positive rate in its own training cohort. Brier skill is the percentage reduction in loss relative to that baseline. Each head forecasts a different outcome and has its own prevalence."""),
        code("""metrics = pd.DataFrame([
    {'Group': groups[g], 'Split': split, 'Target': target,
     'Training states': frozen[g][target]['training_rows'],
     'Matches': m['matches'], 'Action states': m['rows'],
     'Observed positives (%)': 100 * m['positive'] / m['rows'],
     'Brier loss': m['brier'], 'Baseline Brier loss': m['prevalence_baseline_brier'],
     'Brier skill (%)': 100 * m['brier_skill']}
    for g, report in reports.items()
    for split, targets in report['metrics'].items()
    for target, m in targets.items()
])
assert all(r['history'] == 3 and r['horizon'] == 10 for r in recipes.values())
assert len(recipes['male']['pilot_excluded_matches']) == 40
assert not recipes['female']['pilot_excluded_matches']
test = metrics.query("Split == 'test'")
display(test.drop(columns='Split').round(6))
fig, ax = plt.subplots(figsize=(7, 3.6))
test.pivot(index='Group', columns='Target', values='Brier skill (%)')[['scores', 'concedes']].plot.bar(
    ax=ax, color=['#17685c', '#5275a4'], rot=0)
ax.set(ylabel='Reduction in Brier loss (%)', xlabel='', title='Fall 2025 held-out probability accuracy')
ax.legend(['Scoring', 'Conceding'], frameon=False)
ax.spines[['top', 'right']].set_visible(False)
show_figure(fig)
display(metrics.query("Split == 'validation'").drop(columns='Split').round(6))"""),
        md("""Both groups improved over their constant baselines on both targets. The gain is larger for scoring. The current action includes its recorded outcome, so the all-action Brier scores include states where the current action itself is a goal. These summaries do not establish calibration, non-goal-only skill, or player-rating validity."""),
        md("""## Export coverage

A source row receives a value only when the conversion and surrounding action history support pricing it. Rejected matches, merged duel counterparts, context rows and sequence boundaries can leave values missing. The export preserves those source rows with SQL NULLs."""),
        code("""coverage = pd.DataFrame([
    {'Group': groups[g], 'Term': ' '.join(part['file'].removesuffix('.parquet').split('_')[1:]),
     'Source events': part['counts']['rows'], 'Scored events': part['counts']['priced'],
     'Accepted matches': part['counts'].get('matches_accepted', 0),
     'Ineligible matches': part['counts'].get('matches_source_eligibility', 0),
     'Rejected after conversion': part['counts'].get('matches_conversion_rejected', 0)}
    for g, report in reports.items() for part in report['partitions']
])
totals = coverage.groupby('Group', sort=False)[['Source events', 'Scored events']].sum()
assert all(totals.loc[groups[g], 'Source events'] == reports[g]['event_rows'] for g in groups)
totals['Coverage (%)'] = 100 * totals['Scored events'] / totals['Source events']
coverage['Coverage (%)'] = 100 * coverage['Scored events'] / coverage['Source events']
display(totals.round(2))
display(coverage.round(2))
fig, ax = plt.subplots(figsize=(8, 3.6))
fall = coverage.loc[coverage['Term'].str.endswith('fall')]
for group, values in fall.groupby('Group', sort=False):
    ax.plot(values['Term'].str[:4], values['Coverage (%)'], marker='o', label=group)
ax.set(ylabel='Source events with a score (%)', xlabel='Fall season', ylim=(0, 100))
ax.legend(frameon=False)
ax.spines[['top', 'right']].set_visible(False)
show_figure(fig)"""),
        md("""The consolidated local outputs are `outputs/models/male/event_vaep_male.parquet` and `outputs/models/female/event_vaep_female.parquet`. Each contains `event_id`, `vaep_offensive`, `vaep_defensive`, and `vaep_value`. See the event-review notebook for how the component values relate to source events and modeled probabilities."""),
    ]


def event_cells():
    return [
        md("""# VAEP event review

This notebook checks the exported action values against the frozen models and reviews illustrative passes. It uses Fall 2025 for examples and Fall 2025–2026 for descriptive coverage by Wyscout source event type. Fall 2026 contributes no test metrics. All queries use local Parquet."""),
        code(SETUP),
        md("""## Event coverage by recorded action type

These groups use the raw Wyscout type. A raw duel can become a representative duel, tackle or take-on in the action converter. It can also be the discarded counterpart of a paired duel."""),
        code("""import duckdb

typed = []
with duckdb.connect() as con:
    for gender in groups:
        for year in (2025, 2026):
            name = f'{gender}_{year}_fall.parquet'
            result = con.execute('''
                SELECT coalesce(e.type_primary, 'missing') AS event_type,
                       count(*) AS source_events, count(v.event_id) AS matched_events,
                       count(v.vaep_value) AS scored_events, avg(v.vaep_offensive) AS mean_offensive,
                       avg(v.vaep_defensive) AS mean_defensive
                FROM read_parquet(?) e
                LEFT JOIN read_parquet(?) v USING (event_id)
                GROUP BY 1 ORDER BY source_events DESC
            ''', [str(raw / name), str(run / gender / 'events' / name)]).df()
            recorded = next(p['counts'] for p in reports[gender]['partitions'] if p['file'] == name)
            assert result.source_events.sum() == result.matched_events.sum() == recorded['rows']
            assert result.scored_events.sum() == recorded['priced']
            typed.append(result.assign(group=groups[gender], season=year))
types = pd.concat(typed, ignore_index=True)
types['coverage_pct'] = 100 * types.scored_events / types.source_events
display(types.loc[types.event_type.isin(['pass', 'duel', 'interception', 'shot', 'carry'])]
        .drop(columns='matched_events').sort_values(['season', 'group', 'event_type']).round(5))"""),
        md("""## Pass examples from the held-out season

For each group, seed 19 selects the order of candidate matches. We review eight accepted matches and select the highest and lowest total-VAEP pass with a measured endpoint and a complete ten-action label window in that sample. The men's reviewed pilot matches are excluded from the sample. These cases illustrate how to read scores and do not characterize the full distribution."""),
        code("""import random
from catboost import CatBoostClassifier
from vaep.train import TARGETS, has_label, predict, prepare_match
from vaep.value_actions import price_actions
from vaep.plot_actions import draw_action, pitch

manifest = json.loads((raw / 'manifest.json').read_text())
examples = []
with duckdb.connect() as con:
    for gender in groups:
        models = {}
        for target in TARGETS:
            path = run / gender / f'{target}.cbm'
            assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen[gender][target]['sha256']
            model = CatBoostClassifier()
            model.load_model(str(path))
            models[target] = model
        name = f'{gender}_2025_fall.parquet'
        excluded = set(recipes[gender]['pilot_excluded_matches'])
        games = sorted((g for g in manifest['matches'] if g['gender'] == gender
                        and g['year'] == 2025 and g['term'].lower() == 'fall'
                        and int(g['match_id']) not in excluded),
                       key=lambda g: int(g['match_id']))
        random.Random(19).shuffle(games)
        selected = []
        accepted = 0
        for game in games:
            source = con.execute('SELECT * FROM read_parquet(?) WHERE match_id=? ORDER BY event_id',
                                 [str(raw / name), int(game['match_id'])])
            columns = [d[0] for d in source.description]
            events = [dict(zip(columns, row)) for row in source.fetchall()]
            _, _, actions, rows, status = prepare_match((game, events))
            if status != 'accepted' or not rows:
                continue
            p = predict(models, rows)
            estimates = [dict(game_id=r['game_id'], action_id=r['action_id'],
                              p_scores=pair[0], p_concedes=pair[1]) for r, pair in zip(rows, p, strict=True)]
            values = price_actions(actions, estimates)
            eligible = {str(r['action_id']): r for r in rows if has_label(r)}
            for value in values:
                label = eligible.get(str(value['action_id']))
                if (value['status'] == 'priced' and value['type_name'] in ('pass', 'cross')
                    and value['endpoint_method'] == 'provider_pass_endpoint' and label):
                    i = int(value['action_id'])
                    history = [a for a in actions[max(0, i - 2):i]
                               if a['segment_id'] == value['segment_id'] and a['period_id'] == value['period_id']]
                    selected.append((value, label, history))
            accepted += 1
            if accepted == 8:
                break
        assert accepted == 8 and len(selected) >= 2
        for caption, chooser in [('High', max), ('Low', min)]:
            value, label, history = chooser(selected, key=lambda x: x[0]['vaep_value'])
            saved = con.execute('''
                SELECT vaep_offensive, vaep_defensive, vaep_value FROM read_parquet(?) WHERE event_id=?
            ''', [str(run / gender / 'events' / name), int(value['source_event_id'])]).fetchall()
            assert len(saved) == 1
            assert np.allclose(saved[0], [value['offensive_value'], value['defensive_value'], value['vaep_value']],
                               atol=1e-12, rtol=0)
            examples.append((groups[gender], caption, value, label, history))"""),
        code("""fig, axes = plt.subplots(2, 2, figsize=(10.5, 7))
records = []
for ax, (group, caption, a, label, history) in zip(axes.flat, examples, strict=True):
    pitch(ax)
    for j, previous in enumerate(history, 1):
        draw_action(ax, previous, a['team_id'], label=str(j))
    draw_action(ax, a, a['team_id'], highlight=True, label='Pass')
    ax.set_title(f"{group} · {caption.lower()} example · VAEP {a['vaep_value']:+.4f}")
    records.append({'Group': group, 'Sample rank': caption,
                    'Match': a['game_id'], 'Event': a['source_event_id'],
                    'Period': a['period_id'], 'Period minute': a['time_seconds'] / 60,
                    'P(score) before': a['p_scores_before'], 'P(score) after': a['p_scores'],
                    'P(concede) before': a['p_concedes_before'], 'P(concede) after': a['p_concedes'],
                    'Offensive': a['offensive_value'], 'Defensive': a['defensive_value'],
                    'Total': a['vaep_value'], 'Observed score': label['label_scores'],
                    'Observed concede': label['label_concedes'], 'Reset': a['reset_reason']})
fig.tight_layout()
show_figure(fig)
display(pd.DataFrame(records).round(5).T)"""),
        md("""Offensive VAEP is the change in scoring probability. Defensive VAEP is the reduction in conceding probability. On a change of possession, the previous probabilities are reassigned to the current acting team's perspective before differencing. A modeled change is an association with the observed state, and the observed label says what followed in that sequence. A scored event by itself cannot establish player quality or what would happen if a team chose a different action."""),
    ]


def build(output, execute):
    output.mkdir(parents=True, exist_ok=True)
    for name, cells in (("01_evaluation", results_cells()),
                        ("02_event_review", event_cells())):
        notebook = nbf.v4.new_notebook(cells=cells, metadata={
            "kernelspec": dict(name="python3", display_name="Python 3", language="python"),
        })
        if execute:
            from IPython.core.interactiveshell import InteractiveShell
            from IPython.utils.capture import capture_output

            shell = InteractiveShell.instance()
            shell.reset(new_session=False)
            for i, cell in enumerate(notebook.cells, 1):
                if cell.cell_type != "code":
                    continue
                print(f"{name}: executing cell {i}", flush=True)
                with capture_output() as captured:
                    result = shell.run_cell(cell.source, store_history=False)
                if result.error_before_exec or result.error_in_exec:
                    raise RuntimeError(f"{name}, cell {i} failed") from (result.error_before_exec or result.error_in_exec)
                cell.execution_count = i
                if captured.stdout:
                    cell.outputs.append(nbf.v4.new_output("stream", name="stdout", text=captured.stdout))
                for item in captured.outputs:
                    cell.outputs.append(nbf.v4.new_output("display_data", data=item.data, metadata=item.metadata))
        nbf.validate(notebook)
        nbf.write(notebook, output / f"{name}.ipynb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "notebooks")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    build(args.output, args.execute)
