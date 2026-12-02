"""Build the expanded-study notebook; pending stages stay explicitly pending."""
from pathlib import Path
import argparse
import nbformat as nbf

ROOT=Path(__file__).resolve().parent


def build():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[md('''# VAEP across men's NCAA seasons and action windows

**Question.** Does more historical training data improve scoring and conceding probabilities? How sensitive are the results to the amount of action context and the outcome horizon?

**Approved scope.** Men's NCAA D1 Fall 2019–2024, plus Spring 2021 in training. Retain the original 2025 pilot unchanged. Use training through 2022, validation in 2023, and a fixed retrospective assessment in 2024. The historical database is incomplete, especially in 2019–2020; this is all *eligible available* data, not a census of NCAA soccer.

**Design.** CatBoost settings remain fixed. Compare 24 training matches with the full training cohort on the same evaluation actions. Then vary one window choice at a time. Export, conversion, training, and assessment artifacts are loaded below; a missing stage is reported as pending rather than replaced with illustrative results.

[Decroos et al. (2019)](https://doi.org/10.1145/3292500.3330758) · [Prior pilot](01_vaep_baseline.ipynb)'''),
    code('''from pathlib import Path
import json, os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
from io import BytesIO
def show_figure(fig):
    buffer=BytesIO();fig.savefig(buffer,format='png',dpi=140,bbox_inches='tight')
    display(Image(data=buffer.getvalue()));plt.close(fig)
workspace = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'vaep/window_features.py').exists())
vaep=workspace/'vaep'
raw=vaep/'data/raw/men2019_2024'
dataset=vaep/'outputs/men2019_2024_windows'
run=vaep/'outputs/models_men2019_2024'
pd.options.display.float_format='{:.6f}'.format'''),
    md('''## Part A — What historical coverage is actually available?

The audit counts stored played men's D1 matches, those with events, and matches meeting the existing pilot rule: regular duration, both regulation halves, and at least 800 stored events. The 800-event rule is a continuity filter, not proof of a complete match feed. Conversion additionally reconciles goals and records semantic exclusions.

Spring 2021 is deliberately included, rather than silently treated as Fall. Other spring entries are outside this agreed experiment.'''),
    code('''manifest=json.loads((raw/'manifest.json').read_text())
coverage=pd.DataFrame(manifest['coverage']).rename(columns={'eligible_matches':'pilot_rule_eligible'})
for c in ['year','stored_matches','matches_with_events','event_rows','pilot_rule_eligible']:
    coverage[c]=pd.to_numeric(coverage[c])
coverage=coverage[(coverage.term=='Fall') | ((coverage.year==2021)&(coverage.term=='Spring'))].copy()
coverage['event_coverage_percent']=100*coverage.matches_with_events/coverage.stored_matches
display(coverage[['year','term','stored_matches','matches_with_events','event_coverage_percent','pilot_rule_eligible']])
print('Approved eligible manifest candidates:',int(coverage.pilot_rule_eligible.sum()))
if (raw/'export_complete.json').exists():
    export=json.loads((raw/'export_complete.json').read_text());print('Verified export:',export['total_matches'],'matches;',export['total_events'],'events')
else:
    print('Bulk export: pending completion. No expanded model result is claimed.')'''),
    md('''## A1 — Freeze chronology before looking at model performance

| Partition | Dates by season | Role |
|---|---|---|
| Train | 2019–2022 Fall plus Spring 2021 | Fit models, quantization borders and training priors |
| Validation | 2023 Fall | Compare context lengths; inspect calibration |
| Test | 2024 Fall | One fixed assessment after choices are frozen |

Full matches stay together. The same teams/players may appear in multiple seasons. This is later-match prediction, not unseen-player evaluation. Because these are historical seasons already present in the project, describe the assessment as retrospective.

Export is resumable by season. Conversion is match-by-match with a source-event ledger, score reconciliation, and excluded-match reports. Float32 Parquet and disk-backed matrices keep the full event collection out of Python RAM.'''),
    code('''if (dataset/'dataset.json').exists():
    data=json.loads((dataset/'dataset.json').read_text())
    seasons=pd.DataFrame([{k:s.get(k) for k in ['year','term','split','matches','accepted_matches','matches_with_rows','source_events','converted_actions','rows']} for s in data['seasons']])
    display(seasons)
    training=seasons[seasons.split=='train'].copy()
    training['share_of_training_actions_percent']=100*training.rows/training.rows.sum()
    display(training[['year','term','matches_with_rows','rows','share_of_training_actions_percent']])
    print('Eligibility:',data['eligibility'])
    print('Date boundaries:',data['date_ranges'])
else:
    print('Converted common-cohort dataset: pending.')'''),
    code('''if (dataset/'validation.json').exists():
    check=json.loads((dataset/'validation.json').read_text())
    print('Persisted-artifact validation:',check['status'])
    print('Modelling matches:',check['matches_with_rows'],'| actions:',check['rows'])
    print('Excluded match reasons (may overlap):',check['rejected_match_reasons'])
else:
    print('Independent persisted-artifact validation: pending.')'''),
    md('''## Part B — Four combinations that isolate changes

| Context actions | Outcome actions | Purpose |
|---:|---:|---|
| 3 | 10 | Expanded-data reference |
| 5 | 10 | Change context only |
| 3 | 5 | Shorten outcome horizon only |
| 3 | 15 | Lengthen outcome horizon only |

Context includes the current action and preceding actions. Outcome includes the current action and subsequent actions, for either team. All combinations use **identical action IDs**: five valid contiguous history actions and fifteen complete future-window actions, within one period/conversion segment. Thus, cohort changes cannot explain differences. This deliberately drops more boundary rows than the pilot.

The probability task changes with the outcome horizon. Longer horizons generally create more positive labels. Compare each against its own training-prevalence reference; raw Brier scores across horizons do not identify a universally best horizon. These four combinations test main effects, not context–horizon interactions. Windows count converted actions; they do not represent a fixed number of seconds or raw provider records.'''),
    md('''## B1 — Model choice and training-size control

CatBoost is the original VAEP paper's main algorithm. Retain 1,000 depth-6 trees, learning rate 0.03, L2 leaf penalty 3, seed 19 and four CPU threads from our pilot. Use numeric/one-hot features, natural prevalence, no class weighting, no early stopping and no post-hoc recalibration in this fixed study. Modern settings and the custom v3 representation are disclosed adaptations.

Training-only quantization borders are reused for validation/test. A 3 GB CatBoost RAM hint and disk-backed arrays reduce memory pressure; the hint is not a hard process-memory cap.

The small-data control uses 24 hash-selected *training* matches, matching the pilot's training-match count without borrowing its 2025 matches. The full-data reference uses all eligible training matches. Both are evaluated on the same 2023/2024 actions. This compares training-data amount within this protocol; comparing their raw scores directly to the old 2025 pilot would confound data amount, cohort and time.

The small control is one fixed subset and one model seed. Match-bootstrap intervals are conditional on these fitted models; they do not capture training-subset or training-seed uncertainty. More rows can coincide with changes in season/conference representation, so this is not a causal estimate of the benefit of adding a particular season.'''),
    code('''if (run/'experiment.json').exists():
    specification=json.loads((run/'experiment.json').read_text())
    print('Observed package versions:',specification['versions'])
    timing=[]
    for path in sorted((run/'models').glob('*/*/validation_complete.json')):
        fit=json.loads(path.read_text())
        timing.append({k:fit[k] for k in ['candidate','target','context','horizon','train_rows','elapsed_seconds']})
    display(pd.DataFrame(timing).rename(columns={'elapsed_seconds':'fit_and_validation_seconds'}))
else:
    print('Model run specification: pending.')'''),
    code('''validation_path=run/'validation_metrics.csv'
validation=pd.read_csv(validation_path) if validation_path.exists() else pd.DataFrame()
if not validation.empty:
    display(validation[validation['subset']=='all'][['candidate','target','n','positives','prevalence','brier','brier_skill','log_loss','roc_auc','average_precision']])
else:
    print('Validation model comparison: pending. Only audited coverage is available so far.')'''),
    md('''## Part C — Does additional training data help?

Use the 3/10 window for both small and full training cohorts. Positive Brier skill means improvement over that model's own training-prevalence baseline. Also compare absolute Brier/log loss on the identical evaluation actions: differences in the two training priors should not be mistaken for the entire benefit of a learned model.

Report uncertainty across matches, not as if overlapping action labels were independent. The per-model match bootstrap compares a model with its constant reference; a direct paired small-versus-full comparison is needed to quantify the uncertainty of the data-size effect. These intervals do not adjust for repeated teams or conference-level clustering.'''),
    code('''test_path=run/'test_metrics.csv'
test=pd.read_csv(test_path) if test_path.exists() else pd.DataFrame()
if not test.empty:
    d=test[(test['subset']=='all') & test.candidate.isin(['small24_c3_h10','full_c3_h10'])]
    display(d[['candidate','target','brier','brier_skill','log_loss','roc_auc','average_precision']])
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for ax,target in zip(axes,['scores','concedes']):
        q=d[d.target==target].set_index('candidate').reindex(['small24_c3_h10','full_c3_h10'])
        ax.bar(['24 training matches','All training matches'],100*q.brier_skill,color=['#8b939c','#2b8168'])
        ax.axhline(0,color='grey',lw=.7);ax.set(title=target.title(),ylabel='Brier skill (%)')
    fig.tight_layout();show_figure(fig)
else:
    print('Fixed 2024 assessment: pending. Test has not been used for window selection.')'''),
    code('''paired_path=run/'summary/paired_model_comparisons.csv'
if paired_path.exists():
    paired=pd.read_csv(paired_path)
    display(paired[(paired.partition=='test') & (paired['subset']=='all')][['comparison','target','reference_brier','candidate_brier','brier_gain','brier_gain_low95','brier_gain_high95','matches']])
    print('Positive paired gains favor the full-data or longer-context candidate over its reference.')
    for target in ['scores','concedes']:
        row=paired[(paired.partition=='test') & (paired['subset']=='all') & (paired.comparison=='More training matches') & (paired.target==target)].iloc[0]
        direction='reduced' if row.brier_gain>0 else 'increased'
        percent=100*abs(row.brier_gain)/row.reference_brier
        uncertainty='The match-bootstrap interval favors more data.' if row.brier_gain_low95>0 else ('The interval favors the smaller model.' if row.brier_gain_high95<0 else 'The interval spans zero.')
        display(Markdown(f'**{target.title()}:** full training {direction} 2024 Brier loss by **{percent:.1f}%** relative to the 24-match control. {uncertainty}'))
else:
    print('Paired model-versus-model confidence intervals: pending frozen study completion.')'''),
    md('''## C1 — Longer context and different horizons

Compare 3/10 with 5/10 to isolate context length. For horizon comparisons, inspect prevalence, calibration and skill against horizon-specific references. Keep scoring and conceding separate. A useful scoring result does not establish reliable defensive values.'''),
    code('''if not test.empty:
    full=test[(test['subset']=='all') & test.candidate.str.startswith('full_')]
    display(full[['candidate','target','n','prevalence','brier_skill','log_loss','roc_auc','average_precision']])
    fig,axes=plt.subplots(1,2,figsize=(11,3.5))
    order=['full_c3_h5','full_c3_h10','full_c3_h15','full_c5_h10']
    for ax,target in zip(axes,['scores','concedes']):
        d=full[full.target==target].set_index('candidate').reindex(order)
        ax.bar(['3 / 5','3 / 10','3 / 15','5 / 10'],100*d.brier_skill,color=['#3779a6','#2b8168','#b37534','#8762a8'])
        ax.axhline(0,color='grey',lw=.7);ax.set(title=target.title(),xlabel='Context / outcome actions',ylabel='Brier skill (%)')
    fig.tight_layout();show_figure(fig)
else:
    print('Window sensitivity results: pending.')'''),
    md('''## C2 — Recognition of existing goals versus ordinary actions

Post-action features legitimately contain the current result, including a scored goal. Report results after excluding current goals/own goals as well. Large overall gains can coexist with poor probabilities for ordinary passes or defensive actions, as our pilot demonstrated.'''),
    code('''if not test.empty:
    display(test[test.candidate.str.startswith('full_')][['candidate','target','subset','n','positives','brier_skill','log_loss','roc_auc']])
    print('Both subsets use the all-training-state prevalence reference. Paired model comparisons use absolute loss differences.')
else:
    print('Non-goal diagnostics: pending.')'''),
    md('''## C3 — Calibration on later seasons

Compare mean predicted probabilities with observed frequencies. Points use equal-count bins with tied probabilities kept together; the CSV includes bin counts and positive counts. These diagnostics describe the frozen models. They do not trigger a test-driven recalibration.'''),
    code('''calibration=run/'summary/calibration_comparison.png'
if calibration.exists():
    display(Image(filename=str(calibration)))
    display(pd.read_csv(run/'summary/calibration_comparison.csv'))
    display(Image(filename=str(run/'summary/window_calibration.png')))
else:
    print('Calibration comparison: pending completed study summary.')'''),
    md('''## C4 — Which action context does the model use?

CatBoost's default prediction-value-change importances describe variation in the fitted model's predictions. Values are normalized within each model, can be shared by correlated features, and do not establish causal effects. `a0` is the current action; `a1` is its predecessor, and so on. Current goal-result features can be especially informative because this is post-action valuation. The non-goal diagnostics remain essential.'''),
    code('''importance=run/'summary/feature_importance.png'
if importance.exists():
    display(Image(filename=str(importance)))
    display(pd.read_csv(run/'summary/context_importance.csv'))
else:
    print('Feature-importance diagnostic: pending frozen model summary.')'''),
    md('''## Part D — Interpretation and action review

After the fixed probability assessment, review extreme action values using source-linked pitch sequences, retaining the pilot's perspective swaps, boundary rules, and schematic-endpoint labels. Values under different horizons are different short-term estimands, not interchangeable goal contributions. Check whether examples and action-type summaries remain stable before making player claims.

The gallery uses the predeclared full-data 3/10 reference for both targets, so its model identity stays fixed independently of the validation context choice.

No expanded player ranking or causal transfer-performance claim follows automatically from a larger training sample. Historical coverage, conference mix, Spring 2021, conversion gaps and role differences all remain relevant.'''),
    code('''gallery=run/'summary/expanded_action_gallery.png'
if gallery.exists():
    display(Image(filename=str(gallery)))
    reviewed=pd.read_csv(run/'summary/review_events.csv')
    display(reviewed[['category','game_id','source_event_id','type_name','result_name','offensive_value','defensive_value','vaep_value','label_scores_h10','label_concedes_h10','review_note']])
    highpass=reviewed[reviewed.category.eq('Highest measured pass')]
    if not highpass.empty:
        event=highpass.iloc[0]
        display(Markdown(f"**Extreme-value audit:** pass event {int(event.source_event_id)} has predicted scoring probability {event.p_scores:.3f} and observed 10-action scoring label {int(event.label_scores_h10)}. {event.review_note}. This case must not be presented as verified player quality."))
    print('Exploratory high-probability tail audit; thresholds added after fixed assessment, without model changes:')
    display(pd.read_csv(run/'summary/probability_tail_audit.csv').query("subset == 'excluding_current_goals'"))
    display(Markdown('A high-probability forecast can fail under a calibrated model. Only four non-goal scoring states exceed 0.75 here, and three have an observed scoring label of one. The selected pass alone does not establish miscalibration or a provider annotation error.'))
    display(pd.read_csv(run/'summary/action_type_values.csv').sort_values('actions',ascending=False))
    print(json.loads((run/'summary/action_review.json').read_text()))
else:
    print('Held-out action review: pending frozen probability results.')'''),
    md('''## Reading the findings

- Use the paired confidence intervals to assess whether the full-data 3/10 model improves on the 24-match control. Positive gains favor more training data; intervals spanning zero leave the direction uncertain under match resampling.
- Judge conceding separately from scoring, and repeat the comparison after excluding current goals. Goal recognition alone does not validate ordinary-action values.
- Compare context lengths using the 2023 validation choice. The 2024 comparison is descriptive confirmation after that choice is frozen.
- Compare horizons as distinct targets, using prevalence and horizon-specific constant references. Action values inherit that horizon definition.
- Selected extremes are audit cases. The random non-goal panel and action-type counts provide additional context, without validating a player leaderboard.

## Run the study

```bash
python -m vaep.extract_multiseason
python -m vaep.build_multiseason
python -m vaep.run_multiseason --validation-only
# After the validation comparison has been frozen:
python -m vaep.run_multiseason
python -m vaep.summarize_multiseason
python -m vaep.review_multiseason_actions
python -m vaep.make_multiseason_notebook --execute --html
```

Exports and season conversion resume from verified files. Training resumes completed model stages without changing their settings. The original pilot files remain unchanged. A revised protocol requires a new output directory and a newly declared evaluation plan.''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    path=ROOT/'notebooks/02_multiseason_windows.ipynb';path.parent.mkdir(exist_ok=True);nbf.write(nb,path)
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--html',action='store_true');args=p.parse_args()
    path=build()
    if args.execute:
        from IPython.core.interactiveshell import InteractiveShell
        from IPython.utils.capture import capture_output
        import os
        shell=InteractiveShell.instance();os.chdir(ROOT.parent)
        nb=nbf.read(path,as_version=4);i=0
        for cell in nb.cells:
            if cell.cell_type!='code':continue
            i+=1
            with capture_output() as captured:result=shell.run_cell(cell.source,store_history=False)
            if result.error_before_exec or result.error_in_exec:raise RuntimeError(f'Cell {i} failed') from (result.error_before_exec or result.error_in_exec)
            cell.execution_count=i;cell.outputs=[]
            if captured.stdout:cell.outputs.append(nbf.v4.new_output('stream',name='stdout',text=captured.stdout))
            if captured.stderr:cell.outputs.append(nbf.v4.new_output('stream',name='stderr',text=captured.stderr))
            for item in captured.outputs:cell.outputs.append(nbf.v4.new_output('display_data',data=item.data,metadata=item.metadata))
        nb.metadata['execution_method']='Sequential in-process IPython; saved artifacts only; pending stages explicitly marked'
        nbf.write(nb,path)
    if args.html:
        import sys
        from nbconvert import HTMLExporter
        templates=Path(sys.base_prefix)/'share/jupyter/nbconvert/templates'
        exporter=HTMLExporter(template_name='classic',extra_template_basedirs=[str(templates)],extra_template_paths=[str(templates)])
        html,_=exporter.from_notebook_node(nbf.read(path,as_version=4))
        path.with_suffix('.html').write_text(html)
    print(path)
