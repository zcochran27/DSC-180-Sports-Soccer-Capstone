"""Author the study notebook; optional execution reads saved results, never refits."""
from pathlib import Path
import argparse
import nbformat as nbf

ROOT=Path(__file__).resolve().parent


def build():
    md=nbf.v4.new_markdown_cell
    code=nbf.v4.new_code_cell
    cells=[
    md('''# VAEP on NCAA soccer: a first probability and action-value study

**Question.** Can an event-based model estimate which actions improve a team's short-term scoring prospects or reduce its risk of conceding?

**Scope.** Men's Fall 2025, a deterministic 40-match pilot. This is an adaptation of Decroos et al. (2019), using our documented native-Wyscout-v3 representation rather than certified SPADL. It is an initial experiment, not a validated recruitment ranking.

**Plan.** Part A explains the data, labels and model choices. Part B compares probabilities on validation matches. Part C reports the single frozen test assessment. Part D inspects source-linked actions on a pitch. The notebook reads saved experiment artifacts: opening it does not retrain models, query MotherDuck or tune on test.

[Original KDD paper](https://doi.org/10.1145/3292500.3330758) · [socceraction formula](https://github.com/ML-KULeuven/socceraction/blob/master/socceraction/vaep/formula.py) · [xT–VAEP comparison](https://verilearn.cs.kuleuven.be/sites/verilearn.cs.kuleuven.be/files/xt-vs-vaep-aits.pdf)'''),
    code('''from pathlib import Path
import json
import os
import pandas as pd
from IPython.display import display, Image

workspace = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'vaep/modelling.py').exists())
vaep = workspace / 'vaep'
run = Path(os.environ.get('VAEP_RUN', vaep / 'outputs/models_2026-11-19_catboost'))
experiment = json.loads((run / 'experiment.json').read_text())
summary = json.loads((vaep / 'outputs/men2025_pilot/dataset_summary.json').read_text())
pd.options.display.float_format = '{:.6f}'.format
print('Run:', run.name)
print('CatBoost:', experiment['versions']['catboost'])
print('Scope:', summary['scope'])'''),
    md('''## Part A — What information does the model see?

Each row describes the state **after an action**, using that action and two predecessors, oriented to the acting team. Inputs include action type/result, geometry, timing, and reconstructed score. Final scores, future possession outcomes, identity IDs and post-shot xG are not features.

The targets ask whether the acting team scores or concedes during the **current action plus the next nine converted actions**, including opponent actions. Only complete windows enter this first fit. We do not bridge period boundaries or unresolved conversion gaps. This differs from some reference implementations and changes which rows are included.

Whole matches and UTC calendar dates stay together in chronological partitions. Players/teams may recur across partitions: this tests later matches, not unseen-player generalization. Neighboring labels overlap; 54,234 rows are not 54,234 independent observations.'''),
    code('''cohort = pd.DataFrame(summary['splits']).T
display(cohort[['model_matches', 'model_rows', 'score_positives', 'concede_positives', 'first_date', 'last_date']])'''),
    md('''## A1 — Why these models?

| Model | Why included | Fixed configuration |
|---|---|---|
| Training prevalence | The paper's no-feature reference; reveals whether contextual modeling adds anything | One constant per target, fitted on train only |
| Logistic regression | Transparent baseline, also tested in the paper | L2, L-BFGS, C=1; train-only scaling |
| XGBoost | Nonlinear comparator from the paper | 100 trees, depth 3, learning rate 0.1 |
| CatBoost | Primary reproduction model: the paper's main algorithm | 1,000 trees, depth 6, learning rate 0.03, L2 leaf penalty 3 |

Modern versions and explicit settings are recorded in `experiment.json`; the CatBoost settings are not asserted to equal 2019 defaults. All candidates use the same numeric/one-hot handoff. We have **not** reproduced native categorical encoding or the original multi-season professional dataset. Four CPU threads and seed 19 are used where applicable.

No class balancing, resampling, post-hoc recalibration or early stopping is used in this first fixed comparison. CatBoost also receives location-only, type-only, and location-plus-type feature sets, inspired by the paper's feature ablations. Their exact feature definitions are project adaptations.'''),
    code('''display(pd.DataFrame([{'model': name, 'reason': reason} for name, reason in experiment['model_reasons'].items()]))
print('Comparison selection rule:', experiment['selection'])
print('Validation-selected pair:', experiment['selected'])
print('Primary reproduction display remains CatBoost for both targets.')'''),
    md('''## Part B — Do contextual probabilities improve on a constant?

The original study reports Brier score and ROC-AUC. We retain those, and add log loss, average precision, calibration, and paired gains with whole-match bootstrap intervals. Lower Brier/log loss is better. Higher ROC-AUC/average precision is better; neither establishes calibration.

**Brier skill** is `1 − model Brier / constant Brier`, with the constant fixed at training prevalence. Positive values favor the model. Selection uses validation Brier, with log loss as a tie-break; CatBoost remains the literature-linked primary model. No test labels participate in selection.'''),
    code('''validation = pd.read_csv(run / 'evaluation_validation/metrics.csv')
columns = ['candidate', 'target', 'brier', 'brier_skill', 'log_loss', 'roc_auc', 'average_precision']
display(validation[validation['subset'].eq('all')][columns])
display(Image(filename=str(run / 'evaluation_validation/figures/brier_comparison.png')))'''),
    md('''## B1 — Calibration and rare outcomes

Compare predicted probability with observed frequency. Calibration bins contain similar numbers of rows; tied predictions stay together. Bin counts/positives are in `calibration.csv`. These eight-match curves are noisy and are diagnostic rather than a license for elaborate recalibration.

Precision–recall emphasizes rare positive states. The horizontal reference uses evaluation prevalence for visual context; it is not fitted as a predictive model.'''),
    code('''display(Image(filename=str(run / 'evaluation_validation/figures/probability_diagnostics.png')))
intervals = json.loads((run / 'evaluation_validation/match_bootstrap.json').read_text())
display(pd.DataFrame([{'target': r['target'], **r['brier_gain']} for r in intervals if r['candidate']=='catboost__all']))'''),
    md('''## B2 — Is the apparent gain mostly recognition of goals?

The current result and rebuilt score are legitimate post-action observations, including an already scored goal. To avoid mistaking those easy states for good ordinary-action predictions, also evaluate after excluding current goals and own goals. The models are unchanged; this is a declared diagnostic subset, not a new training task.'''),
    code('''display(validation[validation.candidate.eq('catboost__all')][['target', 'subset', 'n', 'positives', 'brier_skill', 'log_loss', 'roc_auc']])'''),
    md('''## Part C — One frozen test assessment

The same fitted models are evaluated once on the last eight matches. Neither model settings nor the validation-selected pair are changed after this result. CatBoost's full-feature scoring model improves overall Brier by about **15.5%**, while the conceding model is about **0.3% worse** than the constant reference. The conceding paired Brier-gain interval crosses zero.

After current goals are excluded, scoring Brier skill is only about **1.7%** on test and was negative on validation. Ordinary-action scoring improvements are therefore not robustly established. This is a functioning pilot with mixed evidence, not proof of reliable player ratings.'''),
    code('''test = pd.read_csv(run / 'evaluation_test/metrics.csv')
display(test[test['subset'].eq('all')][columns])
display(test[test.candidate.eq('catboost__all')][['target', 'subset', 'brier_skill', 'log_loss', 'roc_auc']])
test_ci = json.loads((run / 'evaluation_test/match_bootstrap.json').read_text())
display(pd.DataFrame([{'target': r['target'], **r['brier_gain']} for r in test_ci if r['candidate']=='catboost__all']))
display(Image(filename=str(run / 'evaluation_test/figures/brier_comparison.png')))'''),
    md('''## Part D — From probabilities to action values

For the current actor's team, `offensive = score_after − score_before`, `defensive = concede_before − concede_after`, and `VAEP = offensive + defensive`. When the acting team changes, prior scoring/conceding probabilities exchange roles. These are observed post-action model differences, not causal player effects.

We follow the reference implementation's 10-second and post-goal resets, and fixed penalty/corner scoring priors (0.792453 and 0.046500). Those are external reference conventions, not NCAA estimates. A sensitivity column removes the fixed restart priors. Own-goal resets and period/segment exclusions are documented project extensions. A first state or unavailable predecessor is unpriced; filtered rows are never bridged.

Aerial/loose-ball duel representatives are withheld from individual credit. Other duel values are still provisional. No player ranking is produced.'''),
    code('''values = pd.read_csv(run / 'evaluation_validation/action_values_catboost__all.csv.gz', dtype={'game_id':str, 'action_id':str})
print('Validation price status:')
display(values.status.value_counts().rename('actions').to_frame())
priced = values[values.status.eq('priced')]
print('Largest arithmetic identity error:', (priced.vaep_value-priced.offensive_value-priced.defensive_value).abs().max())
print('Actions affected by fixed restart priors:', ((priced.vaep_value-priced.vaep_without_fixed_restart_priors).abs()>1e-12).sum())'''),
    md('''## D1 — High-value examples and ordinary actions

Validation examples were used to inspect plotting and conversion behavior. The gallery includes extreme positive/negative values and a fixed-seed random action. Large values are **review candidates**, not certified good plays: a small model can be confidently wrong.

Arrows use measured pass/carry endpoints. Instantaneous actions are point markers. Shots are shown at their start locations because our goal-center endpoint is schematic. Faint preceding actions supply context; opposing actions rotate into the focal team's frame. Pitch size is a 105×68 m reference, not a venue measurement. Clocks are period-relative. Event IDs allow review against source records.'''),
    code('''display(Image(filename=str(run / 'evaluation_validation/figures/action_gallery.png')))
display(Image(filename=str(run / 'evaluation_validation/figures/sequence_example.png')))'''),
    md('''## D2 — Frozen test examples

These illustrate the fixed model on later matches. They did not determine its settings. The timeline may show later observed actions as context, but those later actions were not inputs for the highlighted prediction.'''),
    code('''display(Image(filename=str(run / 'evaluation_test/figures/sequence_example.png')))
examples = pd.read_csv(run / 'evaluation_test/figures/gallery_events.csv')
display(examples[['category','game_id','source_event_id','type_name','offensive_value','defensive_value','vaep_value','endpoint_method','reset_reason']])'''),
    md('''## Takeaways and next experiment

- CatBoost and the comparison models train and produce aligned source-linked probabilities and values. CatBoost improves overall scoring Brier on this pilot.
- Conceding improvement does not hold on test. Non-goal scoring gains vary between validation and test. Calibration and conversion sensitivity need more evidence.
- The 40-match sample, only 24 training matches, overlapping labels, and filtered sequence gaps constrain what these results establish. Known full-window selection also differs from complete-match deployment.
- Keep this run frozen. Next, expand training coverage with a separately declared split, review high-value anomalies and duel attribution, and test calibration using validation data. Future test results must not be reused to select revisions.
- Add possession/strength or low-minutes player adjustment only as named later experiments. Do not claim VAEP already removes team, role or schedule effects.

## Reproduce

From the repository root, install `vaep/requirements-models.txt` into an isolated environment. Use a **new** run directory for a new experiment; saved runs are not overwritten.

```bash
python -m vaep.build_dataset
python -m vaep.validate_dataset
python -m unittest discover -s vaep/tests -v
python -m vaep.train --output vaep/outputs/NEW_RUN
python -m vaep.evaluate --experiment vaep/outputs/NEW_RUN
python -m vaep.value_actions --experiment vaep/outputs/NEW_RUN --candidate catboost__all
python -m vaep.plot_actions --experiment vaep/outputs/NEW_RUN
# Only after the validation choices are frozen:
python -m vaep.evaluate --experiment vaep/outputs/NEW_RUN --split test --unseal-test
python -m vaep.value_actions --experiment vaep/outputs/NEW_RUN --split test --candidate catboost__all
python -m vaep.plot_actions --experiment vaep/outputs/NEW_RUN --split test
VAEP_RUN=vaep/outputs/NEW_RUN python -m vaep.make_notebook --execute --in-process
```

`experiment.json` records versions, settings, input/source hashes, model rationale and validation choices. The evaluation directories contain metrics, calibration, match-level intervals, predictions, action values and figures. Do not compare pilot Brier numbers directly with professional-league paper numbers as if datasets and label conventions were identical.''')]
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    path=ROOT/'notebooks/01_vaep_baseline.ipynb'
    path.parent.mkdir(exist_ok=True)
    nbf.write(notebook,path)
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--in-process',action='store_true',help='Use IPython without a socket when local kernels are blocked')
    p.add_argument('--html',action='store_true',help='Export an offline-readable HTML copy')
    args=p.parse_args()
    path=build()
    if args.execute:
        notebook=nbf.read(path,as_version=4)
        if args.in_process:
            from IPython.core.interactiveshell import InteractiveShell
            from IPython.utils.capture import capture_output
            import os
            shell=InteractiveShell.instance()
            os.chdir(ROOT.parent)
            count=0
            for cell in notebook.cells:
                if cell.cell_type!='code':continue
                count+=1
                with capture_output() as captured:
                    result=shell.run_cell(cell.source,store_history=False)
                if result.error_before_exec or result.error_in_exec:
                    raise RuntimeError(f'Notebook cell {count} failed') from (result.error_before_exec or result.error_in_exec)
                cell.execution_count=count
                cell.outputs=[]
                if captured.stdout:cell.outputs.append(nbf.v4.new_output('stream',name='stdout',text=captured.stdout))
                if captured.stderr:cell.outputs.append(nbf.v4.new_output('stream',name='stderr',text=captured.stderr))
                for item in captured.outputs:
                    cell.outputs.append(nbf.v4.new_output('display_data',data=item.data,metadata=item.metadata))
            notebook.metadata['execution_method']='Sequential in-process IPython; Jupyter socket unavailable in execution environment'
        else:
            from nbclient import NotebookClient
            NotebookClient(notebook,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT.parent)}}).execute()
            notebook.metadata['execution_method']='Jupyter kernel via nbclient'
        nbf.write(notebook,path)
    if args.html:
        from nbconvert import HTMLExporter
        import sys
        # A system-site-packages venv may inherit nbconvert but not its data path.
        templates=Path(sys.base_prefix)/'share/jupyter/nbconvert/templates'
        exporter=HTMLExporter(template_name='classic',extra_template_basedirs=[str(templates)],extra_template_paths=[str(templates)])
        html,_=exporter.from_notebook_node(nbf.read(path,as_version=4))
        path.with_suffix('.html').write_text(html)
    print(path)
