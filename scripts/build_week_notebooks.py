"""Generate readable Week 5/6 notebooks; execution is a separate explicit step."""
from pathlib import Path
import nbformat as n
ROOT=Path(__file__).resolve().parents[1]
setup="""from pathlib import Path
import sys
ROOT = Path.cwd().resolve()
if ROOT.name == 'notebooks': ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import display, Image
from src import experiments
OUT = ROOT / 'outputs'
"""
def write(name,cells):
    nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    n.write(nb,ROOT/'notebooks'/name)
md=n.v4.new_markdown_cell; code=n.v4.new_code_cell
write('04_model_comparison.ipynb',[
 md('# Week 5 — Decision Tree and Random Forest comparison\nSame intrinsic predictors, cleaning, training-only preprocessing and target bounds as Weeks 1–4. December–March trains; April selects by maximum R². May was already inspected for the original baseline and is not a pristine holdout.'),
 md('## 1. Protocol and implementation\nThree candidates per tree family keep computation modest. The first is a near-default starting point with a 60-tree forest; alternatives regularize depth/leaves and vary feature subsampling. Random seed 42; forest uses two workers. See reusable code below.'),code(setup+"import inspect\ndisplay(pd.DataFrame([(name, params) for name, grid in experiments.GRIDS.items() for params in grid], columns=['model', 'parameters']))\nprint(inspect.getsource(experiments.fit_candidates))"),
 md('## 2. Train, tune on April, freeze, then evaluate May\nAll imputers, category grouping, scaling and model fitting see training only. Highest April R² selects each family and the overall winner; ties retain grid order. No April refit before May. Re-running reproduces this fixed experiment, not a new untouched test.'),
 code("comparison, may = experiments.run_week5(ROOT)\ndisplay(comparison)\nprint('Frozen winner May:', may)"),
 md('## 3. Tuning evidence and baseline reproduction\nCompare train/April gaps as well as R² and percentage/dollar errors. The runner checks recomputed baseline validation against historical tolerances without overwriting baseline artifacts.'),
 code("display(pd.read_csv(OUT / 'week05_tuning.csv'))\nprint((OUT / 'week05_selection.json').read_text())"),
 md('## 4. Model comparisons and error diagnostics\nBar charts compare train and April. Scatter and signed percentage error charts describe only the selected frozen model on bounded May. Importance is training impurity reduction, biased toward flexible/high-cardinality variables, not causal evidence.'),
 code("for path in sorted((OUT / 'figures').glob('week05_*.png')):\n    print(path.name)\n    display(Image(filename=str(path)))"),
 md('## 5. Findings and limitations\nOpen `docs/WEEK05_FINDINGS.md` for verified values and the meeting guide. Bounded metrics exclude unknown-at-prediction target tails; all-cleaned May sensitivity is mandatory. One April selection month gives no confidence interval or proof of future stability. All proprietary data and fitted artifacts stay local.')])
write('week06_feature_engineering.ipynb',[
 md('# Week 6 — Property features and school districts\nPaired ablation: original, engineered without districts, engineered plus districts, for all three model families. Freeze Week 5 hyperparameters to isolate feature changes. April R² selects; May does not select features.'),
 md('## 1. Feature definitions and prediction-time availability\nPropertyAge = explicit valuation year 2026 minus YearBuilt (1600–2026); no CloseDate input. BedBathRatio = beds / positive baths; LivingAreaPerBedroom = positive area / positive beds. Log features use log1p with valid area/lot values. Zero denominators, invalid construction years and nonfinite inputs become missing for training-fitted imputation. Geographic interaction and squares center coordinates on fixed (37, -120), with no target-derived location aggregates. Original raw attributes are retained unchanged for comparability. Snapshot attributes may have been revised after listing; historical availability cannot be fully proven.'),
 code(setup+"from src import features\nimport inspect\nprint(inspect.getsource(features.engineer))"),
 md('## 2. Official school geography and cardinality audit\nPublic 2024–25 district polygons are downloaded separately; property coordinates never leave this computer. Native EPSG:3857 is recorded; download and point join use EPSG:4326. Elementary, secondary and unified IDs stay in separate columns. Multiple distinct IDs at the same level produce missing, not duplicate sales. Outside coverage/invalid points remain unmatched. No nearest-district invention. Only IDs enter the model, not demographic/enrollment fields. This is retrospective geography, not a verified historical boundary snapshot available before training.'),
 code("print((ROOT / 'data/external/school_districts/provenance.json').read_text())"),
 md('## 3. Run paired feature experiments\nOriginal rows reproduce Week 5 results. The six new feature-set fits use fixed per-family Week 5 winners and training-only preprocessing. Predictor counts distinguish input columns from transformed columns. Unknown districts stay missing through an explicit unknown category; they are never assigned a real district.'),
 code("comparison, may = experiments.run_week6(ROOT)\ndisplay(comparison)\nprint('Frozen Week 6 winner May:',may)"),
 md('## 4. District coverage and paired improvement\nSchool contribution is the same family with districts minus engineered without districts, on identical April rows. Validation deltas are descriptive, not causal or statistically proven.'),
 code("print((OUT / 'week06_spatial_audit.json').read_text())\ndisplay(pd.read_csv(OUT / 'week06_district_ablation.csv'))"),
 md('## 5. Visual evidence\nTrain/April charts reveal overfitting; importance plots describe the engineered tree fits. May scatter/error plots describe the single selected frozen winner.'),
 code("for path in sorted((OUT / 'figures').glob('week06_*.png')):\n    print(path.name)\n    display(Image(filename=str(path)))"),
 md('## 6. Findings and limitations\nSee `docs/WEEK06_FINDINGS.md` and `docs/WEEKS_05_06_PRESENTATION_GUIDE.md`. Boundaries are 2024–25, transactions 2025–26, service edited in March 2026 and retrieved retrospectively. District membership may have changed; verify archival vintages before production or strict historical backtests. No school quality or causal effect is inferred. May was previously inspected; use newer unseen months for fresh confirmation.')])
