"""Write the Week 9 report from the executed experiment tables."""
from src.week7 import markdown


def write_report(root, comparison, bands, geography, searches, assessment, metadata):
    decision = metadata['decision']
    reference = 'Week 7 Random Forest'
    best = decision['best_booster']
    recommended = decision['recommended']
    fits = len(searches)
    models = list(metadata['best_parameters'])
    columns = ['model', 'n', 'R2', 'MAE_USD', 'RMSE_USD', 'MAPE_pct', 'MdAPE_pct',
               'bias_USD', 'P90_absolute_error_USD', 'P95_absolute_error_USD', 'over_25_pct_error_pct']
    april = comparison.loc[comparison.split == 'validation']
    bounded = april.loc[april.population == 'bounded'].set_index('model')
    winner, baseline = bounded.loc[best], bounded.loc[reference]
    d_mae = -100 * winner.delta_vs_rf_MAE_USD / baseline.MAE_USD
    d_mdape = -100 * winner.delta_vs_rf_MdAPE_pct / baseline.MdAPE_pct
    d_rmse = -100 * winner.delta_vs_rf_RMSE_USD / baseline.RMSE_USD
    d_p90 = -100 * winner.delta_vs_rf_P90_absolute_error_USD / baseline.P90_absolute_error_USD
    d_p95 = -100 * winner.delta_vs_rf_P95_absolute_error_USD / baseline.P95_absolute_error_USD
    all_cleaned = april.loc[april.population == 'all_cleaned'].set_index('model')
    full = all_cleaned.loc[best]
    outside_share = 100 * (1 - (winner.n * winner.RMSE_USD**2) / (full.n * full.RMSE_USD**2))
    train = comparison.loc[(comparison.split == 'train') & (comparison.population == 'bounded')].set_index('model')
    gaps = bounded[['n', 'MAE_USD', 'MdAPE_pct', 'R2']].join(
        train[['n', 'MAE_USD', 'MdAPE_pct', 'R2']], lsuffix='_April', rsuffix='_train')
    gaps['MAE_gap_USD'] = gaps.MAE_USD_April - gaps.MAE_USD_train
    gaps['R2_gap'] = gaps.R2_April - gaps.R2_train
    stability = assessment.set_index('model').loc[best]

    lines = [
        '# Week 9 advanced regression and chronological tuning',
        '',
        '## Objective and repository audit',
        '',
        'Determine whether gradient boosting improves on the strongest existing Random Forest '
        'enough to advance a candidate to Week 10.',
        '',
        'Weeks 5 and 6 fitted Linear Regression, Decision Tree and Random Forest configurations. '
        'Week 6 selected the engineered-district forest. Week 7 selected the forest without the original '
        'property-transformation group. Week 8 evaluated saved pipelines and selected that forest on '
        'balanced April measures. The Week 7 and Week 8 '
        'verifiers passed before this experiment. Week 9 reproduced the Week 8 forest results '
        'on both train and April populations and hash-checked the archived files.',
        '',
        '## Experimental methodology',
        '',
        'The existing cleaner retained 61,698 single-family transactions from 124,404 source records. '
        'December 2025–March 2026 supplied training and April 2026 supplied the candidate comparison. '
        'The models share the saved forest’s 15 predictors, including geographic interactions, '
        'county, ZIP, and elementary, secondary and unified school district IDs from the same '
        'local district snapshot. The forest used its original fitted pipeline. Challengers used '
        'median imputation, missing indicators and numeric scaling. Categorical preprocessing '
        'imputes missing labels and groups rare categories. HistGradientBoosting uses capped ordinal '
        'codes with native categorical splits and treats unseen labels as missing. XGBoost and '
        'LightGBM use grouped one-hot features with zeros for unseen labels. Each preprocessor '
        'was fit independently on its corresponding training rows.',
        '',
        'Final training used 37,277 bounded sales. Primary April metrics use 11,913 sales within '
        'the same inclusive training-derived $179,265–$9,150,000 range. The full 12,024 cleaned '
        'April transactions form a separate tail sensitivity comparison. Bounds use the 0.5th '
        'and 99.5th percentiles. Each search fold derives its own bounds from the earlier months '
        'and applies them to both sides of the fold. January, February and March are each predicted '
        'by a model trained on all preceding months. April determines the cross-family recommendation '
        'after tuning and refitting. Week 9 made zero May predictions.',
        '',
        '## Models and hyperparameter search',
        '',
        f'Evaluated the saved {reference} alongside {", ".join(models)}. '
        f'Each booster used {metadata["trials_per_family"]} seeded combinations sampled without '
        f'replacement, three rolling folds, and a two-thread limit ({fits} total search fits). '
        'Equal-month mean validation MAE selected each family’s configuration. Mean MdAPE and '
        'trial number broke ties. All searches used squared-error training objectives, '
        'fixed iteration counts and seed 42.',
        '',
        'The saved forest uses 60 trees, unrestricted depth, a minimum leaf size of 1, '
        'all encoded features available at each split, and seed 42.',
        '',
        'Observed software versions: ' + ', '.join(
            f'{name} {version}' for name, version in metadata['packages'].items()) + '.',
        '',
    ]
    for name, error in metadata['unavailable'].items():
        lines.append(f'- {name} could not be imported: {error}')
    for name in models:
        params = metadata['best_parameters'][name]['tuned']
        selected = searches.loc[(searches.model == name) & searches.selected].iloc[0]
        lines += [
            f'### {name}',
            '',
            'Sampled values: ' + ', '.join(f'`{key}={values}`' for key, values in metadata['ranges'][name].items()) + '.',
            '',
            'Selected: ' + ', '.join(f'`{key}={value}`' for key, value in params.items()) + '.',
            '',
            f'Winning rolling mean MAE was ${selected.cv_mean_MAE_USD:,.0f} and mean MdAPE '
            f'was {selected.cv_mean_MdAPE_pct:.2f}%.',
            '',
        ]
    lines += [
        '## Actual April validation metrics',
        '',
        'Signed bias is prediction minus actual. Percentage errors and the share of errors above '
        '25% are expressed in percent. P90 and P95 are percentiles of absolute dollar error.',
        '',
        '### Bounded sales',
        '',
        markdown(april.loc[april.population == 'bounded', columns].round(4)),
        '',
        '### All cleaned sales',
        '',
        markdown(april.loc[april.population == 'all_cleaned', columns].round(4)),
        '',
        '## Comparison against Random Forest',
        '',
        'Deltas below are challenger minus forest on the same bounded rows. Negative deltas '
        'indicate lower error, while positive R² deltas indicate higher explained variance.',
        '',
        markdown(bounded.reset_index()[['model', *[f'delta_vs_rf_{key}' for key in
                 ['R2', 'MAE_USD', 'RMSE_USD', 'MAPE_pct', 'MdAPE_pct', 'bias_USD',
                  'P90_absolute_error_USD', 'P95_absolute_error_USD']]]].round(4)),
        '',
        f'For the leading booster, {best}, relative error reductions were {d_mae:+.2f}% for MAE, '
        f'{d_mdape:+.2f}% for MdAPE, {d_rmse:+.2f}% for RMSE, {d_p90:+.2f}% at P90 and '
        f'{d_p95:+.2f}% at P95. On all-cleaned April, its MAE difference was '
        f'${full.delta_vs_rf_MAE_USD:+,.0f}, its MdAPE difference was '
        f'{full.delta_vs_rf_MdAPE_pct:+.2f} percentage points and its RMSE difference was '
        f'${full.delta_vs_rf_RMSE_USD:+,.0f}. The {int(full.n - winner.n)} April sales outside '
        f'the price bounds accounted for {outside_share:.2f}% of this booster’s all-cleaned squared error.',
        '',
        '## Key findings',
        '',
        f'On bounded April, {bounded.MAE_USD.idxmin()} had the lowest MAE, '
        f'{bounded.MdAPE_pct.idxmin()} had the lowest MdAPE, and {bounded.R2.idxmax()} '
        f'had the highest R². {best} lowered MAE in {int(stability.price_bands_MAE_wins)} of '
        f'{int(stability.price_bands_reported)} price bands and '
        f'{int(stability.county_groups_MAE_wins)} of {int(stability.county_groups_reported)} '
        f'counties with at least 50 sales. Its training-to-April MAE gap was '
        f'${gaps.loc[best, "MAE_gap_USD"]:,.0f}, compared with '
        f'${gaps.loc[reference, "MAE_gap_USD"]:,.0f} for the forest.',
        '',
        '### Price-band and geographic stability',
        '',
        'Week 8 training price cutoffs were $610,000, $872,650 and $2,250,000. '
        'Deltas below use bounded April. The geographic CSV also reports school district '
        'levels and missing groups with at least 50 sales. Groups overlap across geography levels.',
        '',
        markdown(bands.loc[(bands.split == 'validation') & (bands.population == 'bounded')]
                 .pivot(index='price_band', columns='model', values='delta_vs_rf_MAE_USD')
                 .drop(columns=reference).round(0).reset_index()),
        '',
        markdown(geography.loc[(geography.geography == 'CountyOrParish') &
                               (geography.population == 'bounded')]
                 .pivot(index='region', columns='model', values='delta_vs_rf_MAE_USD')
                 .drop(columns=reference).round(0).reset_index()),
        '',
        '### Generalization and runtime',
        '',
        'April minus training MAE and R² show the size of each in-sample-to-future gap. '
        'These gaps combine model optimism and month-to-month differences in the properties sold.',
        '',
        markdown(gaps.round(4).reset_index()),
        '',
        'Final fit seconds include pipeline preprocessing. Prediction times cover all 12,024 '
        'April rows, including preprocessing. The forest was loaded, so its fit time is unavailable. '
        'Artifact size is the local on-disk size, with prior and current compression settings potentially different.',
        '',
        markdown(bounded.reset_index()[['model', 'fit_seconds', 'prediction_seconds_all_rows']]
                 .assign(artifact_MiB=lambda table: table.model.map(
                     {name: info['bytes'] / 2**20 for name, info in metadata['artifacts'].items()}))
                 .round(3).fillna('—')),
        '',
        '## Recommendation for Week 10',
        '',
        'The advancement rule requires at least 1% relative improvement in both MAE and MdAPE, '
        'at most 1% degradation in RMSE and P90 absolute error, and lower MAE in at least two '
        'price bands and half of reported counties. Eligible models rank by equal mean ranks of '
        'MAE, MdAPE and RMSE. April prediction time breaks rank ties. Requiring practical gains '
        'accounts for added tuning, operational and dependency complexity.',
        '',
        markdown(assessment[['model', 'price_bands_MAE_wins', 'price_bands_reported',
                             'county_groups_MAE_wins', 'county_groups_reported',
                             'passes_accuracy_gate', 'passes_stability_gate',
                             'balanced_rank']].round(3)),
        '',
        f'**Week 10 recommendation: {recommended}.** Leading booster: **{best}**. '
        + ('The booster met the bounded-April advancement rule. Advance it as a challenger '
           'to the saved forest for the Week 10 evaluation.' if recommended != reference else
           'The evaluated boosters did not clear the advancement rule. Keep the saved forest '
           'as the Week 10 recommendation and use the leading booster for comparison.')
        + ' The official final model remains unchanged.',
        '',
        '## Limitations',
        '',
        '- April has been used in prior model development. May has also been inspected in earlier '
        'weeks. Treat Week 10’s May results as retrospective and use a newer untouched month if available.',
        '- Target-based price bounds describe a retrospective subgroup and cannot be applied to '
        'an unsold property. A small number of extreme transactions can dominate all-cleaned RMSE and R².',
        '- The short training history, fixed search budget, categorical encoding and observed county '
        'coverage limit extrapolation. No statistical significance or cross-market transfer is established.',
        '',
        'Regenerate with `.venv/Scripts/python.exe scripts/run_week9.py` and verify with '
        '`.venv/Scripts/python.exe scripts/verify_week9.py`. Aggregate CSVs, PNGs, '
        'configuration and private fitted pipelines are under `outputs/week09/`.',
        '',
    ]
    optional = [f'{name}=={metadata["packages"][name]}' for name in ('xgboost', 'lightgbm')
                if name in metadata['packages']]
    if optional:
        command = '.venv/Scripts/python.exe -m pip install --only-binary=:all: ' + ' '.join(optional)
        lines += [f'To reproduce the optional packages in another project environment, run `{command}`.', '']
    (root/'docs/WEEK9_RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
