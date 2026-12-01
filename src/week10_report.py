"""Presentation charts and reporting for the executed Week 10 evaluation."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.week7 import markdown, plot_ranking


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def april_bounded(table):
    return table.loc[(table.split == 'validation') & (table.population == 'bounded')]


def charts(out, april, robustness, stability, importance, validation, test):
    fig, ax = plt.subplots(figsize=(11, 2.7))
    ax.axis('off')
    ax.set_title('April 2026 model comparison · 11,913 bounded sales', loc='left', weight='bold')
    cells = [[r.model, f'{r.R2:.4f}', f'${r.MAE_USD:,.0f}', f'${r.RMSE_USD:,.0f}',
              f'{r.MAPE_pct:.2f}%', f'{r.MdAPE_pct:.2f}%', f'${r.bias_USD:,.0f}']
             for r in april.itertuples()]
    table = ax.table(cellText=cells, colLabels=['Model', 'R²', 'MAE', 'RMSE', 'MAPE', 'MdAPE', 'Mean bias'],
                     colWidths=[.25, .095, .12, .12, .105, .105, .13], cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#194e62' if row == 0 else ('#dceef1' if row == 2 else '#f2f4f5'))
        if row == 0:
            cell.get_text().set_color('white')
    save(fig, out/'final_model_comparison.png')

    samples = [(label, arrays['actual'][arrays['bounded']] / 1e6,
                arrays['predicted'][arrays['bounded']] / 1e6)
               for label, arrays in [('April validation', validation), ('May retrospective', test)]]
    price_limits = [min(min(y.min(), p.min()) for _, y, p in samples),
                    max(max(y.max(), p.max()) for _, y, p in samples)]
    residuals = np.concatenate([p - y for _, y, p in samples])
    bins = np.linspace(residuals.min(), residuals.max(), 75)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    fig2, residual_axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout='constrained')
    hexplots = []
    for axis, raxis, (label, actual, predicted) in zip(axes, residual_axes, samples):
        hexplots.append(axis.hexbin(actual, predicted, gridsize=37, bins='log', mincnt=1,
                                   extent=price_limits*2, cmap='viridis'))
        axis.plot(price_limits, price_limits, color='#a85600', linestyle='--', linewidth=1)
        axis.set(title=label, xlabel='Actual sale price ($M)', ylabel='Predicted sale price ($M)',
                 xlim=price_limits, ylim=price_limits)
        axis.set_aspect('equal', adjustable='box')
        raxis.hist(predicted - actual, bins=bins, color='#276e84')
        raxis.axvline(0, color='#a85600', linestyle='--')
        raxis.set(title=label, xlabel='Prediction minus actual ($M)')
    maximum = max(plot.get_array().max() for plot in hexplots)
    for plot in hexplots:
        plot.set_clim(1, maximum)
    fig.colorbar(hexplots[0], ax=axes, label='Sales per hexagon (log scale)')
    residual_axes[0].set_ylabel('Sales')
    fig.suptitle('Selected model · actual vs. predicted · bounded sales')
    fig2.suptitle('Selected model · signed residuals · bounded sales')
    save(fig, out/'actual_vs_predicted.png')
    save(fig2, out/'residual_distribution.png')

    bounded = robustness.loc[robustness.population == 'bounded']
    periods = {'validation': 'April validation', 'test': 'May retrospective'}
    bands = bounded.loc[bounded.dimension == 'price_band']
    order = ['Lower-priced', 'Mid-range', 'Upper-mid-range', 'Luxury']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for axis, metric, units in zip(axes, ['MAE_USD', 'MdAPE_pct'], ['MAE ($)', 'MdAPE (%)']):
        data = bands.pivot(index='group', columns='split', values=metric).reindex(order)
        data.rename(columns=periods).plot(ax=axis, marker='o', color=['#ad6425', '#276e84'])
        axis.set(xlabel='', ylabel=units)
        axis.ticklabel_format(axis='y', style='plain')
    fig.suptitle('Selected model · performance by actual sale-price band · bounded sales')
    save(fig, out/'price_band_performance.png')

    counties = bounded.loc[bounded.dimension == 'CountyOrParish']
    data = counties.pivot(index='group', columns='split', values='MdAPE_pct').sort_values('validation')
    fig, ax = plt.subplots(figsize=(9, 8), layout='constrained')
    data.rename(columns=periods).plot.barh(ax=ax, color=['#ad6425', '#276e84'])
    ax.set(title='County error · bounded groups with at least 50 sales', xlabel='MdAPE (%)', ylabel='')
    save(fig, out/'geographic_performance.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    ordered = stability.sort_values('seed')
    for axis, metric, units in zip(axes, ['MAE_USD', 'MdAPE_pct'], ['MAE ($)', 'MdAPE (%)']):
        ordered.pivot(index='seed', columns='model', values=metric).plot(ax=axis, marker='o')
        axis.set(xlabel='Training seed', ylabel=units, xticks=sorted(stability.seed.unique()))
        axis.ticklabel_format(axis='y', style='plain', useOffset=False)
    fig.suptitle('April validation · fixed settings and chronological rows')
    save(fig, out/'model_stability.png')
    plot_ranking(importance, out/'feature_importance.png',
                 'Selected model · April permutation feature importance')


def deliver(root, comparison, may, robustness, stability, summary, importance, tail, quality,
            selected, validation_prediction, test_prediction, example_price):
    out = root/'outputs/week10'
    figures = out/'figures'
    figures.mkdir(exist_ok=True)
    april = april_bounded(comparison)
    charts(figures, april, robustness, stability, importance, validation_prediction, test_prediction)
    core = ['model', 'n', 'R2', 'MAE_USD', 'RMSE_USD', 'MAPE_pct', 'MdAPE_pct', 'bias_USD']
    chosen = april.loc[april.model == selected].iloc[0]
    may_bounded = may.loc[may.population == 'bounded'].iloc[0]
    configuration = json.loads((root/'outputs/week09/search_configuration.json').read_text(encoding='utf-8'))
    tuned = configuration['best_parameters'].get(selected, {}).get('tuned', {})
    segments = april_bounded(robustness)
    segment_summary = []
    dimensions = ['price_band', 'CountyOrParish', 'SchoolDistrictElementary',
                  'SchoolDistrictSecondary', 'SchoolDistrictUnified', 'property_age_years',
                  'living_area_sqft', 'lot_size_sqft']
    for dimension in dimensions:
        groups = segments.loc[(segments.dimension == dimension) & (segments.group != 'nan')]
        if not groups.empty:
            best = groups.loc[groups.MdAPE_pct.idxmin()]
            worst = groups.loc[groups.MdAPE_pct.idxmax()]
            largest = groups.loc[groups.MAE_USD.idxmax()]
            segment_summary.append(dict(dimension=dimension, lowest_MdAPE_group=best.group,
                lowest_MdAPE_pct=best.MdAPE_pct, highest_MdAPE_group=worst.group,
                highest_MdAPE_pct=worst.MdAPE_pct, largest_MAE_group=largest.group,
                largest_MAE_USD=largest.MAE_USD, largest_MAE_group_bias_USD=largest.bias_USD))
    county = robustness.loc[(robustness.population == 'bounded') & (robustness.dimension == 'CountyOrParish')]
    common = county.pivot(index='group', columns='split', values='MdAPE_pct').dropna()
    poor = common.loc[(common.validation >= common.validation.quantile(.75)) &
                      (common.test >= common.test.quantile(.75))].index.tolist()
    rank_summary = stability.pivot(index='model', columns='seed', values='balanced_rank').reset_index()
    cleaning = pd.DataFrame(list(quality['cleaning'].items()), columns=['Stage', 'Rows retained'])
    lines = [
        '# Week 10 final model selection and robustness',
        '',
        '## Executive summary',
        '',
        f'**{selected}** is the final project model. On 11,913 bounded April sales it achieved '
        f'R² {chosen.R2:.6f}, MAE ${chosen.MAE_USD:,.2f} and MdAPE {chosen.MdAPE_pct:.4f}%. '
        f'Frozen May retrospective results were R² {may_bounded.R2:.6f}, MAE '
        f'${may_bounded.MAE_USD:,.2f} and MdAPE {may_bounded.MdAPE_pct:.4f}%.',
        '',
        '## Project objective',
        '',
        'Estimate California single-family residential sale prices from property and location '
        'attributes, and evaluate the model’s limitations before the final internship presentation.',
        '',
        '## Data and evaluation methodology',
        '',
        'The existing cleaner processes 124,404 CRMLS source records into 61,698 single-family sales. '
        'Train on December 2025–March 2026, validate on April 2026, and report May 2026 after freezing '
        'selection. The bounded population uses original training-derived $179,265–$9,150,000 '
        'inclusive actual-price cutoffs. All-cleaned scores use every cleaned row. '
        'Mean bias equals predicted minus actual. Negative values represent underprediction.',
        '',
        '## Models compared and final selection',
        '',
        'The Week 7 Random Forest remained the strongest prior forest. HistGradientBoosting was the '
        'Week 9 balanced recommendation and LightGBM was the stronger alternative on April R² and RMSE. '
        'XGBoost trailed the selected booster in bounded April MAE, RMSE and MdAPE. '
        'All three finalists share the same 15 raw and engineered predictors. The forest and LightGBM '
        'use capped grouped one-hot encoding, while HistGradientBoosting uses native splits on capped '
        'ordinal categories. Each pipeline was fitted independently on the original training rows.',
        '',
        'Reapplied the Week 9 rule on bounded April. Eligibility requires at least 1% relative MAE '
        'and MdAPE gains, at most 1% degradation in RMSE and P90 absolute error, and lower MAE in '
        'at least two price bands and half of reported counties. LightGBM slightly leads on MAE '
        'and leads on RMSE but raises MdAPE. The forest has the fastest measured batch predictions. '
        'The selected model balances typical, average and large errors. Seed 42 and the original '
        'Week 9 hyperparameters were frozen before May prediction. The seed refits are diagnostic.',
        '',
        'Frozen tuned settings: ' + ', '.join(f'`{name}={value}`' for name, value in tuned.items()) + '. '
        'The full parameter dictionary and artifact hash are in `selection_before_may.json`.',
        '',
        '## Detailed evaluation',
        '',
        '### April bounded validation',
        '',
        markdown(april[core].round(6)),
        '',
        '### April all-cleaned validation',
        '',
        markdown(comparison.loc[(comparison.split == 'validation') &
                                (comparison.population == 'all_cleaned'), core].round(6)),
        '',
        '### May retrospective · selected model only',
        '',
        markdown(may[['population', *core]].round(6)),
        '',
        '### Complexity and prediction runtime',
        '',
        'Median of three warm pipeline predictions on 12,024 April input rows. Times include '
        'imputation and encoding. Boundary lookup and external I/O are outside this benchmark. '
        'Artifact sizes reflect the original serialization settings.',
        '',
        markdown(april[['model', 'tree_count', 'node_count', 'serialized_bytes',
                        'april_batch_median_seconds']].round(6)),
        '',
        '## Robustness findings',
        '',
        'Subgroup metrics require 50 sales in each period and population. The detailed CSV covers '
        'April and May, both populations, all three district levels, signed bias and missing groups '
        'where eligible. Property age is based on valuation year 2026. Zero lot sizes are grouped '
        'with missing lot sizes for diagnostics. The following extrema are descriptive April results.',
        '',
        markdown(pd.DataFrame(segment_summary).round(2)),
        '',
        'Counties in the highest MdAPE quartile in both April and May among groups with sufficient '
        'sales in both: ' + (', '.join(poor) if poor else 'none') + '.',
        '',
        'Unusually expensive homes are difficult to predict. The full price tails dominate '
        'squared error. These are observed transactions in the archived snapshot and their '
        'extreme prices merit source validation before any further conclusions.',
        '',
        markdown(pd.DataFrame(tail).round(4)),
        '',
        '### Seed stability and feature importance',
        '',
        'Both boosters use frozen hyperparameters and identical training and April rows for seeds '
        '42, 77 and 123. Seed 42 uses the original fitted artifact and the other runs refit the '
        'entire pipeline. The saved forest is held fixed as a reference at each seed because '
        'its archived training runtime was about 11 minutes per fit. Forest seed variability '
        'was not measured. The rank below averages within-seed ranks for MAE, RMSE and MdAPE. '
        'This diagnostic rank differs from the advancement rule above. Standard deviations measure '
        'seed sensitivity on a fixed month. Out-of-time generalization requires separate later data.',
        '',
        markdown(rank_summary),
        '',
        markdown(summary[['model', 'R2_mean', 'R2_std', 'MAE_USD_mean', 'MAE_USD_std',
                          'RMSE_USD_mean', 'RMSE_USD_std', 'MdAPE_pct_mean', 'MdAPE_pct_std']].round(6)),
        '',
        'Feature importance uses three seeded within-April shuffles per input and reports the '
        'resulting reduction in R². Redundant geographic or property features can share importance.',
        '',
        markdown(importance.reset_index()[['feature', 'R2_drop', 'shuffle_sd']].head(5).round(6)),
        '',
        '## Leakage and data-quality audit',
        '',
        'The explicit predictors exclude sale price, close date, asking prices, days on market, '
        'parcel IDs and settlement fields. Coordinates, size, rooms, year, ZIP and county are '
        'available as property inputs in principle. District IDs are determined from local '
        '2024–25 boundaries using coordinates only. The snapshot includes a March 2026 service '
        'revision, so exact historical availability and revisions remain unverified. '
        'The CRMLS closed-sale export may contain post-listing corrections to otherwise intrinsic '
        'attributes. Prospective snapshots are needed to measure this risk.',
        '',
        'Every seed refit learns imputation, category grouping and scaling on bounded '
        'December–March data. Fixed geographic and property transformations are applied '
        'identically in evaluation and inference. A raw April input gave the same prediction '
        'through the saved pipeline and the scoring path. Source missing values and district '
        'coverage are in the audit JSON. The cleaner removes invalid prices, date ordering '
        'issues, invalid property values and duplicate transactions.',
        '',
        markdown(cleaning),
        '',
        f'Normalized address and ZIP matches between training and April: '
        f'{quality["repeat_address_zip_across_splits"]["validation"]}. Training and May: '
        f'{quality["repeat_address_zip_across_splits"]["test"]}. The extract lacks parcel IDs. '
        'Address and ZIP are used together only for this aggregate audit and can flag recurring '
        'properties or address collisions. The frozen population retains the original cleaner’s '
        'listing-level deduplication and data-quality rules. The remaining same-address, same-day '
        'records can reflect multiple listings or conflicts and require source review.',
        '',
        markdown(pd.DataFrame.from_dict(quality['same_day_address_zip_audit'], orient='index')
                 .rename_axis('split').reset_index()),
        '',
        '## Prediction pipeline',
        '',
        'Load the trusted local final artifact and the matching district boundary file. The CLI '
        'accepts an object or batch of single-family property attributes and returns USD. '
        'Omitted or null fields use the fitted missing-value rules. Provide coordinates together, '
        'use a five-digit ZIP string, and provide at least one attribute. District IDs are '
        'computed locally. The example input represents a hypothetical property.',
        '',
        '```powershell',
        '.venv/Scripts/python.exe scripts/predict_sale_price.py docs/week10_example_property.json',
        '```',
        '',
        f'Example prediction: **${example_price:,.2f}**.',
        '',
        '## Limitations and conclusions',
        '',
        'April informed earlier experiments and May was already examined in earlier weeks. '
        'May is a retrospective test period. A later independent dataset is required for an '
        'unbiased final estimate. Target-derived eligibility describes a retrospective segment '
        'and cannot be applied to an unsold property. The model is an internship research AVM, '
        'with no valuation intervals or coverage outside the studied market.',
        '',
        '## Recommendations for Weeks 11–12',
        '',
        '- Week 11: Obtain and lock a later untouched CRMLS extract, audit extreme prices and '
        'evaluate the frozen pipeline by date, price and county with repeat-sale sensitivity.',
        '- Week 12: Prepare the final presentation for the December 17 internship close. '
        'Show bounded and all-cleaned results separately, document inference and coverage, '
        'and include an independent estimate if the later data is available.',
        '',
        'Presentation figures and aggregate CSVs are under `outputs/week10/`.',
        '',
    ]
    (root/'docs/WEEK10_RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
