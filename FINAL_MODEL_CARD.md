# California single-family sale price model

**Internal research and stakeholder demonstration · December 2026**

The selected HistGradientBoosting regressor estimates one closing price in nominal US dollars per property. It supports research into off-market valuation of California single-family homes represented by the CRMLS sample. Do not use it for appraisals, automated lending, insurance, taxation or individual financial decisions.

## Inputs and transformations

| Input | Unit and validation |
|---|---|
| LivingArea, LotSizeSquareFeet | Square feet. Positive living area, nonnegative lot size. |
| BedroomsTotal, BathroomsTotalInteger | Nonnegative integer counts. |
| YearBuilt | Whole year from 1600 to 2026. |
| Latitude, Longitude | Decimal degrees together or both absent. Accepted ranges 32 to 43 and −125 to −113. Coordinates alone do not prove coverage. |
| PostalCode, CountyOrParish | Five-digit ZIP string and county name. Keep them consistent with coordinates. |

The app requires area and ZIP. The underlying API permits missing fields with at least one supplied attribute. Avoid sparse records. The fitted pipeline imputes numeric medians with missingness indicators, scales numeric inputs and applies most-frequent imputation and capped ordinal encoding to categories. Unknown categories can map to missing. District IDs come from a hash-checked 2024–25 boundary snapshot. Three coordinate transforms and three district fields extend nine raw fields to 15. Age, area per bedroom and bedroom/bathroom ratio were tested and excluded from the final feature set.

ClosePrice is the target. Closing date, list prices, market duration, contract fields and post-sale information are excluded from the model inputs. See src/avm.py, src/features.py and src/prediction.py.

## Development and evaluation

Use cleaned Residential / SingleFamilyResidence sales. December 2025–March 2026 supplied training data. Fold-specific price trimming and chronological tuning preceded April comparisons. The final rule considered typical, average and large errors and consistency across groups. LightGBM improved some metrics but worsened median percentage error relative to the forest. The chosen pipeline uses seed 42 and the frozen 2026 valuation year.

May 2026 had been examined in prior work. It is a retrospective assessment. The bounded evaluation retains sales inside the training target’s 0.5th and 99.5th percentiles. The all-cleaned evaluation includes both price tails. An unsold home cannot be assigned to this segment using its unknown sale price.

## Limits and controls

Extreme values materially affect dollar errors and R². Predictions are point estimates without calibrated intervals. Coverage is limited by geography, sample dates and the retrospective district vintage. Check repeated properties, data revisions, subgroup errors, drift and boundary availability on later independent data. District membership does not establish school quality or causality.

Only load trusted artifacts. Keep licensed data, predictions, serialized models and results in authorized storage. Consult README.md for the CLI, demo and recipient checks. The original docs/MODEL_CARD.md in the internal workspace covers the baseline only.
