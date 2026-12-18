# IDX Exchange — CRMLS / Trestle field glossary (Week 1)

Basis: user-provided *California Property Close Price Prediction Task Prompt & 12-Week Intern Game Plan*, *Trestle Property MetaData*, *Real Estate Data Analyst Primer*, and *AVM Data Science Best Practices*. Field presence must be checked against the real downloaded CRMLSSold files.

| Field | Meaning | Role |
|---|---|---|
| `PropertyType` | MLS main property category | Restrict to `Residential` |
| `PropertySubType` | More specific property class | Restrict to `SingleFamilyResidence` |
| `ClosePrice` | Actual sale price at closing | **Prediction target only** |
| `CloseDate` | Recorded closing date | Chronological splitting only; NOT a feature |
| `LivingArea` | Interior living area | Potential numeric predictor |
| `BedroomsTotal` | Bedroom count | Potential numeric predictor |
| `BathroomsTotalInteger` | Integer bathroom count | Potential numeric predictor |
| `LotSizeSquareFeet` | Lot area in square feet | Potential numeric predictor, if present |
| `YearBuilt` | Construction year | Potential numeric predictor; check missing/validity |
| `Latitude`, `Longitude` | Geographic coordinates | Potential numeric predictors |
| `PostalCode`, `CountyOrParish` | Location categories | Potential categorical predictors |
| `ListingKey` | MLS record's unique listing identifier | Transaction deduplication; NOT a predictor |
| `ParcelNumber` | Parcel identifier | Potential deduplication; NOT a predictor |
| `ListingContractDate` | When listing agreement began | Consistency check only |
| `ListPrice`, `OriginalListPrice` | Asking prices for sale/listing | **NEVER predictors**: would leak pricing/process information and may be absent off-market |
| `DaysOnMarket`, `CumulativeDaysOnMarket` | How long listing stayed active | **NEVER predictors** for off-market valuations |
| `PurchaseContractDate`, settlement fields | Known through transaction process | **NEVER predictors** |

**Interpretation:** This project should value homes even if they are NOT currently listed. The strongest legal inputs are stable characteristics of the property and its location. Do not assume a seemingly predictive post-listing or post-sale field can be used as a predictor.

**Data provenance:** CRMLS (California Regional Multiple Listing Service) sold property records. The original files remain on the authorized server; record downloaded file names and snapshot date locally and avoid republishing licensed rows.

The final pipeline joins district identifiers using the authorized boundary snapshot. See ../FINAL_MODEL_CARD.md for input units and exclusions.
