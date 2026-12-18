"""Local California single-family valuation demonstration."""
from pathlib import Path
import json
import os
import streamlit as st
from src.prediction import SalePricePredictor

ROOT = Path(__file__).resolve().parent
PRIVATE = Path(os.environ.get("IDX_ARTIFACT_ROOT") or ROOT)
MODEL = PRIVATE / "outputs/week10/final_pipeline.pkl"
MAP = PRIVATE / "data/external/school_districts/districts_2024_25.geojson"
SAMPLE = ROOT / "docs/week10_example_property.json"


@st.cache_resource(show_spinner="Loading the model and district boundaries…")
def load(model, boundaries, stamps):
    return SalePricePredictor(model, boundaries)


st.set_page_config(page_title="IDX Exchange | Home valuation", page_icon="🏡", layout="centered")
st.markdown("**IDX EXCHANGE**　 /　 California residential research")
st.title("Estimate a home’s sale price")
st.caption("Single-family homes  ·  2026 valuation year  ·  US dollars")
for path in (MODEL, MAP, SAMPLE):
    if not path.is_file():
        st.error(f"Missing {path.name}. Restore the authorized file using the README setup instructions.")
        st.stop()
sample = json.loads(SAMPLE.read_text(encoding="utf-8-sig"))
record = {}
with st.container(border=True):
    st.subheader("Property details")
    st.caption("The example is prefilled. Clear unknown fields. Living area and ZIP are required for this demo.")
    cols = st.columns(2)
    for i, (key, label) in enumerate([
        ("LivingArea", "Living area (sq ft)"), ("LotSizeSquareFeet", "Lot size (sq ft)"),
        ("BedroomsTotal", "Bedrooms"), ("BathroomsTotalInteger", "Bathrooms"),
        ("YearBuilt", "Year built"), ("PostalCode", "ZIP code"),
        ("Latitude", "Latitude"), ("Longitude", "Longitude"),
        ("CountyOrParish", "County")]):
        value = cols[i % 2].text_input(label, str(sample[key]), key=key).strip()
        record[key] = value or None
    st.caption("Use both coordinates or clear both. Update location fields together when changing homes.")
    submit = st.button("Estimate sale price", type="primary", use_container_width=True)
if submit:
    try:
        if not record["LivingArea"] or not record["PostalCode"]:
            raise ValueError("Enter living area and a five-digit ZIP code.")
        for key in record:
            if record[key] is not None and key not in ("CountyOrParish", "PostalCode"):
                try:
                    record[key] = float(record[key])
                except ValueError:
                    raise ValueError(f"{key} must be a number.") from None
        if any(v is None for v in record.values()):
            st.warning("Some details are missing. The fitted pipeline will handle unknown values.")
        predictor = load(MODEL, MAP, (MODEL.stat().st_mtime_ns, MAP.stat().st_mtime_ns))
        price, = predictor.predict(record)
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        st.error("Unable to run the model. Check the trusted model, matching boundary snapshot and pinned Python environment.")
    else:
        with st.container(border=True):
            st.metric("Predicted sale price · USD", f"${price:,.2f}")
            st.caption(f"ZIP {record['PostalCode']}  ·  {record['LivingArea']:,.0f} sq ft  ·  HistGradientBoosting")
st.caption("Research demonstration only. Estimates may be less reliable for unusual or high-value homes. This is not an appraisal.")
