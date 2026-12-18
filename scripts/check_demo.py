"""Run from the workspace root with authorized local artifacts."""
from pathlib import Path
import json
import subprocess
import sys
import os
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
private = Path(os.environ.get('IDX_ARTIFACT_ROOT') or root)
cli = subprocess.check_output([sys.executable, str(root/'scripts/predict_sale_price.py'),
                               str(root/'docs/week10_example_property.json'),
                               '--artifact', str(private/'outputs/week10/final_pipeline.pkl'),
                               '--districts', str(private/'data/external/school_districts/districts_2024_25.geojson')], text=True)
price, = json.loads(cli)['predicted_sale_prices_usd']
assert 0 < price < float('inf')
app = AppTest.from_file(str(root/'app.py'), default_timeout=120).run()
app.button[0].click().run()
assert not app.exception and app.metric[0].value == f"${price:,.2f}"
print("CLI and Streamlit agree", app.metric[0].value)
for key, value in [('PostalCode','12'), ('LivingArea',''), ('LivingArea','abc'),
                   ('Latitude',''), ('YearBuilt','2030')]:
    field = app.text_input(key=key)
    old = field.value
    field.set_value(value)
    app.button[0].click().run()
    assert app.error and not app.metric and not app.exception, key
    app.text_input(key=key).set_value(old).run()
app.text_input(key='LotSizeSquareFeet').set_value('')
app.button[0].click().run()
assert app.warning and app.metric and not app.exception
from tempfile import TemporaryDirectory
with TemporaryDirectory() as folder, patch.dict(os.environ, {'IDX_ARTIFACT_ROOT': ''}):
    copy = Path(folder)/'app.py'
    copy.write_bytes((root/'app.py').read_bytes())
    missing = AppTest.from_file(str(copy), default_timeout=60).run()
    assert not missing.exception and 'final_pipeline.pkl' in missing.error[0].value
print("PASS invalid, incomplete, optional and missing-model cases")
