# Run the local valuation demo

Use Windows PowerShell from the project root. With the working environment already installed, skip setup and go straight to the launch command.

## Environment

The tested environment uses Windows Python 3.13.5 and scikit-learn 1.8.0. For a separate installation use the complete demo snapshot, which includes Streamlit, the two optional boosters and PowerPoint generation support.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r handoff/requirements-windows-demo.txt
.\.venv\Scripts\python.exe -m pip check
~~~

The root lockfiles are historical snapshots. The original requirements.txt alone omits the demo dependencies.

## Authorized files

Keep these paths under one trusted private folder. In the main workspace that folder is already the project root. A separate source checkout can point to it without copying files into Git.

- outputs/week10/final_pipeline.pkl
- data/external/school_districts/districts_2024_25.geojson

Obtain the files and private SHA-256 manifest through the authorized internal process. Compare both digests with Get-FileHash before deserialization. Never open an untrusted pickle. The shipped docs/week10_example_property.json supplies the example. Raw MLS files are unnecessary for inference.

~~~powershell
# Main workspace. For a separate checkout substitute the authorized private folder.
$env:IDX_ARTIFACT_ROOT = (Get-Location).Path
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
~~~

Open http://127.0.0.1:8501 and click **Estimate sale price**. Update ZIP, county and coordinates together. Clear both coordinates if unknown. Stop the server with Ctrl+C. In a separate terminal set the same artifact root for the commands below.

~~~powershell
.\.venv\Scripts\python.exe scripts/predict_sale_price.py docs/week10_example_property.json --artifact "$env:IDX_ARTIFACT_ROOT/outputs/week10/final_pipeline.pkl" --districts "$env:IDX_ARTIFACT_ROOT/data/external/school_districts/districts_2024_25.geojson"
.\.venv\Scripts\python.exe scripts/check_demo.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
~~~

The CLI takes explicit paths when files are external. The app and smoke test read IDX_ARTIFACT_ROOT. Missing model errors require restoring the file or correcting the folder. A boundary mismatch requires the original matching snapshot. Restart after changing artifacts. The app runs on loopback and does not need a public deployment.

For the full historical evaluation use the internal workspace with the authorized monthly files, earlier models, original notebooks and manifests. The public source distribution intentionally lacks those materials.
