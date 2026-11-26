Install: `python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt`  
Run (from this folder): `streamlit run app.py`  
Layout: `app.py` (dashboard), `data/` (copies of the result CSVs), `.streamlit/config.toml` (theme), `requirements.txt`; the app shows only rows with `preset == "full"`.
