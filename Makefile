.PHONY: setup etl train test notebooks dashboard all clean-artefacts

PY ?= python3

setup:        ## install dependencies
	$(PY) -m pip install -r requirements.txt

etl:          ## Extract -> Validate (pandera) -> Clean -> Load
	$(PY) -m src.pipeline

train:        ## compare 4 models, pick champion, score every customer
	$(PY) -m src.train_model

test:         ## unit + end-to-end tests
	$(PY) -m pytest tests -q

notebooks:    ## execute notebooks 01-07 in order (they depend on each other's artefacts)
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_understanding.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda_business_analysis.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/03_feature_engineering.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/04_modeling.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/05_model_interpretation.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/06_sql_joins_and_warehouse.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/07_ab_test_and_campaign_impact.ipynb

dashboard:
	streamlit run dashboard/app.py

all: etl train test notebooks   ## full reproduction
