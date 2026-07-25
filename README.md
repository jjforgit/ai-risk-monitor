# AI Model Risk Monitor

A data science project that monitors deployed ML models for drift, 
bias, and performance degradation — and generates an automated risk score.

## The Problem
AI models are trained on historical data but deployed in a changing world. 
Most companies never monitor their models after deployment. This project 
builds that monitoring system.

## What It Does
- Trains a Random Forest model on credit card default data
- Detects data drift between training and current data
- Measures bias across age and gender groups
- Generates a combined risk score (0-100)
- Displays everything in an interactive dashboard

## Key Findings
- Model achieves 81% accuracy but misses 64% of defaulters
- Age bias detected — 11.2% recall gap between age groups
- Gender bias minimal — only 0.4% recall gap

## Tech Stack
- Python 3.11
- scikit-learn (ML model)
- Evidently AI (drift detection)
- Streamlit (dashboard)
- pandas, numpy, matplotlib, seaborn, SHAP

## Dataset
UCI Credit Card Default Dataset — 30,000 real applicants, 
24 features, binary classification (default vs no default)

## Run Locally
pip install -r requirements.txt
streamlit run app.py

## Real World Relevance
- Connected to EU AI Act compliance requirements
- Mirrors tools like Arize AI and Fiddler AI ($50k/year enterprise products)
- Addresses the same problem that led to the 2024 SafeRent $2.2M lawsuit
