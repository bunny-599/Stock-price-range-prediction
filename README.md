# 📈 AI Financial Architect

> **A Hybrid Machine Learning & Generative AI Platform for Probabilistic Stock Range Prediction**

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-FF4B4B.svg)
![Gemini](https://img.shields.io/badge/AI-Google_GenAI-orange.svg)
![Machine Learning](https://img.shields.io/badge/ML-XGBoost-brightgreen.svg)

## 📑 Project Abstract
In the contemporary financial sector, the influx of retail investors has exposed the limitations of traditional, deterministic stock prediction models. These models typically output singular, exact price points, failing to account for stochastic market volatility. 

This project presents a novel, web-based Explainable AI (XAI) financial architecture that shifts the paradigm from point-prediction to probabilistic risk quantification. The proposed system employs **XGBoost** optimized via Quantile Regression to dynamically generate a safety bounding zone for future price action. To democratize these complex quantitative outputs, the architecture integrates a Generative AI translation layer powered by **Google Gemini 2.5 Flash**. Operating within a robust, real-time data pipeline, this LLM acts as an automated financial analyst—synthesizing technical indicators, historical candlestick patterns, and live news sentiment into plain-English reasoning. 

## ✨ Key Features
* **Real-Time Market Data:** Fetches live pricing and volume data using the `yfinance` API, with full support for international markets (e.g., NSE/BSE stocks via `.NS` and `.BO` suffixes).
* **Dynamic Safety Boundaries:** Calculates mathematically driven support and resistance floors based on rolling asset volatility and predictive machine learning ranges.
* **Explainable AI Insights (XAI):** Utilizes the `google-genai` SDK to feed live technical indicators (RSI, SMA) and real-time headlines into Gemini 2.5 Flash, generating an automated, 0-100 market sentiment score and plain-English verdict.
* **Live News Engine:** Bypasses standard API limitations by implementing a custom Python RSS scraper to fetch real-time, region-specific financial news directly from Google News.
* **Interactive Visualizations:** Renders responsive, dark-mode candlestick charts and moving averages using `Plotly`.

## 🛠️ Technology Stack
* **Frontend:** Streamlit
* **Data Processing & Feature Engineering:** Pandas, NumPy, TA (Technical Analysis Library)
* **Machine Learning:** XGBoost (Quantile Regression)
* **Generative AI:** Google GenAI SDK (Gemini)
* **Visualization:** Plotly Graph Objects
* **Live Data Pipelines:** yfinance, Python `urllib` & `xml.etree` (RSS Parsing)

## 🚀 Local Installation & Setup

**1. Clone the repository**
```bash
git clone [https://github.com/yourusername/AI-Financial-Architect.git](https://github.com/yourusername/AI-Financial-Architect.git)
cd AI-Financial-Architect