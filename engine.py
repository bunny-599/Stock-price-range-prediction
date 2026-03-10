import yfinance as yf
import pandas as pd
from ta import add_all_ta_features
from xgboost import XGBRegressor
from textblob import TextBlob
import requests

# GET YOUR FREE KEY AT FINNHUB.IO
FINNHUB_API_KEY = "d6d8h31r01qgk7ml05dgd6d8h31r01qgk7ml05e0"

def get_market_intel(ticker):
    # Fetch price data & fix yfinance MultiIndex for 2026 standard
    data = yf.download(ticker, period="2y", interval="1d")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Technical Analysis Core
    data = add_all_ta_features(data, open="Open", high="High", low="Low", close="Close", volume="Volume", fillna=True)
    data['velocity'] = data['Close'].pct_change(5) * 100
    data['velocity'] = data['velocity'].fillna(0)
    
    # Professional News Stream via Finnhub
    url = f"https://finnhub.io/api/v1/company-news?symbol={ticker}&from=2026-01-01&to=2026-02-22&token={FINNHUB_API_KEY}"
    cleaned_news = []
    total_sentiment = 0
    
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            raw_news = r.json()
            for item in raw_news[:5]:
                headline = item.get('headline', 'Market Update')
                # AI Sentiment Analysis
                analysis = TextBlob(headline)
                sentiment = analysis.sentiment.polarity
                total_sentiment += sentiment
                
                cleaned_news.append({
                    'h': headline,
                    's': item.get('source', 'Finnhub'),
                    'l': item.get('url', '#'),
                    'vibe': sentiment
                })
    except:
        pass
            
    avg_vibe = total_sentiment / len(cleaned_news) if cleaned_news else 0
    return data, cleaned_news, avg_vibe

def predict_quantum_bounds(data):
    # Quantile Regression for the 90% Probability Corridor
    features = ['Close', 'momentum_rsi', 'volatility_bbm', 'trend_macd', 'velocity']
    df = data[features].copy().dropna()
    X = df.iloc[:-1]
    y = data['Close'].shift(-1).loc[df.index].iloc[:-1]
    
    results = {}
    for q in [0.05, 0.50, 0.95]:
        model = XGBRegressor(objective='reg:quantileerror', quantile_alpha=q, n_estimators=100)
        model.fit(X, y)
        results[q] = model.predict(data[features].iloc[[-1]])[0]
        
    return results[0.05], results[0.50], results[0.95]