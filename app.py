import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import ta
import urllib.request
import xml.etree.ElementTree as ET
import re
import os
from dotenv import load_dotenv
import google.generativeai as genai

# ==========================================
# 1. PAGE CONFIGURATION & API SETUP
# ==========================================
st.set_page_config(page_title="AI Financial Architect", layout="wide", page_icon="📈")
st.title("📈 AI Financial Architect")
st.markdown("Dynamic risk boundaries and generative AI market insights.")

# Load environment variables
load_dotenv()

# API Key Fetching
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
try:
    if not api_key:
        api_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
except Exception:
    pass

if not api_key:
    st.error("API Key not found! Please check your environment variables or Streamlit secrets.")
    st.stop()

# Initialize Gemini
genai.configure(api_key=api_key)

# ==========================================
# 2. HELPER FUNCTIONS (DATA & AI)
# ==========================================
def get_stock_data(ticker):
    """Fetches 1 year of historical data."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period="1y")
        return df if not df.empty else None
    except Exception:
        return None

def fetch_google_news(ticker):
    """Scrapes top 5 recent headlines from Google News RSS."""
    try:
        url = f"https://news.google.com/rss/search?q={ticker}+stock+finance&hl=en-IN&gl=IN&ceid=IN:en"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        response = urllib.request.urlopen(req)
        xml_data = response.read()
        
        root = ET.fromstring(xml_data)
        headlines = [item.find('title').text for item in root.findall('.//item')[:5]]
        
        return headlines if headlines else ["No significant recent news found."]
    except Exception:
        return ["News feed currently unavailable."]

def get_ai_insights(ticker, current_price, rsi, news_list):
    """Sends data to Gemini using the current stable model (Gemini 2.5 Flash)."""
    news_bulleted = "\n".join([f"- {headline}" for headline in news_list])
    
    prompt = f"""
    Analyze the following real-time market data for {ticker}:
    - Current Price: {current_price:.2f}
    - 14-Day RSI (Momentum): {rsi:.2f} (Note: >70 means overbought, <30 means oversold)
    - Recent News Headlines:
    {news_bulleted}
    
    Task: Provide a concise market summary in simple layman's terms. 
    Format your output EXACTLY like this:
    
    SCORE: [0 to 100]
    VERDICT: 
    **Technical Stance:** [Sentence 1]
    **News Impact:** [Sentence 2]
    **The Bottom Line:** [Sentence 3]
    """
    
    try:
        # UPDATED: Using the current stable version 'gemini-2.5-flash'
        model = genai.GenerativeModel('gemini-2.5-flash')
        response = model.generate_content(prompt)
        text = response.text
        
        # Robust Regex Parsing
        score_match = re.search(r'SCORE:\s*(\d+)', text)
        # Find everything after "VERDICT:" or the first double asterisk
        verdict_match = re.search(r'VERDICT:\s*(.*)', text, re.IGNORECASE | re.DOTALL)
        
        score = int(score_match.group(1)) if score_match else 50
        verdict = verdict_match.group(1).strip() if verdict_match else text
        
        return score, verdict
    except Exception as e:
        return 50, f"AI Analysis temporarily unavailable. (Check model availability: {str(e)})"

# ==========================================
# 3. MAIN UI & EXECUTION
# ==========================================
ticker_input = st.text_input("Enter Stock Ticker (e.g., SBIN.NS, AAPL, RELIANCE.NS):", "SBIN.NS").upper()

if st.button("Analyze Market"):
    with st.spinner("Processing market data..."):
        df = get_stock_data(ticker_input)
        
        if df is None:
            st.error(f"Could not fetch data for {ticker_input}. Please check the symbol.")
        else:
            # Indicators
            df['RSI'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
            df['SMA_20'] = ta.trend.SMAIndicator(df['Close'], window=20).sma_indicator()
            # Calculate Annualized Volatility
            df['Volatility'] = df['Close'].pct_change().rolling(window=20).std() * np.sqrt(252)
            df.dropna(inplace=True)
            
            # Latest Metrics
            current_close = df['Close'].iloc[-1]
            prev_close = df['Close'].iloc[-2]
            current_rsi = df['RSI'].iloc[-1]
            current_volatility = df['Volatility'].iloc[-1]
            pct_change = ((current_close - prev_close) / prev_close) * 100
            
            # Risk Boundaries (Statistical Floors/Ceilings)
            # Standard Deviation / 4 for a tight 5%/95% boundary visualization
            safety_floor = current_close * (1 - (current_volatility / 4))
            safety_ceiling = current_close * (1 + (current_volatility / 4))

            live_news_list = fetch_google_news(ticker_input)
            ai_score, ai_verdict = get_ai_insights(ticker_input, current_close, current_rsi, live_news_list)

            st.markdown("---")
            # Dynamic Currency Symbols
            currency_sym = "₹" if ticker_input.endswith(('.NS', '.BO')) else "$"
            
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Current Price", f"{currency_sym}{current_close:.2f}", f"{pct_change:.2f}%")
            c2.metric("14-Day RSI", f"{current_rsi:.2f}", "Momentum Indicator")
            c3.metric("Support Floor", f"{currency_sym}{safety_floor:.2f}", "Math-Risk Bottom", delta_color="off")
            c4.metric("Resistance Ceiling", f"{currency_sym}{safety_ceiling:.2f}", "Math-Risk Top", delta_color="off")
            
            tab1, tab2 = st.tabs(["📊 Technical Charts", "🧠 Gemini AI Insights"])
            
            with tab1:
                fig = go.Figure()
                # Main Candlestick
                fig.add_trace(go.Candlestick(
                    x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], 
                    name='Price Action'
                ))
                # Technical Overlay
                fig.add_trace(go.Scatter(
                    x=df.index, y=df['SMA_20'], 
                    line=dict(color='rgba(0, 0, 255, 0.7)', width=2), 
                    name='20-Day SMA'
                ))
                
                fig.update_layout(
                    template='plotly_white', 
                    xaxis_rangeslider_visible=False, 
                    height=550,
                    margin=dict(l=20, r=20, t=30, b=20)
                )
                st.plotly_chart(fig, use_container_width=True)
                
            with tab2:
                # Gauge Chart for Sentiment
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=ai_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "AI Market Sentiment", 'font': {'size': 24}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1},
                        'bar': {'color': "#333"},
                        'steps': [
                            {'range': [0, 40], 'color': "#ff9999"},
                            {'range': [40, 60], 'color': "#ffff99"},
                            {'range': [60, 100], 'color': "#99ff99"}
                        ],
                    }
                ))
                fig_gauge.update_layout(height=400, margin=dict(t=50, b=20))
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                st.subheader("Analytical Verdict")
                st.markdown(ai_verdict)
                
                with st.expander("Latest News Context"):
                    for headline in live_news_list:
                        st.write(f"📰 {headline}")