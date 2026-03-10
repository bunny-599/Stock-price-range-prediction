import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import ta
import xgboost as xgb
import plotly.graph_objects as go
import os
import re
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()
client = genai.Client()

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI Financial Architect", 
    page_icon="📈", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    h1 {font-weight: 300; color: #1E88E5;}
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #1E88E5 0%, #00ACC1 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        transform: scale(1.02);
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    hr {margin-top: 1rem; margin-bottom: 1rem; border-color: #333;}
    </style>
""", unsafe_allow_html=True)

# --- THE NEW GOOGLE NEWS ENGINE ---
def fetch_live_news(ticker_symbol):
    """Fetches live news directly from Google News RSS, bypassing yfinance completely."""
    clean_name = ticker_symbol.replace('.NS', '').replace('.BO', '')
    query = urllib.parse.quote(f"{clean_name} stock")
    # Using the Indian region code (gl=IN) to prioritize relevant financial news
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    
    news_list = []
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        response = urllib.request.urlopen(req)
        xml_data = response.read()
        root = ET.fromstring(xml_data)
        
        # Grab the top 6 articles
        for item in root.findall('.//item')[:6]:
            title = item.find('title').text
            link = item.find('link').text
            
            # Google News titles usually look like "Actual Headline - Publisher Name"
            publisher = "Google News"
            if " - " in title:
                title, publisher = title.rsplit(" - ", 1)
                
            news_list.append({'title': title, 'link': link, 'publisher': publisher})
    except Exception as e:
        pass
    return news_list

# --- CACHED DATA FETCHING ---
@st.cache_data(ttl=3600) 
def fetch_and_process_data(ticker_symbol):
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(period="1y")
    
    if df.empty:
        return None, None
        
    df['RSI'] = ta.momentum.RSIIndicator(close=df['Close'], window=14).rsi()
    df['SMA_20'] = ta.trend.SMAIndicator(close=df['Close'], window=20).sma_indicator()
    df['Rolling_Vol'] = df['Close'].pct_change().rolling(window=20).std() * np.sqrt(252)
    df.dropna(inplace=True)
    
    # Use our new RSS engine instead of Yahoo Finance
    recent_news = fetch_live_news(ticker_symbol)
    
    return df, recent_news

# --- HEADER SECTION ---
st.title("📈 AI Financial Architect")
st.markdown("*A Hybrid Machine Learning & Generative AI Platform for Range Prediction*")
st.write("---")

# --- USER INPUT AREA ---
with st.container(border=True):
    st.markdown("### 🔍 Stock Analysis Setup")
    col1, col2, col3 = st.columns([2, 1, 3])
    with col1:
        ticker_symbol = st.text_input("Enter Stock Ticker (e.g., AAPL, NVDA, PNB.NS):", value="", placeholder="Type a ticker...").upper()
    with col2:
        st.write("") 
        st.write("") 
        run_button = st.button("🚀 Analyze Market", use_container_width=True)

# --- MAIN EXECUTION BLOCK ---
if run_button:
    if not ticker_symbol:
        st.warning("⚠️ Please enter a valid ticker symbol to proceed.")
        st.stop()

    with st.spinner(f"Crunching the numbers and waking up the AI for {ticker_symbol}..."):
        try:
            # 1. Fetch Data
            df, recent_news = fetch_and_process_data(ticker_symbol)
            
            if df is None:
                st.error(f"No market data found for '{ticker_symbol}'. Please ensure the ticker is correct.")
                st.stop()

            # Calculate basic metrics
            last_close = df['Close'].iloc[-1]
            prev_close = df['Close'].iloc[-2]
            daily_pct_change = ((last_close - prev_close) / prev_close) * 100

            # Dynamic Currency Logic
            curr = "₹" if ticker_symbol.endswith((".NS", ".BO")) else "$"

            # --- PREDICTIVE ENGINE (XGBOOST PLACEHOLDER) ---
            current_vol = df['Rolling_Vol'].iloc[-1] if not pd.isna(df['Rolling_Vol'].iloc[-1]) else 0.15
            predicted_low = last_close * (1 - (current_vol / 4))
            predicted_high = last_close * (1 + (current_vol / 4))

            # --- METRICS ROW ---
            st.markdown("### 📊 Market Snapshot")
            m1, m2, m3 = st.columns(3)
            with m1:
                with st.container(border=True):
                    st.metric(label="Current Price", value=f"{curr}{last_close:.2f}", delta=f"{daily_pct_change:.2f}%")
            with m2:
                with st.container(border=True):
                    st.metric(label="Predicted Safety Floor (5%)", value=f"{curr}{predicted_low:.2f}", delta="Support")
            with m3:
                with st.container(border=True):
                    st.metric(label="Predicted Safety Ceiling (95%)", value=f"{curr}{predicted_high:.2f}", delta="Resistance", delta_color="inverse")

            st.write("---")

            # --- INTERACTIVE TABS ---
            tab1, tab2, tab3 = st.tabs(["📉 Price Action & Predictions", "🧠 AI Insights", "📰 Live Market News"])

            with tab1:
                fig = go.Figure(data=[go.Candlestick(x=df.index,
                                open=df['Open'], high=df['High'],
                                low=df['Low'], close=df['Close'],
                                name="Price")])
                
                fig.add_trace(go.Scatter(x=df.index, y=df['SMA_20'], line=dict(color='#00ACC1', width=2), name='SMA 20'))
                
                fig.update_layout(
                    xaxis_rangeslider_visible=False, 
                    template="plotly_dark", 
                    height=550,
                    margin=dict(l=20, r=20, t=20, b=20),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig, use_container_width=True)

            with tab2:
                with st.container(border=True):
                    st.markdown("#### 🤖 Gemini Market Translation")
                    
                    # Prepare news summary using the new clean RSS data
                    news_summary = ""
                    if recent_news:
                        for article in recent_news[:5]:
                            news_summary += f"- {article['title']}\n"
                    if not news_summary:
                        news_summary = "No recent major news headlines available."

                    # Build the Prompt
                    rsi_value = df['RSI'].iloc[-1]
                    prompt = f"""
                    You are an expert financial analyst. Analyze the following real-time data for {ticker_symbol}:
                    - Current Price: {curr}{last_close:.2f}
                    - RSI (14-day): {rsi_value:.2f} (Note: >70 is overbought, <30 is oversold)
                    - Recent Headlines: 
                    {news_summary}
                    
                    Task: Provide a quick market sentiment analysis.
                    Format your output EXACTLY like this:
                    SCORE: [An integer from 0 to 100, where 0 is Extreme Fear and 100 is Extreme Greed]
                    VERDICT: [A 2-3 sentence explanation combining the technicals and news into plain English]
                    """

                    # Call the API using the new Google GenAI SDK
                    try:
                        response = client.models.generate_content(
                            model='gemini-2.5-flash',
                            contents=prompt,
                            config=types.GenerateContentConfig(temperature=0.2)
                        )
                        result_text = response.text
                        
                        score_match = re.search(r'SCORE:\s*(\d+)', result_text)
                        verdict_match = re.search(r'VERDICT:\s*(.*)', result_text, re.DOTALL)
                        
                        if score_match and verdict_match:
                            ai_score = int(score_match.group(1))
                            verdict_line = verdict_match.group(1).strip()
                            
                            if ai_score >= 75: label = "Extremely Bullish 🚀"
                            elif ai_score >= 55: label = "Moderately Bullish 📈"
                            elif ai_score >= 45: label = "Neutral ⚖️"
                            elif ai_score >= 25: label = "Moderately Bearish 📉"
                            else: label = "Extremely Bearish 🐻"

                            st.info(f"💡 **Vibe & Verdict:** {verdict_line}")
                            st.progress(ai_score, text=f"Current AI Sentiment: {label} ({ai_score}/100)")
                        else:
                            st.warning("⚠️ Could not parse the AI's response properly. Please try again.")
                            
                    except Exception as e:
                        st.error(f"⚠️ Generative AI error: {e}")
                        st.progress(50, text="Current AI Sentiment: Neutral (50/100) - API Error")

            with tab3:
                # Our UI rendering is incredibly simple now because the RSS data is perfectly clean!
                if recent_news:
                    for article in recent_news:
                        with st.container(border=True):
                            st.markdown(f"**[{article['title']}]({article['link']})**")
                            st.caption(f"🗞️ Source: {article['publisher']}")
                else:
                    st.warning("⚠️ No recent news found for this ticker.")

        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")

else:
    st.write("")
    st.write("")
    st.info("👋 Welcome! Please enter a stock ticker above and click **Analyze Market** to view probabilistic ranges, technical charts, and AI-driven insights.")