import streamlit as st
from datetime import date, timedelta
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="RF Multi-Stock EDA & Forecast", layout="wide")
st.title("🔮 Multi-Stock EDA & RandomForest Forecast")

# -------- User inputs --------
DEFAULT_STOCKS = ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]
stocks = st.multiselect("Select 1–5 stocks (for comparison). Choose primary to forecast:", DEFAULT_STOCKS, default=DEFAULT_STOCKS[:3])
if not stocks:
    st.warning("Pick at least one stock.")
    st.stop()

primary = st.selectbox("Primary stock to forecast", stocks, index=0)
history_years = st.slider("History (years) to fetch:", 1, 10, 3)
period_days = st.slider("Forecast horizon (days):", 7, 90, 30)

START = (date.today() - timedelta(days=history_years*365)).strftime("%Y-%m-%d")
END = date.today().strftime("%Y-%m-%d")

# -------- Utility functions --------
@st.cache_data
def download_symbol(ticker, start, end):
    try:
        df = yf.download(ticker, start=start, end=end, progress=False)
        if df.empty:
            return None
        df = df[['Open','High','Low','Close','Adj Close','Volume']].copy()
        df.rename(columns={'Adj Close':'Adj_Close'}, inplace=True)
        df.index = pd.to_datetime(df.index)
        df.reset_index(inplace=True)
        df.rename(columns={'Date':'ds'}, inplace=True)
        return df
    except Exception as e:
        st.error(f"Error downloading {ticker}: {str(e)}")
        return None

def iterative_forecast(model, last_known, n_steps, lags_list):
    """
    Iteratively forecast n_steps into the future
    """
    history = list(last_known.values)
    preds = []
    preds_tree_std = []
    
    for step in range(n_steps):
        features = {}
        # Lag features
        for lag in lags_list:
            if lag <= len(history):
                features[f'lag_{lag}'] = history[-lag]
            else:
                features[f'lag_{lag}'] = history[0]
        
        # Rolling features
        hist_arr = np.array(history)
        features['rmean_7'] = hist_arr[-7:].mean() if len(hist_arr) >= 7 else hist_arr.mean()
        features['rmean_30'] = hist_arr[-30:].mean() if len(hist_arr) >= 30 else hist_arr.mean()
        features['rstd_30'] = hist_arr[-30:].std() if len(hist_arr) >= 30 else hist_arr.std() if len(hist_arr) > 1 else 0.0
        features['rmean_90'] = hist_arr[-90:].mean() if len(hist_arr) >= 90 else hist_arr.mean()
        features['dayofweek'] = 0
        features['month'] = 1
        
        X = pd.DataFrame([features])
        
        # Get predictions from all trees
        tree_preds = np.array([est.predict(X)[0] for est in model.estimators_])
        pred_mean = tree_preds.mean()
        pred_std = tree_preds.std()
        
        preds.append(pred_mean)
        preds_tree_std.append(pred_std)
        history.append(pred_mean)
    
    return np.array(preds), np.array(preds_tree_std)

# -------- Download data --------
with st.spinner("Downloading stock data..."):
    data_map = {}
    for s in stocks:
        df_s = download_symbol(s, START, END)
        if df_s is not None and not df_s.empty:
            df_s['price'] = df_s['Adj_Close'] if 'Adj_Close' in df_s.columns else df_s['Close']
            df_s.set_index('ds', inplace=True)
            data_map[s] = df_s
        else:
            st.sidebar.warning(f"No data for {s}")

if primary not in data_map:
    st.error(f"Primary stock {primary} has no data in the selected range.")
    st.stop()

if len(data_map) == 0:
    st.error("No data downloaded. Please check your internet connection.")
    st.stop()

# -------- EDA: primary stock --------
st.header(f"📊 Exploratory Data Analysis — {primary}")
df_primary = data_map[primary].copy()
df_primary['returns'] = df_primary['price'].pct_change()
df_primary['vol30'] = df_primary['returns'].rolling(30).std()

col1, col2 = st.columns([3,1])
with col1:
    st.subheader("Price Trend with Moving Averages")
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(
        x=df_primary.index, 
        y=df_primary['price'],
        mode='lines', 
        name='Price', 
        line=dict(width=3, color="#00d4ff")
    ))
    
    # Moving averages
    df_primary['MA20'] = df_primary['price'].rolling(20).mean()
    df_primary['MA50'] = df_primary['price'].rolling(50).mean()
    df_primary['MA200'] = df_primary['price'].rolling(200).mean()
    
    fig_price.add_trace(go.Scatter(
        x=df_primary.index, 
        y=df_primary['MA50'], 
        mode='lines',
        name='MA50', 
        line=dict(width=2, dash='dash', color="#ff7f0e")
    ))
    
    fig_price.update_layout(
        template='plotly_dark', 
        height=500, 
        font=dict(size=14),
        xaxis_title="Date", 
        yaxis_title="Price ($)", 
        hovermode="x unified",
        showlegend=True
    )
    st.plotly_chart(fig_price, use_container_width=True)

with col2:
    st.subheader("Quick Stats")
    latest = df_primary['price'].iloc[-1]
    prev = df_primary['price'].iloc[-2] if len(df_primary) > 1 else latest
    chg = ((latest - prev) / prev * 100) if prev != 0 else 0
    
    st.metric("Latest Price", f"${latest:.2f}", delta=f"{chg:.2f}%")
    st.metric("30d Volatility", f"{df_primary['vol30'].iloc[-1]:.4f}")
    st.metric("Data Points", f"{len(df_primary)}")

# -------- Comparison (normalized) --------
if len(data_map) > 1:
    st.header("📌 Normalized Price Comparison")
    fig_comp = go.Figure()
    colors = ['#00d4ff', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for idx, (s, d) in enumerate(data_map.items()):
        series = d['price'].dropna()
        if len(series) >= 2:
            norm = (series / series.iloc[0]) * 100
            fig_comp.add_trace(go.Scatter(
                x=norm.index, 
                y=norm, 
                mode='lines', 
                name=s,
                line=dict(width=2.5, color=colors[idx % len(colors)])
            ))
    
    fig_comp.update_layout(
        template='plotly_dark', 
        height=450, 
        font=dict(size=14), 
        yaxis_title="Normalized Price (Start=100)",
        xaxis_title="Date",
        hovermode="x unified",
        showlegend=True
    )
    st.plotly_chart(fig_comp, use_container_width=True)

# -------- Prepare features and train model --------
st.header("🔬 Machine Learning Model & Forecast")

series = df_primary['price'].copy().dropna()
lags_used = [1, 2, 3, 5, 7, 14, 21, 30]

# Create features
feat = pd.DataFrame(index=series.index)
feat['y'] = series

for lag in lags_used:
    feat[f'lag_{lag}'] = feat['y'].shift(lag)

feat['rmean_7'] = feat['y'].rolling(7).mean()
feat['rmean_30'] = feat['y'].rolling(30).mean()
feat['rstd_30'] = feat['y'].rolling(30).std()
feat['rmean_90'] = feat['y'].rolling(90).mean()
feat['dayofweek'] = feat.index.dayofweek
feat['month'] = feat.index.month
feat.dropna(inplace=True)

if len(feat) < 50:
    st.error("Insufficient data for training. Please increase history length.")
    st.stop()

X = feat.drop(columns=['y'])
y = feat['y']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, shuffle=False)

with st.spinner("Training Random Forest model..."):
    rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    # Evaluate
    y_pred_test = rf.predict(X_test)
    mape = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100
    rmse = np.sqrt(np.mean((y_test - y_pred_test)**2))

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Test MAPE", f"{mape:.2f}%")
with col2:
    st.metric("Test RMSE", f"${rmse:.2f}")
with col3:
    st.metric("Training Samples", f"{len(X_train)}")

# -------- Generate forecast --------
st.subheader(f"📈 {period_days}-Day Price Forecast")

last_known_series = series[-max(lags_used + [90]):]
preds, preds_std = iterative_forecast(rf, last_known_series, period_days, lags_used)

future_index = pd.date_range(
    start=series.index[-1] + pd.Timedelta(days=1), 
    periods=period_days, 
    freq='D'
)
forecast_df = pd.DataFrame({
    'Date': future_index, 
    'Forecast': preds, 
    'Std': preds_std
})

# -------- Plot forecast with uncertainty --------
fig_fc = go.Figure()

# Historical data
fig_fc.add_trace(go.Scatter(
    x=series.index[-180:], 
    y=series.values[-180:], 
    mode='lines', 
    name='Historical Price', 
    line=dict(color='#00d4ff', width=3)
))

# Forecast
fig_fc.add_trace(go.Scatter(
    x=forecast_df['Date'], 
    y=forecast_df['Forecast'], 
    mode='lines+markers', 
    name='Forecast',
    line=dict(color='#ff4c4c', width=3, dash='dash'), 
    marker=dict(size=6)
))

# Uncertainty band
upper = forecast_df['Forecast'] + 1.96 * forecast_df['Std']
lower = forecast_df['Forecast'] - 1.96 * forecast_df['Std']

fig_fc.add_trace(go.Scatter(
    x=pd.concat([forecast_df['Date'], forecast_df['Date'][::-1]]),
    y=pd.concat([upper, lower[::-1]]),
    fill='toself',
    fillcolor='rgba(255,76,76,0.15)',
    line=dict(color='rgba(255,255,255,0)'),
    hoverinfo="skip",
    showlegend=True,
    name='95% Confidence Band'
))

# Highlight forecast region
fig_fc.add_vrect(
    x0=forecast_df['Date'].iloc[0], 
    x1=forecast_df['Date'].iloc[-1],
    fillcolor="rgba(255,76,76,0.05)", 
    layer="below", 
    line_width=0
)

fig_fc.update_layout(
    template='plotly_dark', 
    height=600, 
    font=dict(size=16),
    title=f"{primary} — Historical & {period_days}-Day Forecast",
    xaxis_title="Date", 
    yaxis_title="Price ($)",
    hovermode="x unified", 
    showlegend=True,
    legend=dict(font=dict(size=14))
)

st.plotly_chart(fig_fc, use_container_width=True)

# -------- Forecast table --------
st.subheader("📋 Detailed Forecast Table")
display_df = forecast_df.copy()
display_df['Upper Bound'] = upper
display_df['Lower Bound'] = lower
display_df = display_df.set_index('Date')
st.dataframe(display_df.round(2), use_container_width=True)

# -------- Summary --------
st.success(f"✅ Forecast complete! Model: RandomForestRegressor with {len(lags_used)} lag features")
st.info(f"💡 Predicted price range: ${lower.iloc[-1]:.2f} - ${upper.iloc[-1]:.2f} (95% confidence)")