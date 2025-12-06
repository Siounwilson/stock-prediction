import streamlit as st
import pandas as pd # Added for data manipulation
from datetime import date
import yfinance as yf
# New imports for ARIMA model
from statsmodels.tsa.arima.model import ARIMA
from plotly import graph_objs as go
import matplotlib.pyplot as plt # For displaying ARIMA plots

# Constants for date range
START = "2015-01-01"
TODAY = date.today().strftime("%Y-%m-%d")

# Title and sidebar
st.title("Stock Forecast Webapp")

# Stock selection
stocks = ("GOOG", "AAPL", "MSFT", "GME", "TSLA", "AMZN", "NFLX")
selected_stock = st.selectbox("Select dataset for prediction", stocks)
n_years = st.slider("Years of prediction:", 1, 4)
period = n_years * 365

# ARIMA Model Order Input
st.sidebar.markdown("### ARIMA Model Parameters")
arima_order = st.sidebar.text_input("ARIMA Order (p, d, q):", "5, 1, 0")
try:
    p, d, q = map(int, arima_order.split(','))
except ValueError:
    st.error("Invalid ARIMA order. Please enter three integers separated by commas (e.g., 5, 1, 0).")
    st.stop()
    
# Load data function with caching
@st.cache_data
def load_data(ticker):
    data = yf.download(ticker, START, TODAY)
    data.reset_index(inplace=True)
    
    # 🌟 FIX 1: Explicitly ensure the Date column is a datetime object
    data['Date'] = pd.to_datetime(data['Date'])
    
    # Ensure the data has at least 2 valid rows and no NaN values
    data.dropna(inplace=True)
    if len(data) < 2:
        raise ValueError("Insufficient data for forecast.")
    return data

# Load the data
with st.spinner('Loading data...'):
    try:
        data = load_data(selected_stock)
    except ValueError as e:
        st.error(str(e))
        st.stop()


# Prepare data for ARIMA
# ARIMA uses the 'Close' price as a simple time series with Date as index
df_train = data.set_index("Date")["Close"]

# Create and fit the ARIMA model
try:
    # ARIMA model fitting
    with st.spinner(f'Training ARIMA({p}, {d}, {q}) Model...'):
        # Suppress warnings that often occur during fitting
        model = ARIMA(df_train, order=(p, d, q))
        model_fit = model.fit()

    # Create forecast
    # 🌟 FIX 2: Use get_forecast to correctly generate future dates/indices
    forecast_steps = period
    # forecast_start = df_train.index[-1] + pd.Timedelta(days=1)
    
    forecast_object = model_fit.get_forecast(steps=forecast_steps)
    
    # Get the mean prediction and its index (the future dates)
    forecast_mean = forecast_object.predicted_mean
    
    # Create a DataFrame for the forecast results for easy display
    # The index of forecast_mean is automatically set to the predicted dates
    forecast_df = pd.DataFrame({'Date': forecast_mean.index, 'Forecast': forecast_mean.values})
    
except Exception as e:
    st.error(f"Error during ARIMA model training or forecasting. Try adjusting the order (p, d, q). Error: {e}")
    st.stop()


# Sidebar for page navigation
page = st.sidebar.radio("Select a Page", ("Home", "Forecast", "Graph"))

# Home section: Display raw data
if page == "Home":
    st.header("🏡 Raw Stock Data")
    st.write(data[["Date", "Open", "Close", "High", "Low", "Volume"]].tail())

# Forecast section: Display forecast data as a table
elif page == "Forecast":
    st.header(f"📈 Forecast Data Table for {selected_stock}")
    st.write(forecast_df.tail()) # Display the forecast tail

# Graph section: Raw data and forecast plots
elif page == "Graph":
    
    # Raw stock data plot
    st.header("📊 Historical Stock Data")
    fig_raw = go.Figure()
    # Ensure 'Date' is used for the x-axis, which is now explicitly Datetime
    fig_raw.add_trace(go.Scatter(x=data["Date"], y=data["Open"], name="Stock Open"))
    fig_raw.add_trace(go.Scatter(x=data["Date"], y=data["Close"], name="Stock Close"))
    fig_raw.update_layout(
        title=f"Time Series Data for {selected_stock}",
        xaxis_rangeslider_visible=True,
        xaxis_title="Date",
        yaxis_title="Price",
    )
    st.plotly_chart(fig_raw)

    # Forecast plot with ARIMA
    st.header("🔮 ARIMA Forecast Plot")
    
    # Create a Plotly figure for the forecast
    fig_forecast = go.Figure()

    # Plot historical data (using the index/Date from df_train)
    fig_forecast.add_trace(go.Scatter(x=df_train.index, y=df_train.values, name='Historical Close'))

    fig_forecast.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecast'], name='ARIMA Forecast'))

    fig_forecast.update_layout(
        title=f"ARIMA Forecast for {selected_stock}",
        xaxis_title="Date",
        yaxis_title="Price",
    )
    st.plotly_chart(fig_forecast)

    st.header(" ARIMA Diagnostics")
  
    fig_components = model_fit.plot_diagnostics(figsize=(12, 8))
    st.pyplot(fig_components.figure)
