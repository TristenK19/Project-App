import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import date

st.set_page_config(page_title="FIN 330 Stock & Portfolio Analytics", page_icon="📈", layout="wide")

PORTFOLIO_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]
BENCHMARK = "SPY"
TRADING_DAYS = 252

@st.cache_data(ttl=900)
def download_prices(tickers, period):
    """Download adjusted daily closing prices from Yahoo Finance."""
    raw = yf.download(
        tickers=list(tickers),
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw.empty:
        raise ValueError("Yahoo Finance returned no data. Check the ticker symbols or try again later.")

    # yfinance may return either MultiIndex or single-level columns.
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(-1):
            prices = raw.xs("Close", axis=1, level=-1).copy()
        else:
            raise ValueError("Could not find closing-price data in the Yahoo Finance response.")
    else:
        if "Close" not in raw.columns:
            raise ValueError("Could not find a Close column in the Yahoo Finance response.")
        prices = raw[["Close"]].copy()
        prices.columns = list(tickers)[:1]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=list(tickers)[0])

    prices = prices.sort_index().dropna(how="all")
    # Keep requested columns that Yahoo Finance actually returned.
    available = [ticker for ticker in tickers if ticker in prices.columns]
    prices = prices[available].apply(pd.to_numeric, errors="coerce")
    return prices

def calculate_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    # Handle a period with gains and no losses.
    rsi = rsi.where(avg_loss != 0, 100)
    return rsi

def money(value):
    return f"${value:,.2f}"

def percent(value):
    return f"{value:.2%}"

st.title("📈 FIN 330: Stock Trend & Portfolio Performance Dashboard")
st.caption("Yahoo Finance data • Technical indicators • Portfolio and benchmark comparison")
st.info("Educational project only. The Buy / Sell / Hold label is a simple rule-based classroom signal, not personalized investment advice.")

tab_stock, tab_portfolio, tab_method = st.tabs(
    ["📊 Individual Stock Analysis", "💼 Portfolio Dashboard", "ℹ️ Methodology"]
)

with tab_stock:
    st.header("Part 1 — Individual Stock Analysis")
    col_input, col_note = st.columns([1, 2])
    with col_input:
        stock_ticker = st.text_input("Stock ticker", value="AAPL", help="Example: AAPL, MSFT, NVDA").strip().upper()
    with col_note:
        st.write("The app downloads approximately six months of daily adjusted closing prices.")
    if stock_ticker:
        try:
            stock_prices = download_prices((stock_ticker,), "6mo")
            if stock_ticker not in stock_prices.columns:
                st.error(f"No closing-price data was returned for {stock_ticker}. Check the ticker.")
            else:
                close = stock_prices[stock_ticker].dropna()
                if len(close) < 50:
                    st.warning("Fewer than 50 daily observations are available; moving-average results may be incomplete.")
                analysis = pd.DataFrame({"Close": close})
                analysis["20-Day MA"] = analysis["Close"].rolling(20).mean()
                analysis["50-Day MA"] = analysis["Close"].rolling(50).mean()
                analysis["RSI (14)"] = calculate_rsi(analysis["Close"])
                daily_returns = analysis["Close"].pct_change()
                analysis["20-Day Annualized Volatility"] = daily_returns.rolling(20).std() * np.sqrt(TRADING_DAYS)

                current_price = float(close.iloc[-1])
                ma20 = analysis["20-Day MA"].iloc[-1]
                ma50 = analysis["50-Day MA"].iloc[-1]
                rsi_value = analysis["RSI (14)"].iloc[-1]
                volatility = analysis["20-Day Annualized Volatility"].iloc[-1]

                if pd.notna(ma20) and pd.notna(ma50):
                    if current_price > ma20 > ma50:
                        trend = "Strong Uptrend"
                    elif current_price < ma20 < ma50:
                        trend = "Strong Downtrend"
                    else:
                        trend = "Mixed Trend"
                else:
                    trend = "Insufficient data"

                if pd.isna(rsi_value):
                    rsi_label = "Insufficient data"
                elif rsi_value > 70:
                    rsi_label = "Overbought"
                elif rsi_value < 30:
                    rsi_label = "Oversold"
                else:
                    rsi_label = "Neutral"

                if pd.isna(volatility):
                    vol_label = "Insufficient data"
                elif volatility > 0.40:
                    vol_label = "High"
                elif volatility > 0.25:
                    vol_label = "Medium"
                else:
                    vol_label = "Low"

                # Explicit classroom rule for the combined indicator signal.
                if trend == "Strong Uptrend" and rsi_label == "Neutral" and vol_label != "High":
                    recommendation = "Buy"
                    rationale = "The price is above both moving averages in bullish order, RSI is neutral, and measured volatility is not high."
                elif trend == "Strong Downtrend" or rsi_label == "Overbought":
                    recommendation = "Sell"
                    rationale = "The trend is strongly bearish or RSI is above 70. This is a simplified technical warning signal."
                else:
                    recommendation = "Hold"
                    rationale = "The indicators do not jointly meet the project's simplified Buy or Sell conditions."

                st.caption(f"Most recent available closing price date: {close.index[-1].date()}")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Latest close", money(current_price))
                k2.metric("20-day moving average", money(ma20) if pd.notna(ma20) else "N/A")
                k3.metric("50-day moving average", money(ma50) if pd.notna(ma50) else "N/A")
                k4.metric("14-day RSI", f"{rsi_value:.2f}" if pd.notna(rsi_value) else "N/A")

                k5, k6, k7 = st.columns(3)
                k5.metric("Trend classification", trend)
                k6.metric("RSI classification", rsi_label)
                k7.metric("20-day annualized volatility", percent(volatility) if pd.notna(volatility) else "N/A", help="20-day rolling standard deviation of daily returns multiplied by √252.")

                st.subheader("Closing Price and Moving Averages")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=analysis.index, y=analysis["Close"], name="Adjusted close", line=dict(width=2)))
                fig.add_trace(go.Scatter(x=analysis.index, y=analysis["20-Day MA"], name="20-day MA", line=dict(width=1.5)))
                fig.add_trace(go.Scatter(x=analysis.index, y=analysis["50-Day MA"], name="50-day MA", line=dict(width=1.5)))
                fig.update_layout(height=430, hovermode="x unified", yaxis_title="Price ($)", legend_title="")
                st.plotly_chart(fig, use_container_width=True)

                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("RSI (14)")
                    rsi_fig = go.Figure()
                    rsi_fig.add_trace(go.Scatter(x=analysis.index, y=analysis["RSI (14)"], name="RSI", line=dict(width=2)))
                    rsi_fig.add_hline(y=70, line_dash="dash", annotation_text="Overbought: 70")
                    rsi_fig.add_hline(y=30, line_dash="dash", annotation_text="Oversold: 30")
                    rsi_fig.update_layout(height=300, yaxis=dict(range=[0, 100]), yaxis_title="RSI")
                    st.plotly_chart(rsi_fig, use_container_width=True)
                with c2:
                    st.subheader("20-Day Annualized Volatility")
                    vol_fig = go.Figure()
                    vol_fig.add_trace(go.Scatter(x=analysis.index, y=analysis["20-Day Annualized Volatility"] * 100, name="Volatility", fill="tozeroy"))
                    vol_fig.add_hline(y=25, line_dash="dash", annotation_text="Medium threshold: 25%")
                    vol_fig.add_hline(y=40, line_dash="dash", annotation_text="High threshold: 40%")
                    vol_fig.update_layout(height=300, yaxis_title="Volatility (%)")
                    st.plotly_chart(vol_fig, use_container_width=True)

                st.subheader("Rule-Based Trading Recommendation")
                st.markdown(f"### **{recommendation}**")
                st.write(rationale)
                st.write(f"**Interpretation:** {stock_ticker} currently shows a **{trend.lower()}**. Its RSI is **{rsi_label.lower()}**, and its 20-day annualized volatility is classified as **{vol_label.lower()}**.")
                with st.expander("View latest calculation table"):
                    st.dataframe(analysis.tail(15).style.format({"Close": "${:,.2f}", "20-Day MA": "${:,.2f}", "50-Day MA": "${:,.2f}", "RSI (14)": "{:.2f}", "20-Day Annualized Volatility": "{:.2%}"}), use_container_width=True)
        except Exception as e:
            st.error(f"Unable to complete stock analysis: {e}")
    else:
        st.warning("Enter a valid ticker symbol to begin.")

with tab_portfolio:
    st.header("Part 2 — Portfolio Performance Dashboard")
    st.write("Starting portfolio: AAPL, MSFT, NVDA, AMZN, and GOOGL. The default allocation is equal-weighted.")
    st.subheader("Portfolio inputs")
    weight_cols = st.columns(5)
    default_weights = [20.0, 20.0, 20.0, 20.0, 20.0]
    weights = {}
    for i, ticker in enumerate(PORTFOLIO_TICKERS):
        with weight_cols[i]:
            weights[ticker] = st.number_input(f"{ticker} weight (%)", min_value=0.0, max_value=100.0, value=default_weights[i], step=1.0, key=f"weight_{ticker}")
    total_weight = sum(weights.values())
    st.caption(f"Total allocation: {total_weight:.1f}%")
    benchmark = st.text_input("Benchmark ticker", value=BENCHMARK).strip().upper()
    risk_free_rate = st.number_input("Annual risk-free rate (%) for Sharpe ratio", min_value=0.0, max_value=20.0, value=4.0, step=0.25) / 100

    if not np.isclose(total_weight, 100.0):
        st.warning("Portfolio weights must total exactly 100% before the portfolio calculations can run.")
    elif not benchmark:
        st.warning("Enter a benchmark ticker.")
    else:
        try:
            requested = tuple(PORTFOLIO_TICKERS + [benchmark])
            prices = download_prices(requested, "1y")
            missing = [t for t in requested if t not in prices.columns or prices[t].dropna().empty]
            if missing:
                st.error("No price data was returned for: " + ", ".join(missing))
            else:
                prices = prices.dropna(subset=requested, how="any")
                returns = prices.pct_change().dropna()
                weight_series = pd.Series({ticker: weights[ticker] / 100 for ticker in PORTFOLIO_TICKERS})
                stock_returns = returns[PORTFOLIO_TICKERS]
                portfolio_daily = stock_returns.mul(weight_series, axis=1).sum(axis=1)
                benchmark_daily = returns[benchmark]
                portfolio_growth = (1 + portfolio_daily).cumprod()
                benchmark_growth = (1 + benchmark_daily).cumprod()
                portfolio_total = float(portfolio_growth.iloc[-1] - 1)
                benchmark_total = float(benchmark_growth.iloc[-1] - 1)
                relative = portfolio_total - benchmark_total
                portfolio_vol = float(portfolio_daily.std(ddof=1) * np.sqrt(TRADING_DAYS))
                benchmark_vol = float(benchmark_daily.std(ddof=1) * np.sqrt(TRADING_DAYS))
                daily_rf = risk_free_rate / TRADING_DAYS
                portfolio_sharpe = float(((portfolio_daily.mean() - daily_rf) / portfolio_daily.std(ddof=1)) * np.sqrt(TRADING_DAYS)) if portfolio_daily.std(ddof=1) != 0 else np.nan
                benchmark_sharpe = float(((benchmark_daily.mean() - daily_rf) / benchmark_daily.std(ddof=1)) * np.sqrt(TRADING_DAYS)) if benchmark_daily.std(ddof=1) != 0 else np.nan

                st.caption(f"Data period: {prices.index[0].date()} through {prices.index[-1].date()} • {len(prices)} daily price observations")
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Portfolio total return", percent(portfolio_total))
                p2.metric(f"{benchmark} total return", percent(benchmark_total))
                p3.metric("Relative performance", f"{relative:+.2%}", help="Portfolio total return minus benchmark total return, in percentage points.")
                p4.metric("Portfolio Sharpe ratio", f"{portfolio_sharpe:.2f}" if pd.notna(portfolio_sharpe) else "N/A")

                st.subheader("Growth of $1")
                growth = pd.DataFrame({"Portfolio": portfolio_growth, benchmark: benchmark_growth})
                growth_fig = go.Figure()
                growth_fig.add_trace(go.Scatter(x=growth.index, y=growth["Portfolio"], name="Portfolio", line=dict(width=2)))
                growth_fig.add_trace(go.Scatter(x=growth.index, y=growth[benchmark], name=benchmark, line=dict(width=2)))
                growth_fig.update_layout(height=420, hovermode="x unified", yaxis_title="Growth of $1 invested")
                st.plotly_chart(growth_fig, use_container_width=True)

                st.subheader("Portfolio vs. Benchmark Risk and Return")
                comparison = pd.DataFrame({
                    "Metric": ["Total return", "Annualized volatility", "Sharpe ratio"],
                    "Portfolio": [portfolio_total, portfolio_vol, portfolio_sharpe],
                    benchmark: [benchmark_total, benchmark_vol, benchmark_sharpe],
                }).set_index("Metric")
                st.dataframe(comparison.style.format("{:.2%}", subset=pd.IndexSlice[["Total return", "Annualized volatility"], :]).format("{:.2f}", subset=pd.IndexSlice[["Sharpe ratio"], :]), use_container_width=True)

                st.subheader("Individual Stock Returns")
                individual = pd.DataFrame({
                    "Weight": weight_series,
                    "Total return": (1 + stock_returns).prod() - 1,
                    "Annualized volatility": stock_returns.std() * np.sqrt(TRADING_DAYS),
                })
                st.dataframe(individual.style.format({"Weight": "{:.1%}", "Total return": "{:.2%}", "Annualized volatility": "{:.2%}"}), use_container_width=True)

                st.subheader("Daily Returns")
                daily_table = pd.DataFrame({"Portfolio": portfolio_daily, benchmark: benchmark_daily})
                st.dataframe(daily_table.tail(10).style.format("{:.2%}"), use_container_width=True)

                if relative > 0:
                    performance_text = f"The portfolio outperformed {benchmark} by {relative:.2%} over the selected one-year period."
                elif relative < 0:
                    performance_text = f"The portfolio underperformed {benchmark} by {abs(relative):.2%} over the selected one-year period."
                else:
                    performance_text = f"The portfolio matched {benchmark} over the selected one-year period."
                risk_text = "The portfolio was more volatile than the benchmark." if portfolio_vol > benchmark_vol else "The portfolio was less volatile than or equally volatile to the benchmark."
                sharpe_text = "The portfolio had the higher Sharpe ratio, indicating stronger return per unit of measured risk." if portfolio_sharpe > benchmark_sharpe else "The benchmark had the higher Sharpe ratio, indicating stronger return per unit of measured risk."
                st.subheader("Portfolio Interpretation")
                st.write(performance_text)
                st.write(risk_text)
                st.write(sharpe_text)
                st.caption("Sharpe ratio = annualized average excess daily return divided by annualized daily-return standard deviation. The risk-free rate is an editable assumption.")
                with st.expander("View downloaded price data"):
                    st.dataframe(prices.tail(15).style.format("${:,.2f}"), use_container_width=True)
        except Exception as e:
            st.error(f"Unable to complete portfolio analysis: {e}")

with tab_method:
    st.header("Methodology and Definitions")
    st.markdown("""
    **Data source:** Yahoo Finance through the `yfinance` Python package. Prices use Yahoo Finance's adjusted historical closing-price series (`auto_adjust=True`).

    **Individual stock analysis**
    - 20-day moving average: mean of the latest 20 daily closing prices.
    - 50-day moving average: mean of the latest 50 daily closing prices.
    - Strong Uptrend: Current Price > 20-day MA > 50-day MA.
    - Strong Downtrend: Current Price < 20-day MA < 50-day MA.
    - Mixed Trend: any other moving-average relationship.
    - RSI: 14-day Relative Strength Index; above 70 = overbought, below 30 = oversold, otherwise neutral.
    - 20-day annualized volatility: rolling 20-day standard deviation of daily returns × √252.
    - Volatility classification: High > 40%; Medium > 25%; Low ≤ 25%.

    **Rule-based recommendation used in this app**
    - Buy: Strong Uptrend, Neutral RSI, and volatility is not High.
    - Sell: Strong Downtrend or Overbought RSI.
    - Hold: all other combinations.

    This explicit rule is a simple interpretation framework for the class project. It is not a universal trading rule.

    **Portfolio analysis**
    - Daily stock return: percentage change in adjusted closing price.
    - Portfolio daily return: sum of each stock's daily return multiplied by its portfolio weight.
    - Total return: cumulative growth over the downloaded period minus 1.
    - Annualized volatility: standard deviation of daily returns × √252.
    - Sharpe ratio: (average daily portfolio return − daily risk-free rate) ÷ daily standard deviation × √252.
    - Relative performance: portfolio total return − benchmark total return.

    **Important assumptions:** The portfolio is rebalanced to its stated weights each day for the weighted daily-return calculation. The analysis excludes taxes, trading costs, and slippage. Historical performance does not guarantee future results.
    """)
    st.caption("For the assignment, explain the actual results displayed by the app on the day you demonstrate it.")
