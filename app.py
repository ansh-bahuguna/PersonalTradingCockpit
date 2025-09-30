# app.py
# A single-screen finance dashboard: price chart, insider, news, sector status, earnings.
# Notes:
# - Uses yfinance for prices.
# - Uses finvizfinance for news/insider/groups/earnings (unofficial; handle with care).
# - Adds caching+retry for resilience; minimal pydantic validation on scraped rows.

import os
from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import requests_cache
from pydantic import BaseModel, Field, ValidationError

# ---- finvizfinance imports (per upstream docs) ----
# Insider API: https://finvizfinance.readthedocs.io/en/latest/insider.html
from finvizfinance.insider import Insider
# News API: historical docs show News.getNews(); newer versions expose News().get_news()
# We call both with fallback for compatibility.
from finvizfinance.news import News
# Groups (sectors/industry) and Earnings docs:
# https://finvizfinance.readthedocs.io/en/stable/earnings.html
from finvizfinance.groups import Groups
from finvizfinance.earnings import Earnings

# ------------------------------------------------------------------------------
# App config
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Finance Cockpit",
    page_icon="📈",
    layout="wide",
)

# Enable cached HTTP with a short TTL to be respectful & fast
requests_cache.install_cache("finviz_cache", expire_after=300)  # 5 minutes

# ------------------------------------------------------------------------------
# Utilities: retry wrappers (for brittle HTML-backed endpoints)
# ------------------------------------------------------------------------------

class FetchError(Exception):
    pass

@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.8, min=1, max=8),
    retry=retry_if_exception_type((FetchError, ConnectionError, TimeoutError)),
)
def _safe_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        raise FetchError(str(e)) from e


# ------------------------------------------------------------------------------
# Validation models (defensive typing on scraped tables)
# ------------------------------------------------------------------------------

class InsiderRow(BaseModel):
    Ticker: str = Field(..., min_length=1)
    Owner: Optional[str] = None
    Relationship: Optional[str] = None
    Date: str
    Transaction: Optional[str] = None
    Cost: Optional[str] = None
    Shares: Optional[str] = None
    Value: Optional[str] = None

class NewsRow(BaseModel):
    date: str
    time: Optional[str] = None
    title: str
    link: Optional[str] = None
    source: Optional[str] = None


# ------------------------------------------------------------------------------
# Data fetchers
# ------------------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def get_price_history(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=False)
    if df.empty:
        raise FetchError(f"No price data for {ticker}")
    df = df.reset_index().rename(columns=str.title)
    # Ensure required columns
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col not in df.columns:
            raise FetchError(f"Missing column {col} in price data for {ticker}")
    return df


@st.cache_data(ttl=300, show_spinner=False)
def get_news_df(ticker: Optional[str] = None) -> pd.DataFrame:
    # Try new interface
    try:
        news = _safe_call(News, ticker=ticker) if ticker else _safe_call(News)
        try:
            out = _safe_call(news.get_news)
        except Exception:
            # legacy name
            out = _safe_call(news.getNews)
    except Exception as e:
        raise FetchError(f"News fetch failed: {e}")

    # The library may return dict with 'news' and/or a DataFrame; normalize
    if isinstance(out, dict) and "news" in out:
        df = out["news"]
    elif isinstance(out, pd.DataFrame):
        df = out
    else:
        # Best effort
        df = pd.DataFrame(out)

    # Standardize columns we care about
    cols = {c.lower(): c for c in df.columns}
    # Try to map commonly seen fields
    rename_map = {}
    for c in df.columns:
        lc = c.lower()
        if lc in {"date", "datetime"}:
            rename_map[c] = "date"
        elif lc in {"time"}:
            rename_map[c] = "time"
        elif lc in {"title", "headline"}:
            rename_map[c] = "title"
        elif lc in {"link", "url"}:
            rename_map[c] = "link"
        elif lc in {"source"}:
            rename_map[c] = "source"
    df = df.rename(columns=rename_map)
    # Validate rows lightly
    rows = []
    for _, r in df.iterrows():
        try:
            rows.append(NewsRow(**{k: r.get(k) for k in ["date", "time", "title", "link", "source"]}).model_dump())
        except ValidationError:
            continue
    return pd.DataFrame(rows)


@st.cache_data(ttl=300, show_spinner=False)
def get_insider_table(option: str = "latest") -> pd.DataFrame:
    # option examples: 'latest', 'latest buys', 'latest sales', 'top week', 'top owner trade', ...
    finsider = _safe_call(Insider, option=option)
    df = _safe_call(finsider.get_insider)
    # Validate minimally
    rows = []
    for _, r in df.iterrows():
        try:
            rows.append(InsiderRow(**{k: r.get(k, None) for k in InsiderRow.model_fields}).model_dump())
        except ValidationError:
            continue
    return pd.DataFrame(rows)


@st.cache_data(ttl=600, show_spinner=False)
def get_sector_performance() -> pd.DataFrame:
    # Groups: sector/industry performance tables
    groups = _safe_call(Groups)
    # The library exposes e.g. performance() / overview(); use performance
    try:
        df = _safe_call(groups.performance)
    except Exception:
        # Some versions use get_performance(); fallback
        df = _safe_call(groups.get_performance)
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise FetchError("Sector performance fetch failed")
    return df


@st.cache_data(ttl=900, show_spinner=False)
def get_earnings(period: str = "This Week") -> pd.DataFrame:
    # period in: 'This Week', 'Next Week', 'Previous Week', 'This Month'
    earn = _safe_call(Earnings, period=period)
    # Earnings() returns a mapping of {date: DataFrame}; flatten to one DF with a Date column
    try:
        parts = []
        dfmap = _safe_call(earn.screener_view) if hasattr(earn, "screener_view") else None
        if dfmap is None:
            dfmap = _safe_call(earn.partition_output) if hasattr(earn, "partition_output") else _safe_call(earn.partition_df)
    except Exception:
        dfmap = None

    if isinstance(dfmap, dict) and dfmap:
        for d, sub in dfmap.items():
            sub = sub.copy()
            sub["EarningsDate"] = pd.to_datetime(d).date() if isinstance(d, str) else d
            parts.append(sub)
        df = pd.concat(parts, ignore_index=True)
    else:
        # fallback: some versions expose get_earnings()
        try:
            df = _safe_call(earn.get_earnings)
        except Exception as e:
            raise FetchError(f"Earnings fetch failed: {e}")
    # best-effort normalize
    if "Ticker" not in df.columns and "ticker" in [c.lower() for c in df.columns]:
        df = df.rename(columns={c: "Ticker" for c in df.columns if c.lower() == "ticker"})
    return df


# ------------------------------------------------------------------------------
# Charts
# ------------------------------------------------------------------------------

def plot_candles(df: pd.DataFrame, title: str = ""):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["Date"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="OHLC",
    ))
    # Moving averages
    for win in (20, 50, 200):
        if len(df) >= win:
            fig.add_trace(go.Scatter(
                x=df["Date"],
                y=df["Close"].rolling(win).mean(),
                mode="lines",
                name=f"SMA{win}"
            ))
    # Volume (secondary y)
    fig.add_trace(go.Bar(x=df["Date"], y=df["Volume"], name="Volume", opacity=0.25, yaxis="y2"))

    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=40, b=10),
        height=520,
        yaxis=dict(title="Price"),
        yaxis2=dict(overlaying="y", side="right", showgrid=False, title="Volume", rangemode="tozero"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ------------------------------------------------------------------------------
# UI
# ------------------------------------------------------------------------------

st.title("📈 Finance Cockpit — One Screen")

with st.sidebar:
    st.subheader("Settings")
    default_ticker = st.text_input("Ticker (US)", value="MSFT").upper().strip()
    period = st.selectbox("History Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "max"], index=2)
    interval = st.selectbox("Interval", ["1d", "1h", "30m", "15m"], index=0)
    earnings_window = st.selectbox("Earnings Window", ["This Week", "Next Week", "Previous Week", "This Month"], index=0)
    insider_view = st.selectbox("Insider View", ["latest", "latest buys", "latest sales", "top week", "top owner trade"], index=0)
    st.caption("Data from Yahoo Finance (prices) and Finviz via finvizfinance (insider/news/sector/earnings).")

# Row 1: Price chart (full width)
col = st.container()
try:
    px = get_price_history(default_ticker, period=period, interval=interval)
    col.plotly_chart(plot_candles(px, f"{default_ticker} — {period} / {interval}"), use_container_width=True)
except Exception as e:
    col.error(f"Price chart error: {e}")

# Row 2: 4 columns: Insider | News | Sector Status | Earnings
c1, c2, c3, c4 = st.columns([1.1, 1.3, 1.1, 1.5], gap="small")

with c1:
    st.subheader("Insider")
    try:
        insider_df = get_insider_table(option=insider_view)
        if default_ticker:
            filtered = insider_df[insider_df["Ticker"].str.upper() == default_ticker]
            st.caption(f"Filtered to {default_ticker} (showing top 10 if any)")
            st.dataframe(filtered.head(10), use_container_width=True, height=300)
            if filtered.empty:
                st.caption("No recent insider rows for this ticker in selected view.")
        else:
            st.dataframe(insider_df.head(15), use_container_width=True, height=300)
    except Exception as e:
        st.error(f"Insider fetch error: {e}")

with c2:
    st.subheader("News")
    try:
        news_df = get_news_df(ticker=default_ticker)
        if not news_df.empty and {"date", "title"}.issubset(news_df.columns):
            # Show latest 10
            for i, row in news_df.head(10).iterrows():
                title = row.get("title", "")
                src = f" — {row.get('source')}" if row.get("source") else ""
                dt = f"{row.get('date')} {row.get('time') or ''}".strip()
                link = row.get("link")
                if link:
                    st.markdown(f"- [{title}]({link})  \n  <span style='color:gray;font-size:12px'>{dt}{src}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"- {title}  \n  <span style='color:gray;font-size:12px'>{dt}{src}</span>", unsafe_allow_html=True)
        else:
            st.caption("No news found.")
    except Exception as e:
        st.error(f"News fetch error: {e}")

with c3:
    st.subheader("Sectors")
    try:
        sect = get_sector_performance()
        # Display a compact performance table (Finviz groups usually include multiple timeframes)
        show_cols = [c for c in sect.columns if any(k in c.lower() for k in ["sector", "1", "week", "month", "ytd", "year"])]
        if "Sector" in sect.columns:
            sect = sect.sort_values(by=sect.columns[1], ascending=False)
        st.dataframe(sect[show_cols].head(11), use_container_width=True, height=300)
    except Exception as e:
        st.error(f"Sectors fetch error: {e}")

with c4:
    st.subheader("Earnings")
    try:
        earn = get_earnings(earnings_window)
        # Filter to ticker if present
        if "Ticker" in earn.columns:
            if default_ticker:
                earn = earn[earn["Ticker"].str.upper() == default_ticker]
        # Compact view
        keep = [c for c in earn.columns if c.lower() in {"ticker","company","time","eps","eps est","revenue","revenue est","earningsdate"} or "Date" in c]
        if not keep:
            keep = earn.columns[:6]
        st.dataframe(earn[keep].head(20), use_container_width=True, height=300)
    except Exception as e:
        st.error(f"Earnings fetch error: {e}")

# Footer
st.markdown(
    "<hr/><div style='font-size:12px;color:gray'>"
    "Prices via Yahoo Finance. Insider/News/Sectors/Earnings via finvizfinance (unofficial). "
    "Use responsibly; add your own data source keys if you extend this.</div>",
    unsafe_allow_html=True
)
