# ─────────────────────────────────────────────────────────────────────────────
# Project: Crypto Data Middleware — Binance (USD-M Futures, USDT)
# Purpose: Fetch Binance market data + indicators and return pure JSON per symbol
# Notes: Efficient (requests.Session), retries, timezone America/La_Paz (GMT-4)
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import FastAPI, Query
from pydantic import BaseModel
import os, time
import requests
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from zoneinfo import ZoneInfo

# ── Config ───────────────────────────────────────────────────────────────────
load_dotenv()

BINANCE_BASE = "https://fapi.binance.com"
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "")
DEFAULT_SYMBOL = os.getenv("DEFAULT_SYMBOL", "BTCUSDT")
LOCAL_TZ = ZoneInfo("America/La_Paz")  # GMT-4 Bolivia

HEADERS = {"X-MBX-APIKEY": BINANCE_API_KEY} if BINANCE_API_KEY else {}

app = FastAPI(title="Crypto Data Middleware — Binance", version="2.2.0")

# Keep-alive session
_session = requests.Session()

# ── HTTP util (con reintentos suaves) ────────────────────────────────────────
def http_get(url, params=None, headers=None, timeout=20, retries=3, backoff=0.6):
    last_err = None
    for i in range(retries):
        try:
            r = _session.get(url, params=params, headers=headers or {}, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            last_err = e
            # errores transitorios típicos de red/5xx
            time.sleep(backoff * (2 ** i))
    raise last_err

# ── Binance (público) ────────────────────────────────────────────────────────
def get_klines(symbol: str, interval: str, limit: int = 500, tz: ZoneInfo | None = None):
    url = f"{BINANCE_BASE}/fapi/v1/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    raw = http_get(url, params=params, headers=HEADERS)
    cols = ["openTime","open","high","low","close","volume","closeTime","qav","numTrades","takerBase","takerQuote","ignore"]
    df = pd.DataFrame(raw, columns=cols)

    # Timestamps en UTC → convertir a zona local
    df.index = pd.to_datetime(df["openTime"], unit="ms", utc=True)
    if tz:
        df.index = df.index.tz_convert(tz)

    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    return df

def get_premium_index(symbol: str):
    url = f"{BINANCE_BASE}/fapi/v1/premiumIndex"
    return http_get(url, params={"symbol": symbol}, headers=HEADERS)

def get_open_interest(symbol: str):
    url = f"{BINANCE_BASE}/fapi/v1/openInterest"
    return http_get(url, params={"symbol": symbol}, headers=HEADERS)

def get_ticker_24h(symbol: str):
    url = f"{BINANCE_BASE}/fapi/v1/ticker/24hr"
    return http_get(url, params={"symbol": symbol}, headers=HEADERS)

# ── Indicators (vectorizados) ────────────────────────────────────────────────
def ema(s: pd.Series, n: int): 
    return s.ewm(span=n, adjust=False).mean()

def atr(df: pd.DataFrame, n: int = 14):
    hl = df['high'] - df['low']
    hc = (df['high'] - df['close'].shift()).abs()
    lc = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def rsi(s: pd.Series, n: int = 14):
    d = s.diff()
    up, down = d.clip(lower=0), -d.clip(upper=0)
    ma_up = up.ewm(span=n, adjust=False).mean()
    ma_down = down.ewm(span=n, adjust=False).mean()
    rs = ma_up / (ma_down.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def macd(s: pd.Series, fast=12, slow=26, signal=9):
    f = s.ewm(span=fast, adjust=False).mean()
    l = s.ewm(span=slow, adjust=False).mean()
    line = f - l
    sig = line.ewm(span=signal, adjust=False).mean()
    hist = line - sig
    return line, sig, hist

def bbands(s: pd.Series, n: int = 20, k: float = 2.0):
    m = s.rolling(n).mean()
    sd = s.rolling(n).std(ddof=0)
    up = m + k * sd
    dn = m - k * sd
    width = (up - dn) / m
    return up, m, dn, width

def obv(close: pd.Series, vol: pd.Series):
    direction = np.sign(close.diff().fillna(0))
    return (direction * vol).fillna(0).cumsum()

# ── Timeframes requeridos ────────────────────────────────────────────────────
TF_MAP = ["15m", "1h", "4h", "12h", "1d", "3d", "1w"]

# ── Ensamblado de datos ──────────────────────────────────────────────────────
def summarize_symbol(symbol: str, tz: ZoneInfo = LOCAL_TZ):
    out = {"symbol": symbol, "timezone": "America/La_Paz", "snapshots": {}, "meta": {}}
    for tf in TF_MAP:
        df = get_klines(symbol, tf, 500, tz=tz)

        # Indicadores
        df['EMA9']   = ema(df['close'], 9)
        df['EMA20']  = ema(df['close'], 20)
        df['EMA50']  = ema(df['close'], 50)
        df['EMA200'] = ema(df['close'], 200)
        up, mid, dn, width = bbands(df['close'], 20, 2)
        df['BB_mid']   = mid
        df['BB_width'] = width
        df['ATR14']    = atr(df, 14)
        df['RSI6']     = rsi(df['close'], 6)
        df['RSI12']    = rsi(df['close'], 12)
        df['RSI24']    = rsi(df['close'], 24)
        _, _, hist     = macd(df['close'])
        df['MACD_hist'] = hist
        df['VolMA5']   = df['volume'].rolling(5).mean()
        df['VolMA10']  = df['volume'].rolling(10).mean()
        df['OBV']      = obv(df['close'], df['volume'])

        last = df.iloc[-1]
        prev = df.iloc[-5] if len(df) > 5 else df.iloc[-1]
        obv_slope = float(last['OBV'] - prev['OBV'])

        out['snapshots'][tf] = {
            "time": str(df.index[-1]),  # en America/La_Paz
            "close": float(last['close']),
            "ema": {
                "ema9": float(last['EMA9']),
                "ema20": float(last['EMA20']),
                "ema50": float(last['EMA50']),
                "ema200": float(last['EMA200'])
            },
            "bb": {
                "mid": float(last['BB_mid']),
                "width": float(last['BB_width']) if not np.isnan(last['BB_width']) else None
            },
            "atr14": float(last['ATR14']) if not np.isnan(last['ATR14']) else None,
            "rsi": {
                "rsi6": float(last['RSI6']),
                "rsi12": float(last['RSI12']),
                "rsi24": float(last['RSI24'])
            },
            "macd_hist": float(last['MACD_hist']),
            "volume": float(last['volume']),
            "vol_ma": {"ma5": float(last['VolMA5']), "ma10": float(last['VolMA10'])},
            "obv_slope": obv_slope
        }

    # Meta (precio mark, funding, OI, 24h)
    try:
        prem = get_premium_index(symbol)
        out['meta']['markPrice'] = float(prem.get('markPrice') or prem.get('price'))
        out['meta']['lastFundingRate'] = float(prem.get('lastFundingRate')) if prem.get('lastFundingRate') else None
    except Exception as e:
        out['meta']['markPrice_error'] = str(e)

    try:
        oi = get_open_interest(symbol)
        out['meta']['openInterest'] = float(oi.get('openInterest', 0))
    except Exception as e:
        out['meta']['openInterest_error'] = str(e)

    try:
        t24 = get_ticker_24h(symbol)
        out['meta']['highPrice'] = float(t24.get('highPrice'))
        out['meta']['lowPrice'] = float(t24.get('lowPrice'))
        out['meta']['priceChangePercent'] = float(t24.get('priceChangePercent'))
    except Exception as e:
        out['meta']['ticker24h_error'] = str(e)

    return out

# ── Esquema de respuesta (opcional, tipado) ──────────────────────────────────
class DataResponse(BaseModel):
    symbol: str
    timezone: str
    snapshots: dict
    meta: dict

# ── Rutas ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"ok": True, "tz": "America/La_Paz"}

# Genérico: /fetch?symbol=BTCUSDT
@app.get("/fetch", response_model=DataResponse)
def fetch(symbol: str = Query(DEFAULT_SYMBOL)):
    return summarize_symbol(symbol.upper())

# Atajos fijos para copiar rápido (BTC/ETH/BNB/XRP):
@app.get("/fetch/btcusdt", response_model=DataResponse)
def fetch_btc():
    return summarize_symbol("BTCUSDT")

@app.get("/fetch/ethusdt", response_model=DataResponse)
def fetch_eth():
    return summarize_symbol("ETHUSDT")

@app.get("/fetch/bnbusdt", response_model=DataResponse)
def fetch_bnb():
    return summarize_symbol("BNBUSDT")

@app.get("/fetch/xrpusdt", response_model=DataResponse)
def fetch_xrp():
    return summarize_symbol("XRPUSDT")

# ───────────────────────── END OF FILE ───────────────────────────────────────
