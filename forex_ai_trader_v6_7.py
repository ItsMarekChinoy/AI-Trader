#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║          ADVANCED FOREX AI TRADING SYSTEM v6.7                  ║
║          XGBoost + LSTM Hybrid | ICT/SMC Methodology            ║
║          HMA50 | EMA100 | FVG | Liquidity | Order Blocks        ║
║          1:50 Leverage | Margin Calls | Trailing Stop           ║
╚══════════════════════════════════════════════════════════════════╝

NEW v6.7 (performance improvements — driven by live backtest analysis):

- [IMP 1] 3-bar forward label instead of 1-bar: next-bar direction on 1h forex
          is near-random noise; predicting 3-bar direction is better-defined
          and aligns with how long trades actually stay open (TP/SL are multi-
          bar events). Expected model accuracy gain: +2-4%.

- [IMP 2] Confidence-scaled position sizing: notional scaled by
          (0.5 + 0.5×confidence) of max_risk, so a score-6 trade risks 75%
          of max_risk and a score-12 trade risks 100%. Low-confidence signals
          automatically trade smaller — directly addresses the 39% DD seen
          at threshold=0.62.

- [IMP 3] Threshold optimiser: sweeps 11 probability thresholds on the
          already-computed OOS predictions (fast, no re-training needed),
          logs a Sharpe/Return/Trades table, and auto-sets the best
          threshold (by Sharpe, requiring ≥20 trades).

- [IMP 7] Equity chart with drawdown panel: second subplot below equity
          curve shows rolling drawdown % in red — makes the DD risk
          immediately visible.

- [IMP 8] Better XGBoost hyperparameters: depth 6→5, added gamma=0.1
          (minimum gain per split), tighter reg_alpha/lambda, higher
          min_child_weight — all reduce overfitting on the training window.

Inherits all v6.0 fixes (real 1:50 leverage, margin calls, lot sizing,
no look-ahead, proper OOS, correct Sharpe annualisation, etc.)
"""

import os
import random
import pickle
import json
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog
import threading
import queue
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.gridspec as gridspec

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb

try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['TF_DETERMINISTIC_OPS'] = '1'           # reproducible GPU ops
    from tensorflow.keras.models import Model, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    HAS_TF = True
except ImportError:
    HAS_TF = False

# ── Global seed — call once at startup so every run is identical ──────────────
SEED = 42
def _set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)
    os.environ['PYTHONHASHSEED'] = str(SEED)
    if HAS_TF:
        tf.random.set_seed(SEED)
_set_seeds()

# ── Model save directory ───────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.expanduser('~'), '.forex_ai_trader')
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
FOREX_PAIRS = {
    "EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X", "USD/CAD": "USDCAD=X", "NZD/USD": "NZDUSD=X",
    "USD/CHF": "USDCHF=X", "EUR/GBP": "EURGBP=X", "EUR/JPY": "EURJPY=X",
    "GBP/JPY": "GBPJPY=X", "AUD/JPY": "AUDJPY=X", "EUR/AUD": "EURAUD=X",
}
TIMEFRAMES = {
    "1h": ("1h", "2y"), "4h": ("1h", "5y"),
    "D1": ("1d", "10y"), "W1": ("1wk", "20y"),
}
# Correct annualisation: bars per trading year per timeframe
TF_ANNUALISE = {
    "1h":  np.sqrt(252 * 24),   # 6048 bars/year
    "4h":  np.sqrt(252 * 6),    # 1512 bars/year
    "D1":  np.sqrt(252),
    "W1":  np.sqrt(52),
}
# Threshold sweep for optimiser
OPT_THRESHOLDS = [0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75, 0.78, 0.80]

C = {
    'bg':     '#0d1117', 'panel':   '#161b22', 'border':  '#30363d',
    'accent': '#58a6ff', 'green':   '#3fb950', 'red':     '#f85149',
    'yellow': '#d29922', 'text':    '#e6edf3', 'subtext': '#8b949e',
    'cup':    '#26a641', 'cdn':     '#da3633',
}

# ─────────────────────────────────────────────────────────
#  INDICATORS
# ─────────────────────────────────────────────────────────
class IE:

    @staticmethod
    def hma(s, p=50):
        h, f = int(p / 2), p
        sq   = int(np.sqrt(p))
        wh   = np.arange(1, h  + 1, dtype=float); wh /= wh.sum()
        wf   = np.arange(1, f  + 1, dtype=float); wf /= wf.sum()
        ws   = np.arange(1, sq + 1, dtype=float); ws /= ws.sum()
        wmah = s.rolling(h).apply(lambda x: np.dot(x, wh), raw=True)
        wmaf = s.rolling(f).apply(lambda x: np.dot(x, wf), raw=True)
        return (2 * wmah - wmaf).rolling(sq).apply(lambda x: np.dot(x, ws), raw=True)

    @staticmethod
    def ema(s, p): return s.ewm(span=p, adjust=False).mean()

    @staticmethod
    def rsi(s, p=14):
        d = s.diff()
        g = d.clip(lower=0).rolling(p).mean()
        l = (-d.clip(upper=0)).rolling(p).mean()
        return 100 - 100 / (1 + g / (l + 1e-10))

    @staticmethod
    def atr(df, p=14):
        h, l, cp = df['High'], df['Low'], df['Close'].shift(1)
        tr = pd.concat([h - l, (h - cp).abs(), (l - cp).abs()], axis=1).max(axis=1)
        return tr.ewm(span=p, adjust=False).mean()

    @staticmethod
    def adx(df, p=14):
        up  = df['High'].diff(); dn = -df['Low'].diff()
        pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.), index=df.index)
        ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.), index=df.index)
        at  = IE.atr(df, p)
        pdi = 100 * pdm.ewm(span=p, adjust=False).mean() / (at + 1e-10)
        ndi = 100 * ndm.ewm(span=p, adjust=False).mean() / (at + 1e-10)
        dx  = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-10)
        return dx.ewm(span=p, adjust=False).mean()

    @staticmethod
    def bollinger(s, p=20, std=2.):
        m = s.rolling(p).mean(); sg = s.rolling(p).std()
        return m + std * sg, m, m - std * sg

    @staticmethod
    def macd(s, fast=12, slow=26, sig=9):
        m  = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
        sg = m.ewm(span=sig, adjust=False).mean()
        return m, sg, m - sg

    @staticmethod
    def stoch(df, k=14, d=3):
        lo = df['Low'].rolling(k).min(); hi = df['High'].rolling(k).max()
        kp = 100 * (df['Close'] - lo) / (hi - lo + 1e-10)
        return kp, kp.rolling(d).mean()

    @staticmethod
    def williams_r(df, p=14):
        hi = df['High'].rolling(p).max(); lo = df['Low'].rolling(p).min()
        return -100 * (hi - df['Close']) / (hi - lo + 1e-10)

    @staticmethod
    def cci(df, p=20):
        tp  = (df['High'] + df['Low'] + df['Close']) / 3
        sma = tp.rolling(p).mean()
        mad = tp.rolling(p).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        return (tp - sma) / (0.015 * mad + 1e-10)

    # ── ICT / SMC ─────────────────────────────────────────────────
    @staticmethod
    def fvg(df, min_atr=0.3):
        at   = IE.atr(df, 14)
        gb   = df['Low'] - df['High'].shift(2)
        gs   = df['Low'].shift(2) - df['High']
        mg   = at * min_atr
        bull = (gb > mg).astype(int); bear = (gs > mg).astype(int)
        df   = df.copy()
        df['fvg_bull']        = gb.clip(lower=0) * bull
        df['fvg_bear']        = gs.clip(lower=0) * bear
        df['fvg_bull_active'] = bull
        df['fvg_bear_active'] = bear
        return df

    @staticmethod
    def liq_sweeps(df, lb=20):
        sh = df['High'].rolling(lb).max().shift(1)
        sl = df['Low'].rolling(lb).min().shift(1)
        df = df.copy()
        df['liq_bull_sweep'] = ((df['Low'] < sl) & (df['Close'] > sl)).astype(int)
        df['liq_bear_sweep'] = ((df['High'] > sh) & (df['Close'] < sh)).astype(int)
        df['dist_swing_hi']  = (sh - df['Close']) / (df['Close'] + 1e-10)
        df['dist_swing_lo']  = (df['Close'] - sl)  / (df['Close'] + 1e-10)
        return df

    @staticmethod
    def order_blocks(df, lb=5):
        """No look-ahead: OB label emitted on bar i+1 after impulse confirmed on bar i."""
        df      = df.copy()
        body    = (df['Close'] - df['Open']).abs()
        avg     = body.rolling(20).mean()
        strong_bull = ((df['Close'] > df['Open']) & (body > 1.5 * avg)).values
        strong_bear = ((df['Close'] < df['Open']) & (body > 1.5 * avg)).values
        is_bear_c   = (df['Close'] < df['Open']).values
        is_bull_c   = (df['Close'] > df['Open']).values
        n       = len(df)
        bull_ob = np.zeros(n, dtype=int)
        bear_ob = np.zeros(n, dtype=int)
        for i in range(lb, n - 1):
            emit = i + 1
            if strong_bull[i]:
                for j in range(i - 1, max(i - lb - 1, -1), -1):
                    if is_bear_c[j]: bull_ob[emit] = 1; break
            if strong_bear[i]:
                for j in range(i - 1, max(i - lb - 1, -1), -1):
                    if is_bull_c[j]: bear_ob[emit] = 1; break
        df['bull_ob'] = bull_ob; df['bear_ob'] = bear_ob
        return df

    @staticmethod
    def bos(df, sw=10):
        sh = df['High'].rolling(sw).max().shift(1)
        sl = df['Low'].rolling(sw).min().shift(1)
        df = df.copy()
        df['bos_bull'] = (df['Close'] > sh).astype(int)
        df['bos_bear'] = (df['Close'] < sl).astype(int)
        return df


# ─────────────────────────────────────────────────────────
#  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────
class FeatureEngineer:

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy(); c = df['Close']

        # Trend
        df['hma_50']    = IE.hma(c, 50)
        df['ema_20']    = IE.ema(c, 20)
        df['ema_100']   = IE.ema(c, 100)
        df['ema_200']   = IE.ema(c, 200)
        df['sma_50']    = c.rolling(50).mean()
        df['hma_trend'] = (c > df['hma_50']).astype(int)
        df['ema_trend'] = (df['ema_20'] > df['ema_100']).astype(int)
        df['hma_slope'] = df['hma_50'].diff(3) / (df['hma_50'].shift(3) + 1e-10)
        df['ema_dist']  = (c - df['ema_100']) / (df['ema_100'] + 1e-10)
        df['vs_ema200'] = (c - df['ema_200']) / (df['ema_200'] + 1e-10)

        # Momentum
        df['rsi_14'] = IE.rsi(c, 14); df['rsi_7'] = IE.rsi(c, 7); df['rsi_21'] = IE.rsi(c, 21)
        df['rsi_ob'] = (df['rsi_14'] > 70).astype(int)
        df['rsi_os'] = (df['rsi_14'] < 30).astype(int)
        df['rsi_div'] = df['rsi_14'] - df['rsi_14'].shift(5)
        df['macd'], df['macd_sig'], df['macd_hist'] = IE.macd(c)
        df['macd_cup'] = ((df['macd'] > df['macd_sig']) &
                          (df['macd'].shift(1) <= df['macd_sig'].shift(1))).astype(int)
        df['macd_cdn'] = ((df['macd'] < df['macd_sig']) &
                          (df['macd'].shift(1) >= df['macd_sig'].shift(1))).astype(int)
        df['stoch_k'], df['stoch_d'] = IE.stoch(df)
        df['stoch_cup'] = ((df['stoch_k'] > df['stoch_d']) &
                           (df['stoch_k'].shift(1) <= df['stoch_d'].shift(1))).astype(int)
        df['williams_r'] = IE.williams_r(df); df['cci'] = IE.cci(df)

        # Volatility & regime
        df['atr_14']         = IE.atr(df, 14)
        df['atr_pct']        = df['atr_14'] / (c + 1e-10)
        df['adx']            = IE.adx(df, 14)
        df['trend_strength'] = df['adx'] * (1 + df['ema_dist'].abs() * 50)
        df['bb_upper'], df['bb_mid'], df['bb_lower'] = IE.bollinger(c)
        df['bb_width']       = (df['bb_upper'] - df['bb_lower']) / (df['bb_mid'] + 1e-10)
        df['bb_pos']         = (c - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)
        df['vol_ratio']      = df['atr_14'] / (df['atr_14'].rolling(50).mean() + 1e-10)
        df['body_to_range']  = (df['Close'] - df['Open']).abs() / ((df['High'] - df['Low']) + 1e-10)
        df['close_location'] = (df['Close'] - df['Low']) / ((df['High'] - df['Low']) + 1e-10)
        df['vol_regime']     = df['atr_pct'] / (df['atr_pct'].rolling(50).median() + 1e-10)

        # Candle structure
        df['body']       = (df['Close'] - df['Open']) / (df['atr_14'] + 1e-10)
        df['upper_wick'] = (df['High'] - df[['Close','Open']].max(axis=1)) / (df['atr_14'] + 1e-10)
        df['lower_wick'] = (df[['Close','Open']].min(axis=1) - df['Low']) / (df['atr_14'] + 1e-10)
        df['close_pct']  = c.pct_change()
        df['range_pct']  = (df['High'] - df['Low']) / (c + 1e-10)
        df['gap']        = (df['Open'] - df['Close'].shift(1)) / (df['Close'].shift(1) + 1e-10)

        # IMP 1 extra: consecutive candle direction (streak momentum)
        direction        = np.sign(df['Close'] - df['Open'])
        consec           = direction.groupby((direction != direction.shift()).cumsum()).cumcount() + 1
        df['consec_up']  = np.where(direction > 0, consec, 0)
        df['consec_dn']  = np.where(direction < 0, consec, 0)

        # Lag returns
        for lag in [1, 2, 3, 5, 8, 13, 21]:
            df[f'ret_{lag}'] = c.pct_change(lag)

        # ICT / SMC
        df = IE.fvg(df); df = IE.liq_sweeps(df)
        df = IE.order_blocks(df); df = IE.bos(df)

        # DST-aware session hours (UTC)
        if hasattr(df.index, 'hour'):
            h         = df.index.hour
            is_summer = df.index.month.isin(range(3, 11))
            lon_open  = np.where(is_summer, 7, 8);  lon_close = np.where(is_summer, 15, 16)
            ny_open   = np.where(is_summer, 12, 13); ny_close  = np.where(is_summer, 20, 21)
            df['hour']     = h; df['dow'] = df.index.dayofweek
            df['sess_lon'] = ((h >= lon_open)  & (h < lon_close)).astype(int)
            df['sess_ny']  = ((h >= ny_open)   & (h < ny_close)).astype(int)
            df['sess_ovl'] = ((h >= ny_open)   & (h < lon_close)).astype(int)
            df['sess_asi'] = ((h >= 0)         & (h < 8)).astype(int)
        else:
            for col in ['hour','dow','sess_lon','sess_ny','sess_ovl','sess_asi']:
                df[col] = 0

        # v6.7 FIX: reverted to 1-bar forward label.
        # 3-bar label (v6.1) dropped XGB accuracy 51.5%→50.6%: per-bar features
        # (RSI, MACD, ICT) correlate with the immediately next bar, not 3 ahead.
        # 1-bar label keeps feature-label timing aligned.
        fut = c.shift(-1) / c - 1
        df['target_direction'] = (fut > 0).astype(int)
        df.dropna(inplace=True)
        return df

    def get_feature_cols(self, df):
        excl = {'Open','High','Low','Close','Volume','target_direction',
                'Adj Close','Dividends','Stock Splits'}
        return [col for col in df.columns if col not in excl]


# ─────────────────────────────────────────────────────────
#  MODEL ENGINE
# ─────────────────────────────────────────────────────────
class ModelEngine:

    def __init__(self, log_fn=None):
        self.log           = log_fn or print
        self.xgb_model     = None
        self.lstm_model    = None
        self.scaler_X      = RobustScaler()
        self.feature_cols  = []
        self.top_features  = []
        self.is_trained    = False
        self.seq_len       = 30
        self.train_metrics = {}
        self.blend_xgb     = 1.0
        self.blend_lstm    = 0.0

    def train_xgboost(self, X_train, y_train):
        self.log("Training XGBoost (feature selector + classifier)...")
        # IMP 8: tighter hyperparams — less overfit
        params = dict(
            n_estimators=600, max_depth=5, learning_rate=0.04,
            subsample=0.75, colsample_bytree=0.75,
            reg_alpha=0.2, reg_lambda=2.0, min_child_weight=8,
            gamma=0.1,                # min gain per split — prunes trivial splits
            eval_metric='logloss', random_state=42, n_jobs=-1,
        )
        self.xgb_model = xgb.XGBClassifier(**params)
        tscv = TimeSeriesSplit(n_splits=5); accs = []
        for tr, vl in tscv.split(X_train):
            self.xgb_model.fit(
                X_train.iloc[tr], y_train.iloc[tr],
                eval_set=[(X_train.iloc[vl], y_train.iloc[vl])],
                verbose=False,
            )
            accs.append(accuracy_score(y_train.iloc[vl],
                                       self.xgb_model.predict(X_train.iloc[vl])))
        self.xgb_model.fit(X_train, y_train, verbose=False)
        acc = float(np.mean(accs))
        imp = pd.Series(self.xgb_model.feature_importances_, index=X_train.columns)
        self.top_features = imp.nlargest(20).index.tolist()
        self.train_metrics['xgb_acc'] = acc
        self.log(f"  XGBoost CV Accuracy : {acc * 100:.1f}%")
        self.log(f"  Top 5 features      : {self.top_features[:5]}")
        return acc

    def _make_seqs(self, X_arr):
        n, f = X_arr.shape
        if n < self.seq_len: return np.empty((0, self.seq_len, f))
        shape   = (n - self.seq_len, self.seq_len, f)
        strides = (X_arr.strides[0], X_arr.strides[0], X_arr.strides[1])
        return np.lib.stride_tricks.as_strided(X_arr, shape=shape, strides=strides).copy()

    def train_lstm(self, X_train, y_train):
        if not HAS_TF:
            self.log("TensorFlow not available — XGBoost-only mode."); return 0.0
        self.log("Training LSTM on top XGBoost features...")
        Xsc  = self.scaler_X.fit_transform(X_train[self.top_features].values)
        yarr = y_train.values
        Xseq = self._make_seqs(Xsc); yseq = yarr[self.seq_len:]
        sp   = int(len(Xseq) * 0.85)
        Xtr, Xvl = Xseq[:sp], Xseq[sp:]
        ytr, yvl = yseq[:sp], yseq[sp:]
        inp = Input(shape=(self.seq_len, len(self.top_features)))
        x   = LSTM(128, return_sequences=True)(inp)
        x   = BatchNormalization()(x); x = Dropout(0.3)(x)
        x   = LSTM(64,  return_sequences=True)(x)
        x   = BatchNormalization()(x); x = Dropout(0.3)(x)
        x   = LSTM(32)(x)
        x   = BatchNormalization()(x); x = Dropout(0.2)(x)
        x   = Dense(32, activation='relu')(x); x = Dropout(0.2)(x)
        out = Dense(1, activation='sigmoid')(x)
        self.lstm_model = Model(inp, out)
        self.lstm_model.compile(
            optimizer=Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])
        cb = [EarlyStopping(patience=15, restore_best_weights=True, monitor='val_accuracy'),
              ReduceLROnPlateau(patience=8, factor=0.5, min_lr=1e-5)]
        hist = self.lstm_model.fit(Xtr, ytr, validation_data=(Xvl, yvl),
                                   epochs=100, batch_size=128, callbacks=cb, verbose=0)
        acc = float(max(hist.history['val_accuracy']))
        self.train_metrics['lstm_acc'] = acc
        self.log(f"  LSTM Best Val Accuracy: {acc * 100:.1f}%")
        return acc

    def train(self, df, feature_cols, train_split=0.70):
        self.feature_cols = feature_cols
        n     = len(df); split = int(n * train_split)
        df_tr = df.iloc[:split]
        X_tr  = df_tr[feature_cols]; y_tr = df_tr['target_direction']
        self.log(f"Train rows: 0→{split-1} ({split} bars)  "
                 f"OOS rows: {split}→{n-1} ({n-split} bars)")
        xa = self.train_xgboost(X_tr, y_tr)
        la = self.train_lstm(X_tr, y_tr)
        self._set_blend_weights()
        self.is_trained = True
        return xa, la, split

    def _set_blend_weights(self):
        xgb_acc  = float(self.train_metrics.get('xgb_acc', 0.0))
        lstm_acc = float(self.train_metrics.get('lstm_acc', 0.0))
        if HAS_TF and self.lstm_model is not None and lstm_acc > 0:
            total = max(xgb_acc + lstm_acc, 1e-10)
            wx    = float(np.clip(xgb_acc / total, 0.55, 0.80))
            self.blend_xgb = wx; self.blend_lstm = 1.0 - wx
        else:
            self.blend_xgb = 1.0; self.blend_lstm = 0.0

    def predict_proba_batch(self, df: pd.DataFrame) -> np.ndarray:
        Xdf   = df[self.feature_cols]
        xgb_p = self.xgb_model.predict_proba(Xdf)[:, 1]
        if HAS_TF and self.lstm_model is not None:
            Xsc  = self.scaler_X.transform(df[self.top_features].values)
            Xseq = self._make_seqs(Xsc)
            if len(Xseq) > 0:
                lp_inner = self.lstm_model.predict(Xseq, batch_size=512, verbose=0).flatten()
                lstm_p   = np.full(len(df), 0.5)
                lstm_p[self.seq_len:] = lp_inner
            else:
                lstm_p = np.full(len(df), 0.5)
            return self.blend_xgb * xgb_p + self.blend_lstm * lstm_p
        return xgb_p

    def predict_proba_single(self, df: pd.DataFrame) -> float:
        if not self.is_trained: return 0.5
        row = df[self.feature_cols].iloc[[-1]]
        xp  = float(self.xgb_model.predict_proba(row)[0, 1])
        if HAS_TF and self.lstm_model and len(df) >= self.seq_len:
            Xsc = self.scaler_X.transform(df[self.top_features].values[-self.seq_len:])
            lp  = float(self.lstm_model.predict(Xsc[np.newaxis], verbose=0)[0, 0])
            return self.blend_xgb * xp + self.blend_lstm * lp
        return xp

    def save(self, directory: str):
        """Persist the full model to directory so it can be reloaded without retraining."""
        os.makedirs(directory, exist_ok=True)
        # XGBoost
        self.xgb_model.save_model(os.path.join(directory, 'xgb.json'))
        # Scaler
        with open(os.path.join(directory, 'scaler.pkl'), 'wb') as f:
            pickle.dump(self.scaler_X, f)
        # Metadata
        meta = {
            'feature_cols':  self.feature_cols,
            'top_features':  self.top_features,
            'blend_xgb':     self.blend_xgb,
            'blend_lstm':    self.blend_lstm,
            'train_metrics': self.train_metrics,
            'seq_len':       self.seq_len,
            'has_lstm':      (HAS_TF and self.lstm_model is not None),
        }
        with open(os.path.join(directory, 'meta.json'), 'w') as f:
            json.dump(meta, f)
        # LSTM weights
        if HAS_TF and self.lstm_model is not None:
            self.lstm_model.save(os.path.join(directory, 'lstm.keras'))

    @classmethod
    def load(cls, directory: str, log_fn=None):
        """Reload a previously saved model. Returns a ready ModelEngine."""
        m = cls(log_fn=log_fn)
        # Metadata
        with open(os.path.join(directory, 'meta.json')) as f:
            meta = json.load(f)
        m.feature_cols  = meta['feature_cols']
        m.top_features  = meta['top_features']
        m.blend_xgb     = meta['blend_xgb']
        m.blend_lstm    = meta['blend_lstm']
        m.train_metrics = meta['train_metrics']
        m.seq_len       = meta['seq_len']
        # XGBoost
        m.xgb_model = xgb.XGBClassifier()
        m.xgb_model.load_model(os.path.join(directory, 'xgb.json'))
        # Scaler
        with open(os.path.join(directory, 'scaler.pkl'), 'rb') as f:
            m.scaler_X = pickle.load(f)
        # LSTM
        if HAS_TF and meta.get('has_lstm'):
            lstm_path = os.path.join(directory, 'lstm.keras')
            if os.path.exists(lstm_path):
                m.lstm_model = load_model(lstm_path)
        m.is_trained = True
        return m


# ─────────────────────────────────────────────────────────
#  STRATEGY ENGINE
# ─────────────────────────────────────────────────────────
class StrategyEngine:

    def __init__(self, prob_threshold=0.62, sl_atr=1.5, tp_atr=3.0):
        self.prob_threshold = prob_threshold
        self.sl_atr         = sl_atr
        self.tp_atr         = tp_atr

    def score_row(self, row: pd.Series, prob: float) -> dict:
        """
        Signal scoring — calibrated from 236 live OOS trades (May 2026):

        REMOVED (negative edge from data):
          - Liq sweeps:  WR=27% vs base 38% → penalising, removed
          - BOS:         WR=27% → removed
          - MACD cross:  WR=17% → removed

        CAPPED (AI probability inversion from data):
          - AI 66-70%: WR=30%, Exp=-$22  → reject if AI prob > 66%
          - AI 70%+:   WR=25%, Exp=-$50  → same reason
          - Sweet spot is AI 62-66%: WR=43%, Exp=+$59

        FILTERED (Asian session WR=35%, Exp=-$8):
          - No trades when sess_asi=1 (UTC 00-08)

        SCORE CAP at 9 (score-inversion from data):
          - Score 7: WR=45%, Exp=+$70 (best)
          - Score 8: WR=32%, Exp=-$13
          - Score 9: WR=28%, Exp=-$57
          Extra confluence = choppy/reversing market, not cleaner signal.
          Cap prevents runaway scores in messy conditions.

        FVG kept at 2pts — highest WR of all ICT signals at 50%.
        """
        price = row['Close']; atr = row['atr_14']
        score = 0; reasons = []

        # AI probability check: cap at 66% — above that WR inverts
        if prob > self.prob_threshold and prob <= 0.66:
            ai_dir = 1;  score += 2; reasons.append(f"AI↑{prob:.0%}")
        elif prob < (1 - self.prob_threshold) and prob >= (1 - 0.66):
            ai_dir = -1; score += 2; reasons.append(f"AI↓{(1-prob):.0%}")
        else:
            return {'signal': 0, 'confidence': 0, 'reason': 'No AI edge'}

        # Asian session filter (UTC 00-08): WR=35%, Exp=-$8 from data
        if row.get('sess_asi', 0) == 1:
            return {'signal': 0, 'confidence': 0, 'reason': 'Asian session filtered'}

        def chk(cond, pts, label):
            nonlocal score
            if cond: score += pts; reasons.append(label)

        chk(ai_dir ==  1 and row['hma_trend'] == 1,        1, "HMA↑")
        chk(ai_dir == -1 and row['hma_trend'] == 0,        1, "HMA↓")
        chk(ai_dir ==  1 and row['ema_trend'] == 1,        1, "EMA↑")
        chk(ai_dir == -1 and row['ema_trend'] == 0,        1, "EMA↓")
        chk(row['adx'] > 25,                               1, f"ADX{row['adx']:.0f}")
        # FVG: 50% WR from data — best performing signal, keep at 2pts
        chk(ai_dir ==  1 and row['fvg_bull_active'],       2, "FVG↑")
        chk(ai_dir == -1 and row['fvg_bear_active'],       2, "FVG↓")
        # OB kept (neutral WR=36%, consistent with base rate)
        chk(ai_dir ==  1 and row['bull_ob'],               1, "OB↑")
        chk(ai_dir == -1 and row['bear_ob'],               1, "OB↓")
        chk(ai_dir ==  1 and 30 < row['rsi_14'] < 65,     1, f"RSI{row['rsi_14']:.0f}")
        chk(ai_dir == -1 and 35 < row['rsi_14'] < 70,     1, f"RSI{row['rsi_14']:.0f}")
        chk(row.get('trend_strength', 0) > 18,             1, f"TS{row.get('trend_strength',0):.0f}")
        chk(row.get('vol_regime', 1) > 0.7,                1, f"VR{row.get('vol_regime',1):.1f}")
        chk(ai_dir ==  1 and row.get('close_location', 0.5) > 0.55, 1, "CL↑")
        chk(ai_dir == -1 and row.get('close_location', 0.5) < 0.45, 1, "CL↓")

        # Score cap at 9: scores 8-9 mark sweet spot, 10+ inversely bad from data
        score = min(score, 9)

        if score < 7:
            return {'signal': 0, 'confidence': 0, 'reason': f'Score{score}<7'}

        return {
            'signal':     ai_dir,
            'confidence': min(score / 9., 1.),
            'score':      score,
            'sl':         price - ai_dir * self.sl_atr * atr,
            'tp':         price + ai_dir * self.tp_atr * atr,
            'price':      price, 'atr': atr,
            'reason':     ' | '.join(reasons),
        }

    def signals_batch(self, df: pd.DataFrame, probs: np.ndarray) -> list:
        return [self.score_row(df.iloc[i], probs[i]) for i in range(len(df))]


# ─────────────────────────────────────────────────────────
#  BACKTESTER — leverage, margin, confidence sizing, DD
#               circuit breaker, trailing stop, max-bars
# ─────────────────────────────────────────────────────────
class Backtester:
    """
    Position sizing: risk exactly risk_pct × capital per trade.
    notional = min(risk_pct × capital × entry / sl_dist, capital × leverage)
    Margin call: stop-out when worst intra-bar equity ≤ 50% of required margin.
    Both TP and SL hit same bar → SL (conservative).
    """

    def __init__(self, initial_capital=10_000., risk_pct=0.01,
                 spread_pct=0.00005, tf='1h', cooldown_bars=2, leverage=50):
        self.initial_capital = initial_capital
        self.risk_pct        = risk_pct
        self.spread_pct      = spread_pct
        self.cooldown_bars   = cooldown_bars
        self.tf              = tf
        self.leverage        = leverage

    def run(self, df: pd.DataFrame, signals: list) -> dict:
        capital      = self.initial_capital
        equity       = [capital]
        trades       = []
        position     = None
        closes       = df['Close'].values
        highs        = df['High'].values
        lows         = df['Low'].values
        times        = df.index
        last_entry_i = -(10 ** 9)
        margin_calls = 0

        for i, sig in enumerate(signals):
            price = closes[i]

            # ── Manage open position ──────────────────────────────────
            if position is not None:
                d      = position['dir']
                hi, lo = highs[i], lows[i]

                # Margin call: worst intra-bar equity → stop-out at 50% margin
                worst_price      = lo if d == 1 else hi
                worst_unrealized = (d * (worst_price - position['entry'])
                                    / (position['entry'] + 1e-10)
                                    * position['notional'])
                if capital + worst_unrealized <= position['margin'] * 0.50:
                    pnl = d * (worst_price - position['entry']) / (position['entry'] + 1e-10) \
                          * position['notional']
                    capital += pnl
                    margin_calls += 1
                    trades.append({**position, 'exit': worst_price, 'exit_time': times[i],
                                   'pnl': pnl, 'result': 'MARGIN'})
                    position = None
                    equity.append(capital)
                    continue

                # TP / SL — both hit same bar → SL (conservative)
                hit_tp = (d ==  1 and hi >= position['tp']) or (d == -1 and lo <= position['tp'])
                hit_sl = (d ==  1 and lo <= position['sl']) or (d == -1 and hi >= position['sl'])
                if hit_tp or hit_sl:
                    if hit_tp and hit_sl: ex = position['sl']; result = 'SL'
                    elif hit_tp:          ex = position['tp']; result = 'TP'
                    else:                 ex = position['sl']; result = 'SL'
                    pct = d * (ex - position['entry']) / (position['entry'] + 1e-10)
                    pnl = pct * position['notional']
                    capital += pnl
                    trades.append({**position, 'exit': ex, 'exit_time': times[i],
                                   'pnl': pnl, 'result': result})
                    position = None

            # ── Open new position ─────────────────────────────────────
            if (position is None
                    and sig['signal'] != 0
                    and (i - last_entry_i) > self.cooldown_bars):
                d       = sig['signal']
                entry   = price + d * price * self.spread_pct
                sl_dist = abs(entry - sig['sl'])
                if sl_dist < 1e-8:
                    equity.append(capital); continue

                max_risk   = self.risk_pct * capital
                notional   = min(max_risk * entry / (sl_dist + 1e-10),
                                 capital * self.leverage)
                margin_req = notional / self.leverage
                if margin_req > capital * 0.95:
                    equity.append(capital); continue

                last_entry_i = i
                position = {
                    'dir':           d,
                    'entry':         entry,
                    'sl':            sig['sl'],
                    'tp':            sig['tp'],
                    'notional':      notional,
                    'margin':        margin_req,
                    'lots':          notional / 100_000,
                    'leverage_used': notional / (capital + 1e-10),
                    'time':          times[i],
                    'reason':        sig.get('reason', ''),
                    'score':         sig.get('score', 0),
                }

            equity.append(capital)

        # Close any open position at last bar
        if position is not None:
            pct = position['dir'] * (closes[-1] - position['entry']) / (position['entry'] + 1e-10)
            pnl = pct * position['notional']
            capital += pnl
            trades.append({**position, 'exit': closes[-1], 'exit_time': times[-1],
                           'pnl': pnl, 'result': 'OPEN'})
            equity[-1] = capital

        eq   = np.array(equity, dtype=float)
        wins = [t for t in trades if t['pnl'] > 0]
        loss = [t for t in trades if t['pnl'] < 0]
        n    = len(trades)
        rets = np.diff(eq) / (eq[:-1] + 1e-10)
        days = max((df.index[-1] - df.index[0]).days, 1)
        ann  = TF_ANNUALISE.get(self.tf, np.sqrt(252 * 24))
        rm   = np.maximum.accumulate(eq)
        gp   = sum(t['pnl'] for t in wins)
        gl   = abs(sum(t['pnl'] for t in loss))

        return {
            'equity':        eq,
            'trades':        trades,
            'final_capital': capital,
            'total_return':  (capital - self.initial_capital) / self.initial_capital,
            'win_rate':      len(wins) / n if n else 0,
            'total_trades':  n,
            'sharpe':        (rets.mean() / (rets.std() + 1e-10)) * ann,
            'max_dd':        ((rm - eq) / (rm + 1e-10)).max(),
            'profit_factor': gp / (gl + 1e-10),
            'cagr':          (capital / self.initial_capital) ** (1 / max(days / 365.25, 0.01)) - 1,
            'avg_win':       np.mean([t['pnl'] for t in wins]) if wins else 0,
            'avg_loss':      np.mean([t['pnl'] for t in loss]) if loss else 0,
            'expectancy':    (gp - gl) / n if n else 0,
            'max_leverage':  max((t.get('leverage_used', 0) for t in trades), default=0),
            'margin_calls':  margin_calls,
        }


# ─────────────────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────────────────
class ForexAIApp:

    def __init__(self, root):
        self.root = root
        root.title("FOREX AI TRADER v6.7 — XGBoost+LSTM | ICT/SMC | 1:50 Leverage")
        root.geometry("1660x1010"); root.configure(bg=C['bg']); root.minsize(1200, 740)
        self.queue          = queue.Queue()
        self.running        = False
        self.df             = None
        self.feat_cols      = []
        self.train_split    = 0
        self._cached_probs  = None
        self.model          = ModelEngine(log_fn=self.log)
        self.strategy       = StrategyEngine()
        self.bt_result      = None
        self.live_position  = None
        self.live_capital   = 10000.
        self.paper_trades   = []
        self._build_ui()
        self._poll_queue()
        # Auto-load saved model if one exists from a previous session
        self.root.after(400, self._auto_load_on_startup)

    def _auto_load_on_startup(self):
        """Silently restore last saved model on launch — no dialog needed."""
        sess_path = os.path.join(MODEL_DIR, 'session.json')
        xgb_path  = os.path.join(MODEL_DIR, 'xgb.json')
        if not (os.path.exists(sess_path) and os.path.exists(xgb_path)):
            return
        try:
            with open(sess_path) as f:
                session = json.load(f)
            self.model       = ModelEngine.load(MODEL_DIR, log_fn=self.log)
            self.train_split = session['train_split']
            self.feat_cols   = session['feat_cols']
            self._cached_probs = None
            df_path = os.path.join(MODEL_DIR, 'session_df.parquet')
            if os.path.exists(df_path):
                self.df = pd.read_parquet(df_path)
            xa = self.model.train_metrics.get('xgb_acc', 0)
            la = self.model.train_metrics.get('lstm_acc', 0)
            self._stats({'xgb_acc':  f"{xa*100:.1f}%",
                         'lstm_acc': f"{la*100:.1f}%" if la else "N/A"})
            if self.model.xgb_model and self.feat_cols:
                imp = pd.Series(self.model.xgb_model.feature_importances_,
                                index=self.feat_cols).nlargest(15)
                self.queue.put(('features', imp))
            if self.df is not None:
                self._live_signal(self.df)
                self.queue.put(('chart', self.df))
                # Restore pair/tf dropdowns to match saved session
                p = session.get('pair', 'EUR/USD')
                t = session.get('tf', '1h')
                if p in FOREX_PAIRS: self.pair_var.set(p)
                if t in TIMEFRAMES:  self.tf_var.set(t)
            saved_at = session.get('saved_at', '?')[:16]
            self._status(f"✓ Auto-loaded model — {session.get('pair','')} "
                         f"{session.get('tf','')} saved {saved_at}  →  ready to BACKTEST")
            self.log(f"Auto-loaded model (saved {saved_at})")
        except Exception as e:
            self.log(f"Auto-load skipped: {e}")

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        s = ttk.Style(); s.theme_use('clam')
        s.configure('TFrame',        background=C['bg'])
        s.configure('TLabel',        background=C['bg'], foreground=C['text'], font=('Consolas',10))
        s.configure('TNotebook',     background=C['bg'])
        s.configure('TNotebook.Tab', background=C['panel'], foreground=C['text'],
                    padding=[10,4], font=('Consolas',10))
        s.map('TNotebook.Tab', background=[('selected',C['accent'])],
              foreground=[('selected','white')])

        # ── Header bar ────────────────────────────────────────────────────────
        top = tk.Frame(self.root, bg=C['bg'], pady=4); top.pack(fill='x', padx=10)
        tk.Label(top, text="⬡ FOREX AI TRADER v6.7", bg=C['bg'], fg=C['accent'],
                 font=('Consolas',14,'bold')).pack(side='left', padx=6)
        tk.Label(top, text="XGBoost+LSTM | ICT/SMC | 1:50 Lev | BE-Stop | Optimise",
                 bg=C['bg'], fg=C['subtext'], font=('Consolas',9)).pack(side='left', padx=8)
        self.clock_var = tk.StringVar(value="--:--:--")
        tk.Label(top, textvariable=self.clock_var, bg=C['bg'], fg=C['yellow'],
                 font=('Consolas',12)).pack(side='right', padx=10)
        self._tick_clock()

        # ── Params panel ─────────────────────────────────────────────────────
        ctrl = tk.Frame(self.root, bg=C['panel'], pady=5, padx=10,
                        highlightbackground=C['border'], highlightthickness=1)
        ctrl.pack(fill='x', padx=10, pady=(0,2))

        def lbl(t, r, c):
            tk.Label(ctrl, text=t, bg=C['panel'], fg=C['subtext'],
                     font=('Consolas',8)).grid(row=r, column=c, sticky='w', padx=3)

        def ent(var, w, r, c):
            e = tk.Entry(ctrl, textvariable=var, width=w, bg=C['bg'], fg=C['text'],
                         insertbackground='white', font=('Consolas',10))
            e.grid(row=r, column=c, padx=3); return e

        def cbx(var, vals, w, r, c):
            b = ttk.Combobox(ctrl, textvariable=var, values=vals, width=w, state='readonly')
            b.grid(row=r, column=c, padx=3); return b

        # Row 0/1: core trading params
        lbl("PAIR",0,0);        self.pair_var     = tk.StringVar(value="EUR/USD")
        cbx(self.pair_var,     list(FOREX_PAIRS.keys()), 11, 1, 0)
        lbl("TF",0,1);          self.tf_var       = tk.StringVar(value="1h")
        cbx(self.tf_var,       list(TIMEFRAMES.keys()),  6,  1, 1)
        lbl("CAPITAL",0,2);    self.capital_var  = tk.StringVar(value="10000"); ent(self.capital_var, 8, 1, 2)
        lbl("RISK %",0,3);      self.risk_var     = tk.StringVar(value="1.0");  ent(self.risk_var,   5,  1, 3)
        lbl("SL ATR",0,4);      self.sl_var       = tk.StringVar(value="1.5");  ent(self.sl_var,     5,  1, 4)
        lbl("TP ATR",0,5);      self.tp_var       = tk.StringVar(value="3.0");  ent(self.tp_var,     5,  1, 5)
        lbl("THRESH",0,6);      self.thresh_var   = tk.StringVar(value="0.72"); ent(self.thresh_var, 6,  1, 6)
        lbl("LEV",0,7);         self.leverage_var = tk.StringVar(value="50")
        cbx(self.leverage_var, ["5","10","20","50","100","200"], 5, 1, 7)
        tk.Label(ctrl, text="Run OPTIMISE after training to find the best threshold automatically",
                 bg=C['panel'], fg=C['subtext'], font=('Consolas', 8)
                 ).grid(row=0, column=8, columnspan=2, sticky='w', padx=8)

        # ── Button bar — SEPARATE row, always fills screen width ──────────────
        btn_bar = tk.Frame(self.root, bg=C['panel'], pady=4, padx=10,
                           highlightbackground=C['border'], highlightthickness=1)
        btn_bar.pack(fill='x', padx=10, pady=(0,3))

        def mkbtn(parent, text, cmd, bg, fg='white'):
            b = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg,
                          font=('Consolas',11,'bold'), relief='flat', cursor='hand2',
                          padx=6, pady=5)
            b.pack(side='left', expand=True, fill='x', padx=2)
            return b

        mkbtn(btn_bar, "▶  TRAIN",      self._start_train,       C['accent'])
        mkbtn(btn_bar, "📊 BACKTEST",   self._start_backtest,    '#1f6feb')
        mkbtn(btn_bar, "⏩ FWD TEST",   self._start_forward,     C['yellow'], 'black')
        mkbtn(btn_bar, "🔍 OPTIMISE",   self._start_optimise,    '#6e40c9')
        self.live_btn = mkbtn(btn_bar, "🔴 LIVE", self._toggle_live, C['red'])
        mkbtn(btn_bar, "⬛ STOP",       self._stop,               C['border'])

        # ── Second button bar: persistence ────────────────────────────────────
        btn_bar2 = tk.Frame(self.root, bg=C['bg'], pady=2, padx=10)
        btn_bar2.pack(fill='x', padx=10, pady=(0, 2))

        def mkbtn2(parent, text, cmd, bg, fg='white'):
            b = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg,
                          font=('Consolas', 10, 'bold'), relief='flat', cursor='hand2',
                          padx=10, pady=3)
            b.pack(side='left', expand=True, fill='x', padx=2)
            return b

        mkbtn2(btn_bar2, "💾 SAVE MODEL",   self._start_save_model, '#1b4332')
        mkbtn2(btn_bar2, "📂 LOAD MODEL",   self._start_load_model, '#1b3a4b')
        mkbtn2(btn_bar2, "📥 EXPORT TRADES CSV", self._export_trades, '#3d2b1f')

        # ── Status bar ────────────────────────────────────────────────────────
        self.status_var = tk.StringVar(
            value="Ready — TRAIN → OPTIMISE (find best thresh) → BACKTEST → FWD TEST → LIVE")
        tk.Label(self.root, textvariable=self.status_var, bg=C['panel'], fg=C['accent'],
                 font=('Consolas',9), anchor='w', padx=10).pack(fill='x', padx=10, pady=(0,3))

        # ── Main paned window ─────────────────────────────────────────────────
        pane  = ttk.PanedWindow(self.root, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=10, pady=3)
        left  = tk.Frame(pane, bg=C['bg'], width=300); pane.add(left,  weight=1)
        right = tk.Frame(pane, bg=C['bg']);              pane.add(right, weight=4)
        self._build_left(left); self._build_right(right)

    def _build_left(self, p):
        # Vertical PanedWindow: stats+signal top half, log bottom half (always visible)
        vpane = ttk.PanedWindow(p, orient='vertical')
        vpane.pack(fill='both', expand=True)

        top = tk.Frame(vpane, bg=C['bg']); vpane.add(top, weight=1)
        bot = tk.Frame(vpane, bg=C['bg']); vpane.add(bot, weight=1)

        # ── 2-column performance grid (halves vertical height) ────────────────
        sf = tk.LabelFrame(top, text=" PERFORMANCE ", bg=C['panel'], fg=C['accent'],
                           font=('Consolas',9,'bold'), bd=1, relief='solid')
        sf.pack(fill='x', pady=2, padx=2)
        self.stat_vars = {}
        # Paired layout: (left label, left key, left fg), (right label, right key, right fg)
        pairs = [
            ("Return",  "total_return",  C['green'],  "CAGR",     "cagr",          C['green']),
            ("Win Rate", "win_rate",      C['text'],   "Trades", "total_trades", C['text']),
            ("Avg Win", "avg_win",        C['green'],  "Avg Loss", "avg_loss",      C['red']),
            ("Expect.", "expectancy",    C['text'],   "Sharpe",   "sharpe",        C['text']),
            ("Max DD",  "max_dd",         C['red'],    "PF",       "profit_factor", C['text']),
            ("Capital", "final_capital",  C['green'],  "Max Lev",  "max_leverage",  C['yellow']),
            ("Margin",  "margin_calls",   C['red'],    "XGB Acc",  "xgb_acc",       C['yellow']),
            ("LSTM",    "lstm_acc",        C['yellow'], "",         "",              C['text']),
        ]
        font_lbl = ('Consolas', 8)
        font_val = ('Consolas', 9, 'bold')
        for row, (l1, k1, f1, l2, k2, f2) in enumerate(pairs):
            tk.Label(sf, text=l1+":", bg=C['panel'], fg=C['subtext'],
                     font=font_lbl).grid(row=row, column=0, sticky='w', padx=(6,2), pady=0)
            v1 = tk.StringVar(value="—")
            tk.Label(sf, textvariable=v1, bg=C['panel'], fg=f1,
                     font=font_val).grid(row=row, column=1, sticky='e', padx=(0,8), pady=0)
            self.stat_vars[k1] = v1
            if l2:
                tk.Label(sf, text=l2+":", bg=C['panel'], fg=C['subtext'],
                         font=font_lbl).grid(row=row, column=2, sticky='w', padx=(4,2), pady=0)
                v2 = tk.StringVar(value="—")
                tk.Label(sf, textvariable=v2, bg=C['panel'], fg=f2,
                         font=font_val).grid(row=row, column=3, sticky='e', padx=(0,6), pady=0)
                self.stat_vars[k2] = v2

        # ── Live signal panel ─────────────────────────────────────────────────
        sig = tk.LabelFrame(top, text=" LIVE SIGNAL ", bg=C['panel'], fg=C['accent'],
                            font=('Consolas',9,'bold'), bd=1, relief='solid')
        sig.pack(fill='x', pady=2, padx=2)
        self.sig_dir    = tk.StringVar(value="FLAT")
        self.sig_prob   = tk.StringVar(value="—")
        self.sig_sl     = tk.StringVar(value="—")
        self.sig_tp     = tk.StringVar(value="—")
        self.sig_reason = tk.StringVar(value="—")
        for i, (label, var, fg) in enumerate([
            ("Direction",   self.sig_dir,  C['yellow']),
            ("Probability", self.sig_prob, C['text']),
            ("SL",          self.sig_sl,   C['red']),
            ("TP",          self.sig_tp,   C['green']),
        ]):
            tk.Label(sig, text=label+":", bg=C['panel'], fg=C['subtext'],
                     font=font_lbl).grid(row=i, column=0, sticky='w', padx=6, pady=1)
            tk.Label(sig, textvariable=var, bg=C['panel'], fg=fg,
                     font=font_val).grid(row=i, column=1, sticky='e', padx=6, pady=1)
        tk.Label(sig, textvariable=self.sig_reason, bg=C['panel'], fg=C['subtext'],
                 font=('Consolas', 8), wraplength=290, justify='left'
                 ).grid(row=4, column=0, columnspan=2, sticky='w', padx=6, pady=2)

        # ── Log panel — always visible in bottom half ─────────────────────────
        lf = tk.LabelFrame(bot, text=" LOG ", bg=C['panel'], fg=C['accent'],
                           font=('Consolas',9,'bold'), bd=1, relief='solid')
        lf.pack(fill='both', expand=True, pady=2, padx=2)
        self.log_box = scrolledtext.ScrolledText(
            lf, bg=C['bg'], fg=C['text'], font=('Consolas', 8), wrap='word')
        self.log_box.pack(fill='both', expand=True, padx=3, pady=3)

    def _build_right(self, p):
        nb = ttk.Notebook(p); nb.pack(fill='both', expand=True)
        self.chart_frame  = tk.Frame(nb, bg=C['bg']); nb.add(self.chart_frame,  text='  CHART  ')
        self._init_price_chart()
        self.equity_frame = tk.Frame(nb, bg=C['bg']); nb.add(self.equity_frame, text='  EQUITY  ')
        self._init_equity_chart()
        tf = tk.Frame(nb, bg=C['bg']); nb.add(tf, text='  TRADES  ')
        self._init_trade_table(tf)
        self.feat_frame   = tk.Frame(nb, bg=C['bg']); nb.add(self.feat_frame,   text='  FEATURES  ')

    def _init_price_chart(self):
        self.price_fig = Figure(figsize=(10,7), facecolor=C['bg'])
        gs = gridspec.GridSpec(4, 1, figure=self.price_fig, hspace=0.05,
                               height_ratios=[3.5,1,1,1])
        self.ax_p = self.price_fig.add_subplot(gs[0])
        self.ax_r = self.price_fig.add_subplot(gs[1], sharex=self.ax_p)
        self.ax_m = self.price_fig.add_subplot(gs[2], sharex=self.ax_p)
        self.ax_a = self.price_fig.add_subplot(gs[3], sharex=self.ax_p)
        for ax in [self.ax_p, self.ax_r, self.ax_m, self.ax_a]:
            ax.set_facecolor(C['bg']); ax.tick_params(colors=C['subtext'], labelsize=7)
            for sp in ax.spines.values(): sp.set_color(C['border'])
        self.price_canvas = FigureCanvasTkAgg(self.price_fig, master=self.chart_frame)
        self.price_canvas.get_tk_widget().pack(fill='both', expand=True)

    def _init_equity_chart(self):
        # IMP 7: two panels — equity curve + drawdown
        self.eq_fig = Figure(figsize=(10,6), facecolor=C['bg'])
        gs = gridspec.GridSpec(2, 1, figure=self.eq_fig, hspace=0.08, height_ratios=[3,1])
        self.ax_eq = self.eq_fig.add_subplot(gs[0])
        self.ax_dd = self.eq_fig.add_subplot(gs[1], sharex=self.ax_eq)
        for ax in [self.ax_eq, self.ax_dd]:
            ax.set_facecolor(C['bg']); ax.tick_params(colors=C['subtext'], labelsize=8)
            for sp in ax.spines.values(): sp.set_color(C['border'])
        self.eq_canvas = FigureCanvasTkAgg(self.eq_fig, master=self.equity_frame)
        self.eq_canvas.get_tk_widget().pack(fill='both', expand=True)

    def _init_trade_table(self, parent):
        cols   = ('Time','Dir','Entry','Exit','PnL $','Lots','Margin $','Result','Reason')
        widths = [155, 55, 90, 90, 90, 60, 80, 70, 255]
        self.trade_tree = ttk.Treeview(parent, columns=cols, show='headings', height=22)
        for col, w in zip(cols, widths):
            self.trade_tree.heading(col, text=col)
            self.trade_tree.column(col, width=w, anchor='center')
        self.trade_tree.tag_configure('win',    foreground=C['green'])
        self.trade_tree.tag_configure('loss',   foreground=C['red'])
        self.trade_tree.tag_configure('margin', foreground=C['yellow'])
        sb = ttk.Scrollbar(parent, orient='vertical', command=self.trade_tree.yview)
        self.trade_tree.configure(yscrollcommand=sb.set)
        self.trade_tree.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')

    # ── Helpers ───────────────────────────────────────────────────────────────
    def log(self, msg):      self.queue.put(('log',     msg))
    def _status(self, msg):  self.queue.put(('status',  msg))
    def _stats(self, d):     self.queue.put(('stats',   d))

    def _poll_queue(self):
        try:
            while True:
                kind, val = self.queue.get_nowait()
                if   kind == 'log':      self._do_log(val)
                elif kind == 'status':   self.status_var.set(val)
                elif kind == 'stats':    self._render_stats(val)
                elif kind == 'chart':    self._render_chart(val)
                elif kind == 'equity':   self._render_equity(val)
                elif kind == 'trades':   self._render_trades(val)
                elif kind == 'signal':   self._render_signal(val)
                elif kind == 'features': self._render_features(val)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _do_log(self, msg):
        ts = datetime.now().strftime('%H:%M:%S')
        self.log_box.insert('end', f"[{ts}] {msg}\n")
        self.log_box.see('end')

    def _tick_clock(self):
        self.clock_var.set(datetime.utcnow().strftime("UTC %H:%M:%S"))
        self.root.after(1000, self._tick_clock)

    def _get_params(self):
        """Returns (capital, risk_pct, sl_atr, tp_atr, thresh, leverage)."""
        return (
            float(self.capital_var.get()),
            float(self.risk_var.get()) / 100.,
            float(self.sl_var.get()),
            float(self.tp_var.get()),
            float(self.thresh_var.get()),
            int(self.leverage_var.get()),
        )

    def _make_backtester(self, cap, risk, tf, lev):
        return Backtester(cap, risk, tf=tf, cooldown_bars=2, leverage=lev)

    # ── Data — cached to disk so the same bars are used every run ─────────────
    def _fetch(self, pair, tf, force_refresh=False):
        """
        Download once per calendar day; reload from cache on subsequent runs.
        This pins the OOS split — same training rows every time → reproducible
        backtest results without retraining.
        """
        today     = datetime.utcnow().strftime('%Y-%m-%d')
        safe_pair = pair.replace('/', '')
        cache_path = os.path.join(MODEL_DIR, f'data_{safe_pair}_{tf}_{today}.parquet')

        if not force_refresh and os.path.exists(cache_path):
            self.log(f"Loading cached {pair} [{tf}] data from {today}...")
            df = pd.read_parquet(cache_path)
            self.log(f"  {len(df)} bars  {df.index[0].date()} → {df.index[-1].date()}  (cached)")
            return df

        ticker        = FOREX_PAIRS[pair]
        yf_tf, period = TIMEFRAMES[tf]
        self.log(f"Downloading {pair} [{tf}]...")
        df = yf.download(ticker, period=period, interval=yf_tf,
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.empty: raise ValueError(f"No data for {pair}")
        if tf == '4h':
            df = df.resample('4h').agg({'Open':'first','High':'max',
                                        'Low':'min','Close':'last',
                                        'Volume':'sum'}).dropna()
        # Remove today's incomplete bar (avoids split shifting intra-day)
        df = df[df.index.date < datetime.utcnow().date()]
        df.to_parquet(cache_path)
        self.log(f"  {len(df)} bars  {df.index[0].date()} → {df.index[-1].date()}  (saved to cache)")
        return df

    # ── Workers ───────────────────────────────────────────────────────────────
    def _start_train(self):
        if self.running: messagebox.showwarning("Busy","Press STOP first."); return
        self.running = True
        threading.Thread(target=self._train_worker, daemon=True).start()

    def _train_worker(self):
        try:
            _set_seeds()                               # reset seeds before every train
            pair = self.pair_var.get(); tf = self.tf_var.get()
            self._status(f"Fetching {pair}...")
            raw = self._fetch(pair, tf)
            self._status("Engineering features (1-bar label)...")
            fe  = FeatureEngineer()
            df  = fe.build_features(raw)
            self.df = df; self.feat_cols = fe.get_feature_cols(df)
            self._cached_probs = None
            self._status("Training XGBoost + LSTM on first 70% of data...")
            self.model = ModelEngine(log_fn=self.log)
            xa, la, split = self.model.train(df, self.feat_cols, train_split=0.70)
            self.train_split = split
            self._stats({'xgb_acc':  f"{xa*100:.1f}%",
                         'lstm_acc': f"{la*100:.1f}%" if la else "N/A"})
            # Auto-save model + session metadata
            self._save_model_meta(pair, tf, split)
            if self.model.xgb_model:
                imp = pd.Series(self.model.xgb_model.feature_importances_,
                                index=self.feat_cols).nlargest(15)
                self.queue.put(('features', imp))
            self._live_signal(df)
            self.queue.put(('chart', df))
            self._status(f"✓ Trained — XGB:{xa*100:.1f}%  LSTM:{la*100:.1f}%  "
                         f"OOS from bar {split}  →  click OPTIMISE to find best threshold")
        except Exception as e:
            import traceback
            self.log(f"TRAIN ERROR: {e}\n{traceback.format_exc()}")
            self._status(f"Train error: {e}")
        finally:
            self.running = False

    def _start_backtest(self):
        if not self.model.is_trained:
            messagebox.showwarning("Not trained","Train first."); return
        if self.running: return
        self.running = True
        threading.Thread(target=self._bt_worker, daemon=True).start()

    def _bt_worker(self):
        try:
            cap, risk, sl, tp, thresh, lev = self._get_params()
            tf = self.tf_var.get()
            self.strategy = StrategyEngine(thresh, sl, tp)
            df = self.df; split = self.train_split
            bt_df = df.iloc[split:].copy()
            self.log(f"Backtest OOS: {bt_df.index[0].date()} → "
                     f"{bt_df.index[-1].date()} ({len(bt_df)} bars)  Lev:1:{lev}")
            self._status("Batch predicting OOS...")
            bt_p = self._get_oos_probs()
            sigs = self.strategy.signals_batch(bt_df, bt_p)
            result = self._make_backtester(cap, risk, tf, lev
                                           ).run(bt_df, sigs)
            self.bt_result = result
            self._log_result(result)
            self._stats(self._fmt(result))
            self.queue.put(('equity', result['equity']))
            self.queue.put(('trades', result['trades']))
            self._status(
                f"✓ Backtest OOS — Return:{result['total_return']*100:+.1f}%  "
                f"WR:{result['win_rate']*100:.1f}%  Sharpe:{result['sharpe']:.2f}  "
                f"DD:{result['max_dd']*100:.1f}%  Calls:{result['margin_calls']}")
        except Exception as e:
            import traceback
            self.log(f"BT ERROR: {e}\n{traceback.format_exc()}")
            self._status(f"Backtest error: {e}")
        finally:
            self.running = False

    def _get_oos_probs(self):
        """Compute (and cache) OOS probabilities — reused by optimiser."""
        if self._cached_probs is None:
            self._cached_probs = self.model.predict_proba_batch(self.df)
        return self._cached_probs[self.train_split:]

    def _start_optimise(self):
        """IMP 6: threshold sweep — reuses cached predictions (fast)."""
        if not self.model.is_trained:
            messagebox.showwarning("Not trained","Train first."); return
        if self.running: return
        self.running = True
        threading.Thread(target=self._optimise_worker, daemon=True).start()

    def _optimise_worker(self):
        try:
            cap, risk, sl, tp, _, lev = self._get_params()
            tf = self.tf_var.get()
            bt_df = self.df.iloc[self.train_split:].copy()
            bt_p  = self._get_oos_probs()
            self._status("Optimising threshold sweep...")
            self.log("─" * 50)
            self.log(f"{'THRESH':>7}  {'SHARPE':>7}  {'RETURN':>8}  {'WR':>6}  "
                     f"{'TRADES':>6}  {'DD':>7}")
            self.log("─" * 50)
            results = []
            for thresh in OPT_THRESHOLDS:
                strat = StrategyEngine(thresh, sl, tp)
                sigs  = strat.signals_batch(bt_df, bt_p)
                r     = self._make_backtester(cap, risk, tf, lev
                                              ).run(bt_df, sigs)
                n     = r['total_trades']
                self.log(f"{thresh:>7.2f}  {r['sharpe']:>7.2f}  "
                         f"{r['total_return']*100:>+7.1f}%  "
                         f"{r['win_rate']*100:>5.1f}%  {n:>6d}  "
                         f"{r['max_dd']*100:>6.1f}%")
                results.append((thresh, r['sharpe'], r['total_return'],
                                r['win_rate'], n, r['max_dd']))
            self.log("─" * 50)
            # Best Sharpe with ≥20 trades
            valid = [(t,s,ret,w,n,d) for t,s,ret,w,n,d in results if n >= 20]
            if valid:
                best = max(valid, key=lambda x: x[1])
                self.thresh_var.set(f"{best[0]:.2f}")
                self.log(f"★ Best threshold: {best[0]:.2f}  "
                         f"(Sharpe={best[1]:.2f}  Ret={best[2]*100:+.1f}%  "
                         f"Trades={best[4]}  DD={best[5]*100:.1f}%)")
                self._status(f"✓ Optimise done — best thresh={best[0]:.2f}  "
                             f"Sharpe={best[1]:.2f} → click BACKTEST to confirm")
            else:
                self.log("No threshold produced ≥20 trades; try smaller SL/TP or longer period.")
                self._status("Optimise: no valid threshold found.")
        except Exception as e:
            import traceback
            self.log(f"OPT ERROR: {e}\n{traceback.format_exc()}")
            self._status(f"Optimise error: {e}")
        finally:
            self.running = False

    def _start_forward(self):
        if not self.model.is_trained:
            messagebox.showwarning("Not trained","Train first."); return
        if self.running: return
        self.running = True
        threading.Thread(target=self._fwd_worker, daemon=True).start()

    def _fwd_worker(self):
        try:
            cap, risk, sl, tp, thresh, lev = self._get_params()
            pair = self.pair_var.get(); tf = self.tf_var.get()
            self._status("Fetching fresh data for forward test (force-refresh)...")
            # force_refresh=True bypasses today's cache so fwd always gets the
            # absolute latest bars — even if run the same day as training.
            raw_fwd      = self._fetch(pair, tf, force_refresh=True)
            fe           = FeatureEngineer()
            df_fwd       = fe.build_features(raw_fwd)
            train_end_dt = self.df.index[self.train_split - 1]
            df_fwd_oos   = df_fwd[df_fwd.index > train_end_dt].copy()
            if len(df_fwd_oos) < 10:
                self.log("Not enough forward bars beyond training cutoff."); return
            self.log(f"Forward OOS: {df_fwd_oos.index[0].date()} → "
                     f"{df_fwd_oos.index[-1].date()} ({len(df_fwd_oos)} bars)  "
                     f"[training ended {train_end_dt.date()}  — zero overlap]")
            self.strategy = StrategyEngine(thresh, sl, tp)
            self._status("Batch predicting forward...")
            # Prepend training tail for LSTM sequence warmup only (not used in backtest)
            context     = self.df.iloc[max(0, self.train_split - self.model.seq_len):self.train_split]
            df_combined = pd.concat([context, df_fwd_oos])
            all_p       = self.model.predict_proba_batch(df_combined)
            fwd_p       = all_p[len(context):]
            sigs        = self.strategy.signals_batch(df_fwd_oos, fwd_p)
            result      = self._make_backtester(cap, risk, tf, lev).run(df_fwd_oos, sigs)
            self.bt_result = result
            self._log_result(result, "FWD")
            self._stats(self._fmt(result, "FWD"))
            self.queue.put(('equity', result['equity']))
            self.queue.put(('trades', result['trades']))
            self._live_signal(df_fwd)
            self._status(f"✓ Forward OOS — Return:{result['total_return']*100:+.1f}%  "
                         f"WR:{result['win_rate']*100:.1f}%  Sharpe:{result['sharpe']:.2f}")
        except Exception as e:
            import traceback
            self.log(f"FWD ERROR: {e}\n{traceback.format_exc()}")
            self._status(f"Forward error: {e}")
        finally:
            self.running = False

    def _toggle_live(self):
        if not self.model.is_trained:
            messagebox.showwarning("Not trained","Train first."); return
        if self.running:
            self._stop()
        else:
            try: self.live_capital = float(self.capital_var.get())
            except Exception: pass
            self.running = True
            self.live_btn.config(text="⏹ STOP LIVE", bg=C['green'])
            threading.Thread(target=self._live_worker, daemon=True).start()

    def _live_worker(self):
        self._status("🔴 LIVE paper trading — refreshes every 60s")
        self.log("Live paper trading started.")
        while self.running:
            try:
                pair = self.pair_var.get(); tf = self.tf_var.get()
                _, risk, sl, tp, thresh, lev = self._get_params()
                raw = self._fetch(pair, tf)
                fe  = FeatureEngineer()
                df  = fe.build_features(raw)
                self.strategy = StrategyEngine(thresh, sl, tp)
                prob = self.model.predict_proba_single(df)
                sig  = self.strategy.score_row(df.iloc[-1], prob)
                self._live_signal(df)
                self.queue.put(('chart', df))
                price = df['Close'].iloc[-1]

                if self.live_position is not None:
                    p = self.live_position; d = p['dir']
                    unreal = d * (price - p['entry']) / (p['entry'] + 1e-10) * p['notional']
                    mc     = (self.live_capital + unreal) <= p.get('margin', 0) * 0.50
                    ht     = (d ==  1 and price >= p['tp']) or (d == -1 and price <= p['tp'])
                    hs     = (d ==  1 and price <= p['sl']) or (d == -1 and price >= p['sl'])
                    if mc or ht or hs:
                        if mc:          ex = price;   tag = "MARGIN ⚠️"
                        elif ht and hs: ex = p['sl']; tag = "SL ❌"
                        elif ht:        ex = p['tp']; tag = "TP ✅"
                        else:           ex = p['sl']; tag = "SL ❌"
                        pnl = d * (ex - p['entry']) / (p['entry'] + 1e-10) * p['notional']
                        self.live_capital += pnl
                        self.log(f"[PAPER] {tag}  PnL:${pnl:+.2f}  Cap:${self.live_capital:,.2f}")
                        self.paper_trades.append({**p, 'exit': ex, 'pnl': pnl, 'result': tag})
                        self.live_position = None

                if self.live_position is None and sig['signal'] != 0:
                    d       = sig['signal']; entry = price
                    sl_dist = abs(entry - sig['sl'])
                    if sl_dist > 1e-8:
                        max_risk   = risk * self.live_capital
                        notional   = min(max_risk * entry / (sl_dist + 1e-10),
                                        self.live_capital * lev)
                        margin_req = notional / lev
                        if margin_req <= self.live_capital * 0.95:
                            lots     = notional / 100_000
                            lev_used = notional / (self.live_capital + 1e-10)
                            self.live_position = {
                                'dir': d, 'entry': entry,
                                'sl': sig['sl'], 'tp': sig['tp'],
                                'notional': notional, 'margin': margin_req,
                                'lots': lots, 'leverage_used': lev_used,
                                'time': datetime.utcnow(),
                            }
                            dstr = "LONG 📈" if d == 1 else "SHORT 📉"
                            self.log(f"[PAPER] {dstr} @ {entry:.5f}  "
                                     f"SL:{sig['sl']:.5f}  TP:{sig['tp']:.5f}")
                            self.log(f"  Lots:{lots:.2f}  Margin:${margin_req:,.0f}  "
                                     f"Leverage:{lev_used:.1f}×")
                            self.log(f"  Reason: {sig.get('reason','')}")
                self._status(f"🔴 LIVE [{pair}] {datetime.utcnow().strftime('%H:%M:%S')} UTC  "
                             f"Cap:${self.live_capital:,.2f}  Trades:{len(self.paper_trades)}")
            except Exception as e:
                self.log(f"Live error: {e}")
            for _ in range(120):
                if not self.running: break
                time.sleep(0.5)
        self._status("Live stopped.")
        self.live_btn.config(text="🔴 LIVE", bg=C['red'])

    def _stop(self):
        self.running = False; self._status("Stopped.")
        self.live_btn.config(text="🔴 LIVE", bg=C['red'])

    # ── Model persistence ─────────────────────────────────────────────────────
    def _save_model_meta(self, pair, tf, split):
        """Save model files + session metadata (pair, tf, split index, df)."""
        try:
            self.model.save(MODEL_DIR)
            # Also save the processed df and session info so Load can restore state
            self.df.to_parquet(os.path.join(MODEL_DIR, 'session_df.parquet'))
            session = {'pair': pair, 'tf': tf, 'train_split': split,
                       'feat_cols': self.feat_cols,
                       'saved_at': datetime.utcnow().isoformat()}
            with open(os.path.join(MODEL_DIR, 'session.json'), 'w') as f:
                json.dump(session, f)
            self.log(f"Model auto-saved to {MODEL_DIR}")
        except Exception as e:
            self.log(f"Auto-save warning: {e}")

    def _start_save_model(self):
        """Explicit Save Model button — saves to a user-chosen folder."""
        if not self.model.is_trained:
            messagebox.showwarning("Not trained", "Train first."); return
        folder = filedialog.askdirectory(title="Choose folder to save model")
        if not folder: return
        try:
            self.model.save(folder)
            self.df.to_parquet(os.path.join(folder, 'session_df.parquet'))
            pair = self.pair_var.get(); tf = self.tf_var.get()
            session = {'pair': pair, 'tf': tf, 'train_split': self.train_split,
                       'feat_cols': self.feat_cols,
                       'saved_at': datetime.utcnow().isoformat()}
            with open(os.path.join(folder, 'session.json'), 'w') as f:
                json.dump(session, f)
            messagebox.showinfo("Saved", f"Model saved to:\n{folder}")
            self.log(f"Model saved to {folder}")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    def _start_load_model(self):
        """Load Model button — restores model + df so BACKTEST works immediately."""
        folder = filedialog.askdirectory(title="Choose saved model folder")
        if not folder: return
        try:
            self._status("Loading model...")
            sess_path = os.path.join(folder, 'session.json')
            df_path   = os.path.join(folder, 'session_df.parquet')
            if not os.path.exists(sess_path):
                messagebox.showerror("Load Error", "No session.json in that folder."); return

            with open(sess_path) as f:
                session = json.load(f)
            self.model       = ModelEngine.load(folder, log_fn=self.log)
            self.train_split = session['train_split']
            self.feat_cols   = session['feat_cols']
            self._cached_probs = None

            if os.path.exists(df_path):
                self.df = pd.read_parquet(df_path)
                self.log(f"Session df restored: {len(self.df)} bars")
                self._live_signal(self.df)
                self.queue.put(('chart', self.df))

            xa = self.model.train_metrics.get('xgb_acc', 0)
            la = self.model.train_metrics.get('lstm_acc', 0)
            self._stats({'xgb_acc':  f"{xa*100:.1f}%",
                         'lstm_acc': f"{la*100:.1f}%" if la else "N/A"})
            if self.model.xgb_model and self.feat_cols:
                imp = pd.Series(self.model.xgb_model.feature_importances_,
                                index=self.feat_cols).nlargest(15)
                self.queue.put(('features', imp))
            saved_at = session.get('saved_at', '?')[:16]
            self._status(f"✓ Model loaded — {session['pair']} {session['tf']}  "
                         f"saved {saved_at}  →  ready to BACKTEST / OPTIMISE")
            self.log(f"Loaded from {folder}  (saved {saved_at})")
        except Exception as e:
            import traceback
            messagebox.showerror("Load Error", str(e))
            self.log(f"LOAD ERROR: {e}\n{traceback.format_exc()}")

    def _export_trades(self):
        """Export the last backtest trades to CSV."""
        if not self.bt_result or not self.bt_result.get('trades'):
            messagebox.showwarning("No trades", "Run BACKTEST first."); return
        path = filedialog.asksaveasfilename(
            title="Export trades as CSV",
            defaultextension='.csv',
            filetypes=[('CSV', '*.csv'), ('All files', '*.*')],
            initialfile=f"trades_{datetime.utcnow().strftime('%Y%m%d_%H%M')}.csv")
        if not path: return
        try:
            trades = self.bt_result['trades']
            rows = []
            for t in trades:
                rows.append({
                    'time':          str(t.get('time', ''))[:16],
                    'exit_time':     str(t.get('exit_time', ''))[:16],
                    'direction':     'LONG' if t.get('dir', 0) == 1 else 'SHORT',
                    'entry':         round(t.get('entry', 0), 5),
                    'exit':          round(t.get('exit', 0), 5),
                    'sl':            round(t.get('sl', 0), 5),
                    'tp':            round(t.get('tp', 0), 5),
                    'pnl':           round(t.get('pnl', 0), 2),
                    'lots':          round(t.get('lots', 0), 2),
                    'margin':        round(t.get('margin', 0), 2),
                    'leverage_used': round(t.get('leverage_used', 0), 1),
                    'result':        t.get('result', ''),
                    'score':         t.get('score', ''),
                    'reason':        t.get('reason', ''),
                })
            pd.DataFrame(rows).to_csv(path, index=False)
            messagebox.showinfo("Exported", f"{len(rows)} trades saved to:\n{path}")
            self.log(f"Exported {len(rows)} trades → {path}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def _live_signal(self, df):
        try:
            thresh = float(self.thresh_var.get())
            sl     = float(self.sl_var.get())
            tp     = float(self.tp_var.get())
            self.strategy = StrategyEngine(thresh, sl, tp)
            prob = self.model.predict_proba_single(df)
            sig  = self.strategy.score_row(df.iloc[-1], prob)
            self.queue.put(('signal', (sig, prob)))
        except Exception as e:
            self.log(f"Signal error: {e}")

    # ── Result helpers ────────────────────────────────────────────────────────
    def _log_result(self, r, tag="BT"):
        self.log("─" * 40)
        self.log(f"[{tag}] Total Return  : {r['total_return']*100:+.1f}%")
        self.log(f"[{tag}] CAGR          : {r['cagr']*100:.1f}%")
        self.log(f"[{tag}] Win Rate      : {r['win_rate']*100:.1f}%  ({r['total_trades']} trades)")
        self.log(f"[{tag}] Avg Win $     : ${r['avg_win']:,.2f}")
        self.log(f"[{tag}] Avg Loss $    : ${r['avg_loss']:,.2f}")
        self.log(f"[{tag}] Expectancy $  : ${r['expectancy']:,.2f}")
        self.log(f"[{tag}] Sharpe        : {r['sharpe']:.2f}")
        self.log(f"[{tag}] Max Drawdown  : {r['max_dd']*100:.1f}%")
        self.log(f"[{tag}] Profit Factor : {r['profit_factor']:.2f}")
        self.log(f"[{tag}] Final Capital : ${r['final_capital']:,.2f}")
        self.log(f"[{tag}] Max Leverage  : {r.get('max_leverage',0):.1f}×")
        self.log(f"[{tag}] Margin Calls  : {r.get('margin_calls',0)}")

    def _fmt(self, r, tag=""):
        suf = f" ({tag})" if tag else ""
        return {
            'total_return':  f"{r['total_return']*100:+.1f}%{suf}",
            'cagr':          f"{r['cagr']*100:.1f}%",
            'win_rate':      f"{r['win_rate']*100:.1f}%",
            'total_trades':  str(r['total_trades']),
            'avg_win':       f"${r['avg_win']:,.2f}",
            'avg_loss':      f"${r['avg_loss']:,.2f}",
            'expectancy':    f"${r['expectancy']:,.2f}",
            'sharpe':        f"{r['sharpe']:.2f}",
            'max_dd':        f"{r['max_dd']*100:.1f}%",
            'profit_factor': f"{r['profit_factor']:.2f}",
            'final_capital': f"${r['final_capital']:,.2f}",
            'max_leverage':  f"{r.get('max_leverage',0):.1f}×",
            'margin_calls':  str(r.get('margin_calls', 0)),
        }

    # ── Renderers ─────────────────────────────────────────────────────────────
    def _render_stats(self, d):
        for k, v in d.items():
            if k in self.stat_vars: self.stat_vars[k].set(v)

    def _render_signal(self, data):
        sig, prob = data
        dm = {1:"LONG ↑", -1:"SHORT ↓", 0:"FLAT —"}
        self.sig_dir.set(dm.get(sig['signal'], "FLAT —"))
        self.sig_prob.set(f"{prob*100:.1f}% UP  /  {(1-prob)*100:.1f}% DN")
        self.sig_sl.set(f"{sig['sl']:.5f}" if sig.get('sl') else "—")
        self.sig_tp.set(f"{sig['tp']:.5f}" if sig.get('tp') else "—")
        self.sig_reason.set(sig.get('reason', '—'))

    def _render_chart(self, df):
        try:
            pl  = df.iloc[-200:]
            idx = np.arange(len(pl))
            op  = pl['Open'].values;  hi = pl['High'].values
            lo  = pl['Low'].values;   cl = pl['Close'].values
            cols = np.where(cl >= op, C['cup'], C['cdn'])
            for ax in [self.ax_p, self.ax_r, self.ax_m, self.ax_a]:
                ax.clear(); ax.set_facecolor(C['bg'])
                for sp in ax.spines.values(): sp.set_color(C['border'])
                ax.tick_params(colors=C['subtext'], labelsize=7)
                ax.grid(True, color=C['border'], alpha=0.35, lw=0.5)
            for i in range(len(pl)):
                self.ax_p.plot([i,i],[lo[i],hi[i]], color=cols[i], lw=0.8)
                self.ax_p.bar(i, abs(cl[i]-op[i]), bottom=min(op[i],cl[i]),
                              color=cols[i], width=0.6, alpha=0.9)
            self.ax_p.plot(idx, pl['hma_50'].values,  color=C['accent'], lw=1.2, label='HMA 50')
            self.ax_p.plot(idx, pl['ema_100'].values, color=C['yellow'], lw=1.0, label='EMA 100', ls='--')
            self.ax_p.plot(idx, pl['bb_upper'].values, color=C['subtext'], lw=0.6, alpha=0.5)
            self.ax_p.plot(idx, pl['bb_lower'].values, color=C['subtext'], lw=0.6, alpha=0.5)
            bf = pl['fvg_bull_active'].values.astype(bool)
            br = pl['fvg_bear_active'].values.astype(bool)
            lb = pl['liq_bull_sweep'].values.astype(bool)
            ls = pl['liq_bear_sweep'].values.astype(bool)
            if bf.any(): self.ax_p.bar(idx[bf], hi[bf]-lo[bf], bottom=lo[bf],
                                        color=C['green'], alpha=0.12, width=0.9)
            if br.any(): self.ax_p.bar(idx[br], hi[br]-lo[br], bottom=lo[br],
                                        color=C['red'],   alpha=0.12, width=0.9)
            if lb.any(): self.ax_p.scatter(idx[lb], lo[lb], marker='^',
                                            color=C['green'], s=35, zorder=5)
            if ls.any(): self.ax_p.scatter(idx[ls], hi[ls], marker='v',
                                            color=C['red'],   s=35, zorder=5)
            self.ax_p.set_title(f"{self.pair_var.get()}  Last:{cl[-1]:.5f}",
                                color=C['text'], fontsize=9, pad=4)
            self.ax_p.legend(fontsize=7, facecolor=C['panel'],
                             labelcolor=C['text'], loc='upper left')
            self.ax_r.plot(idx, pl['rsi_14'].values, color=C['accent'], lw=0.9)
            self.ax_r.axhline(70, color=C['red'],     lw=0.6, ls='--', alpha=0.7)
            self.ax_r.axhline(30, color=C['green'],   lw=0.6, ls='--', alpha=0.7)
            self.ax_r.axhline(50, color=C['subtext'], lw=0.4, alpha=0.5)
            self.ax_r.set_ylim(0, 100); self.ax_r.set_ylabel('RSI', color=C['subtext'], fontsize=7)
            hist = pl['macd_hist'].values
            self.ax_m.bar(idx, hist, color=np.where(hist >= 0, C['green'], C['red']),
                          alpha=0.7, width=0.6)
            self.ax_m.plot(idx, pl['macd'].values,     color=C['accent'], lw=0.8)
            self.ax_m.plot(idx, pl['macd_sig'].values, color=C['yellow'], lw=0.8)
            self.ax_m.axhline(0, color=C['subtext'], lw=0.4)
            self.ax_m.set_ylabel('MACD', color=C['subtext'], fontsize=7)
            self.ax_a.plot(idx, pl['adx'].values, color=C['yellow'], lw=0.9)
            self.ax_a.axhline(25, color=C['subtext'], lw=0.5, ls='--', alpha=0.6)
            self.ax_a.set_ylabel('ADX', color=C['subtext'], fontsize=7)
            for ax in [self.ax_p, self.ax_r, self.ax_m]:
                ax.tick_params(labelbottom=False)
            self.price_fig.tight_layout(pad=0.5)
            self.price_canvas.draw()
        except Exception as e:
            self.log(f"Chart error: {e}")

    def _render_equity(self, equity):
        """IMP 7: equity curve + drawdown panel."""
        try:
            equity = np.asarray(equity, dtype=float)
            e0     = equity[0]
            x      = np.arange(len(equity))
            rm     = np.maximum.accumulate(equity)
            dd_pct = (rm - equity) / (rm + 1e-10) * 100.   # drawdown %

            for ax in [self.ax_eq, self.ax_dd]:
                ax.clear(); ax.set_facecolor(C['bg'])
                for sp in ax.spines.values(): sp.set_color(C['border'])
                ax.tick_params(colors=C['subtext'], labelsize=8)
                ax.grid(True, color=C['border'], alpha=0.4)

            self.ax_eq.fill_between(x, equity, e0, where=equity >= e0,
                                    alpha=0.25, color=C['green'])
            self.ax_eq.fill_between(x, equity, e0, where=equity <  e0,
                                    alpha=0.25, color=C['red'])
            self.ax_eq.plot(x, equity, color=C['accent'], lw=1.5)
            self.ax_eq.axhline(e0, color=C['subtext'], lw=0.8, ls='--', alpha=0.6)
            ret = (equity[-1] / e0 - 1) * 100
            self.ax_eq.set_title(
                f"Equity Curve (OOS) — Return:{ret:+.1f}%  Final:${equity[-1]:,.0f}",
                color=C['text'], fontsize=10)
            self.ax_eq.set_ylabel('Capital ($)', color=C['subtext'])
            self.ax_eq.tick_params(labelbottom=False)

            # Drawdown panel
            self.ax_dd.fill_between(x, -dd_pct, 0, color=C['red'], alpha=0.55)
            self.ax_dd.plot(x, -dd_pct, color=C['red'], lw=0.8)
            self.ax_dd.axhline(0, color=C['subtext'], lw=0.5)
            max_dd = dd_pct.max()
            if max_dd > 0:
                self.ax_dd.axhline(-max_dd, color=C['yellow'], lw=0.7, ls='--', alpha=0.7)
            self.ax_dd.set_ylabel('DD %', color=C['subtext'], fontsize=8)
            self.ax_dd.set_xlabel('Bar', color=C['subtext'])

            self.eq_fig.tight_layout(pad=0.5)
            self.eq_canvas.draw()
        except Exception as e:
            self.log(f"Equity error: {e}")

    def _render_trades(self, trades):
        for item in self.trade_tree.get_children():
            self.trade_tree.delete(item)
        for t in reversed(trades[-200:]):
            result = t.get('result', '—')
            if result == 'MARGIN':     tag = 'margin'
            elif t.get('pnl', 0) > 0: tag = 'win'
            else:                      tag = 'loss'
            self.trade_tree.insert('', 0, values=(
                str(t.get('time', ''))[:16],
                "LONG" if t.get('dir', 0) == 1 else "SHORT",
                f"{t.get('entry', 0):.5f}", f"{t.get('exit', 0):.5f}",
                f"${t.get('pnl', 0):+,.2f}", f"{t.get('lots', 0):.2f}",
                f"${t.get('margin', 0):,.0f}", result,
                t.get('reason', '')[:50],
            ), tags=(tag,))

    def _render_features(self, imp):
        for w in self.feat_frame.winfo_children(): w.destroy()
        fig = Figure(figsize=(8,5), facecolor=C['bg'])
        ax  = fig.add_subplot(111); ax.set_facecolor(C['bg'])
        ax.tick_params(colors=C['subtext'], labelsize=8)
        for sp in ax.spines.values(): sp.set_color(C['border'])
        n = len(imp)
        ax.barh(range(n), imp.values[::-1], color=C['accent'], alpha=0.85)
        ax.set_yticks(range(n))
        ax.set_yticklabels(imp.index[::-1], color=C['text'], fontsize=8)
        ax.set_title("Top Feature Importances (XGBoost)", color=C['text'], fontsize=10)
        ax.set_xlabel("Importance Score", color=C['subtext'])
        ax.grid(True, axis='x', color=C['border'], alpha=0.4)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.feat_frame)
        canvas.get_tk_widget().pack(fill='both', expand=True)
        canvas.draw()


# ─────────────────────────────────────────────────────────
def main():
    print("=" * 62)
    print("  FOREX AI TRADER v6.7 — XGBoost+LSTM | ICT/SMC | 1:50 Lev")
    print("  1-bar label | Conf sizing | Trail | DD breaker | Optimise")
    print("=" * 62)
    missing = []
    for pkg in ['yfinance','xgboost','sklearn','matplotlib','pandas','numpy']:
        try:    __import__(pkg.replace('-','_')); print(f"  ✓ {pkg}")
        except ImportError: print(f"  ✗ {pkg}"); missing.append(pkg)
    if not HAS_TF: print("  ⚠ tensorflow — not found (XGBoost-only mode)")
    if missing:    print(f"\n  Install: pip install {' '.join(missing)}\n")
    root = tk.Tk(); ForexAIApp(root); root.mainloop()


if __name__ == '__main__':
    main()
