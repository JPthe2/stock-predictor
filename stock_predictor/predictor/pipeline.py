"""
Pipeline complet :
1. Télécharger les données via yfinance
2. Préparer les séquences (fenêtre glissante)
3. Entraîner les 3 modèles
4. Évaluer et comparer (MAE, RMSE, MAPE)
5. Retourner les prédictions + le meilleur modèle
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf

from .models import Informer, Autoformer, PatchTST


# ── Hyperparamètres globaux ──────────────────
INPUT_LEN  = 60   # jours d'historique utilisés en entrée
PRED_LEN   = 10   # jours à prédire
BATCH_SIZE = 32
EPOCHS     = 30
LR         = 1e-3
DEVICE     = torch.device('cpu')  # CPU suffit pour ces modèles légers


# ── 1. Données ───────────────────────────────

# Prix de départ réalistes par ticker connu
TICKER_PRICES = {
    'AAPL': 175, 'TSLA': 220, 'MSFT': 380, 'GOOGL': 165, 'AMZN': 185,
    'NVDA': 800, 'META': 490, 'NFLX': 620, 'BTC': 65000, 'ETH': 3200,
    'TOTAL': 60, 'LVMH': 780, 'AIR': 155, 'MC': 780, 'SAN': 4.2,
}

PERIOD_DAYS = {'1y': 252, '2y': 504, '5y': 1260}

def fetch_data(ticker: str, period: str = '2y') -> pd.Series:
    """
    Tente yfinance, sinon génère une série synthétique réaliste
    (marche aléatoire géométrique avec tendance haussière légère).
    """
    # --- Essai yfinance ---
    try:
        t = yf.Ticker(ticker)
        df = t.history(period=period, auto_adjust=True)
        if df is not None and len(df) >= 100:
            close = df['Close'].squeeze().dropna()
            return close
    except Exception:
        pass

    # --- Données synthétiques ---
    n_days   = PERIOD_DAYS.get(period, 504)
    s0       = TICKER_PRICES.get(ticker.upper(), 100.0)
    np.random.seed(abs(hash(ticker)) % (2**31))   # reproductible par ticker

    # Marche aléatoire géométrique : mu=0.0003/jour, sigma=0.015
    returns  = np.random.normal(0.0003, 0.015, n_days)
    prices   = s0 * np.exp(np.cumsum(returns))

    end_date = pd.Timestamp.today().normalize()
    dates    = pd.bdate_range(end=end_date, periods=n_days)   # jours ouvrés
    series   = pd.Series(prices, index=dates, name='Close')
    return series


# ── 2. Préparation des séquences ─────────────

def make_sequences(prices: np.ndarray, input_len: int, pred_len: int):
    """
    Crée des paires (X, y) par fenêtre glissante.
    X : input_len valeurs → y : pred_len valeurs suivantes
    """
    X, y = [], []
    for i in range(len(prices) - input_len - pred_len + 1):
        X.append(prices[i : i + input_len])
        y.append(prices[i + input_len : i + input_len + pred_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def prepare_data(prices: np.ndarray):
    """Normalise, crée les séquences et sépare train/test (80/20)."""
    scaler = MinMaxScaler()
    prices_norm = scaler.fit_transform(prices.reshape(-1, 1)).flatten()

    X, y = make_sequences(prices_norm, INPUT_LEN, PRED_LEN)

    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_test,  y_test  = X[split:], y[split:]

    to_tensor = lambda a: torch.tensor(a, dtype=torch.float32)
    train_dl = DataLoader(TensorDataset(to_tensor(X_train), to_tensor(y_train)),
                          batch_size=BATCH_SIZE, shuffle=True)
    test_dl  = DataLoader(TensorDataset(to_tensor(X_test),  to_tensor(y_test)),
                          batch_size=BATCH_SIZE)
    return train_dl, test_dl, scaler, X_test, y_test


# ── 3. Entraînement ──────────────────────────

def train_model(model: nn.Module, train_dl: DataLoader):
    """Entraîne un modèle avec MSE loss + Adam."""
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(EPOCHS):
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model


# ── 4. Évaluation ────────────────────────────

def evaluate_model(model: nn.Module, test_dl: DataLoader,
                   scaler: MinMaxScaler):
    """
    Évaluation honnête : fenêtres NON chevauchantes sur le test set.
    Le modèle prédit les PRED_LEN jours d'un bloc, sans jamais voir
    les vraies valeurs intermédiaires (pas de data leakage).
    On concatène les blocs de prédiction pour former une courbe continue.
    """
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            preds.append(model(xb.to(DEVICE)).cpu().numpy())
            targets.append(yb.numpy())

    preds   = np.concatenate(preds)    # (N, pred_len)
    targets = np.concatenate(targets)  # (N, pred_len)

    def denorm(arr):
        return scaler.inverse_transform(arr.reshape(-1, 1)).reshape(arr.shape)

    preds_r   = denorm(preds)
    targets_r = denorm(targets)

    mae  = float(np.mean(np.abs(preds_r - targets_r)))
    rmse = float(np.sqrt(np.mean((preds_r - targets_r) ** 2)))
    mape = float(np.mean(np.abs((targets_r - preds_r) / (targets_r + 1e-8))) * 100)

    # ── Courbe honnête : fenêtres NON chevauchantes ──────────────────
    # On sélectionne 1 fenêtre sur PRED_LEN pour éviter le chevauchement
    # Ex: pred_len=10 → on garde les fenêtres 0, 10, 20, 30 ...
    step = PRED_LEN
    pred_curve, actual_curve = [], []
    for i in range(0, len(preds_r) - step, step):
        pred_curve.extend(preds_r[i].tolist())     # bloc de PRED_LEN prédictions
        actual_curve.extend(targets_r[i].tolist()) # bloc de PRED_LEN réels

    return {
        'metrics':      {'MAE': round(mae, 4), 'RMSE': round(rmse, 4), 'MAPE': round(mape, 4)},
        'pred_curve':   pred_curve,
        'actual_curve': actual_curve,
    }


# ── 5. Prédiction future ─────────────────────

def predict_future(model: nn.Module, last_window: np.ndarray,
                   scaler: MinMaxScaler) -> list:
    """Prédit les PRED_LEN prochains jours à partir de la dernière fenêtre."""
    model.eval()
    x = torch.tensor(last_window, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_norm = model(x).cpu().numpy().flatten()
    return scaler.inverse_transform(pred_norm.reshape(-1, 1)).flatten().tolist()


# ── 6. Pipeline principal ─────────────────────

def run_pipeline(ticker: str, period: str = '2y') -> dict:
    """
    Télécharge les données, entraîne les 3 modèles, compare et retourne
    un dictionnaire complet avec métriques, prédictions et meilleur modèle.
    """
    # --- Données (réelles ou synthétiques si pas de connexion)
    synthetic = False
    try:
        t = yf.Ticker(ticker)
        df_test = t.history(period='5d')
        if df_test is None or len(df_test) == 0:
            synthetic = True
    except Exception:
        synthetic = True

    prices_series = fetch_data(ticker, period)
    prices = prices_series.values.astype(np.float64)
    dates  = prices_series.index.strftime('%Y-%m-%d').tolist()

    train_dl, test_dl, scaler, X_test, y_test = prepare_data(prices)

    # Dernière fenêtre normalisée pour la prédiction future
    prices_norm   = scaler.transform(prices.reshape(-1, 1)).flatten()
    last_window   = prices_norm[-INPUT_LEN:]

    # --- Définir les 3 modèles
    model_configs = {
        'Informer':   Informer(input_len=INPUT_LEN,  pred_len=PRED_LEN),
        'Autoformer': Autoformer(input_len=INPUT_LEN, pred_len=PRED_LEN),
        'PatchTST':   PatchTST(input_len=INPUT_LEN,  pred_len=PRED_LEN),
    }

    results = {}
    for name, model in model_configs.items():
        trained  = train_model(model, train_dl)
        eval_out = evaluate_model(trained, test_dl, scaler)
        future   = predict_future(trained, last_window, scaler)
        results[name] = {
            'metrics':      eval_out['metrics'],
            'future':       future,
            'pred_curve':   eval_out['pred_curve'],
            'actual_curve': eval_out['actual_curve'],
        }

    # --- Trouver le meilleur modèle (RMSE le plus bas)
    best_model = min(results, key=lambda n: results[n]['metrics']['RMSE'])

    # --- Historique récent pour le graphique (180 derniers jours)
    history_prices = prices[-180:].tolist()
    history_dates  = dates[-180:]

    return {
        'ticker':      ticker.upper(),
        'best_model':  best_model,
        'results':     results,
        'history':     {'dates': history_dates, 'prices': history_prices},
        'pred_len':    PRED_LEN,
        'synthetic':   synthetic,
    }
