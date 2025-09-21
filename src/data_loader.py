import pandas as pd
import yfinance as yf 

def load_data(filepath):
    """
    Charge les données CSV depuis le chemin donné.
    """
    df = pd.read_csv(filepath, parse_dates=['Date'])
    return df

def download_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Télécharge les données historiques d'une action via yfinance.

    Args:
        ticker (str): Code boursier (ex: "AAPL", "MSFT", "TSLA").
        start (str): Date de début au format "YYYY-MM-DD".
        end (str): Date de fin au format "YYYY-MM-DD".

    Returns:
        pd.DataFrame: Données boursières (Date, Open, High, Low, Close, Volume...).
    """
    df = yf.download(ticker, start=start, end=end)
    df.reset_index(inplace=True)  # Pour avoir la colonne 'Date'
    return df
