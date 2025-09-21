def create_features(df):
    """
    Crée des features simples pour la prédiction à long terme.
    Exemple : prix décalé, moyenne mobile 5 jours.
    """
    df = df.copy()
    df['Close_lag1'] = df['Close'].shift(1)
    df['MA5'] = df['Close'].rolling(window=5).mean()
    
    # Cible : le prix de clôture dans 6 mois (environ 180 jours boursiers)
    df['Target'] = df['Close'].shift(-180)

    df = df.dropna()  # Supprimer les lignes incomplètes
    return df
