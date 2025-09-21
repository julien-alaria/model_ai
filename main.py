from src.data_loader import download_stock_data
from src.features import create_features
from src.model import train_model, predict
from src.visualize import plot_predictions

from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    # 1. Paramètres
    ticker = "AAPL"
    start_date = "2022-01-01"
    end_date = "2024-09-01"  # Besoin d'au moins 2 ans d'historique
    horizon = 180  # jours boursiers ≈ 6 mois

    # 2. Télécharger les données
    df = download_stock_data(ticker, start=start_date, end=end_date)

    # 3. Créer les features et la cible (Target = prix dans 6 mois)
    df_features = create_features(df)

    # 4. Définir X et y
    X = df_features[['Close_lag1', 'MA5']]
    y = df_features['Target']

    # 5. Diviser en train/test
    split = int(len(df_features) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # 6. Entraîner
    model = train_model(X_train, y_train)

    # 7. Prédire
    y_pred = predict(model, X_test)

    # 8. Évaluer
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Erreur moyenne absolue (MAE) : {mae:.2f} $")
    print(f"Erreur quadratique moyenne (MSE) : {mse:.2f}")

    # 9. Visualiser
    plot_predictions(y_test.index, y_test, y_pred)

if __name__ == "__main__":
    main()
