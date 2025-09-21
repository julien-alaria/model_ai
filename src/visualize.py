import matplotlib.pyplot as plt

def plot_predictions(dates, y_true, y_pred):
    plt.figure(figsize=(12,6))
    plt.plot(dates, y_true, label='Prix réel')
    plt.plot(dates, y_pred, label='Prix prédit')
    plt.xlabel('Date')
    plt.ylabel('Prix')
    plt.title('Prédiction du prix de l\'action')
    plt.legend()
    plt.show()
