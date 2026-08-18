import pandas as pd
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib


def train_models(csv_file):

    df = pd.read_csv(csv_file)

    df['date'] = pd.to_datetime(df['date'])

    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month

    X = df[['year', 'month']]
    y = df['rainfall']

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    svr = SVR()
    svr.fit(X_train, y_train)

    mlp = MLPRegressor(
        hidden_layer_sizes=(100,),
        max_iter=1000
    )

    mlp.fit(X_train, y_train)

    joblib.dump(svr, 'svr_model.pkl')
    joblib.dump(mlp, 'mlp_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')

    return "Models trained successfully"


def predict_rainfall(year, month):

    svr = joblib.load('svr_model.pkl')
    mlp = joblib.load('mlp_model.pkl')
    scaler = joblib.load('scaler.pkl')

    data = [[year, month]]

    data_scaled = scaler.transform(data)

    svr_prediction = svr.predict(data_scaled)[0]
    mlp_prediction = mlp.predict(data_scaled)[0]

    return round(svr_prediction, 2), round(mlp_prediction, 2)