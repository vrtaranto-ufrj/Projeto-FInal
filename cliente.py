import argparse
import warnings
import flwr as fl
import numpy as np
import pandas as pd
import threading
import time
import sys
from flask import Flask, render_template_string
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument('--id', type=int, required=True)
parser.add_argument('--server', type=str, default="192.168.0.50:8080")
args = parser.parse_args()

CLIENT_ID = args.id
FLASK_PORT = 5000 + CLIENT_ID 
DATASET_PATH = f"dataset_cliente{CLIENT_ID}.csv"

app = Flask(__name__)

DASHBOARD_DATA = {
    "id": f"CLIENTE #{CLIENT_ID}",
    "soh": "---",
    "status": "Aguardando Início...",
    "color": "#9e9e9e" 
}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="pt-br">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="refresh" content="3">
    <title>AVADiP Cliente {{ id }}</title>
    <style>
        body { background-color: #f4f6f9; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; color: #333333; display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh; margin: 0; }
        .container { background: #ffffff; padding: 40px; border-radius: 20px; box-shadow: 0 10px 25px rgba(0,0,0,0.1); width: 85%; max-width: 450px; text-align: center; border-top: 5px solid #009688; }
        .logo-img { max-width: 180px; margin-bottom: 25px; }
        .client-id { font-size: 13px; color: #666; margin-bottom: 30px; border: 1px solid #ddd; display: inline-block; padding: 5px 12px; border-radius: 15px; background-color: #f8f9fa; font-weight: 600; }
        .label { font-size: 16px; text-transform: uppercase; color: #888; margin-bottom: 5px; letter-spacing: 1px; font-weight: 600; }
        .value { font-size: 90px; font-weight: bold; margin: 10px 0; line-height: 1; color: {{ color }}; }
        .unit { font-size: 30px; color: #999; vertical-align: super; }
        .status-box { margin-top: 30px; padding: 15px; background: #f1f3f5; border-radius: 10px; font-size: 16px; font-weight: bold; color: {{ color }}; text-transform: uppercase; letter-spacing: 1px; border: 1px solid #e9ecef; }
    </style>
</head>
<body>
    <div class="container">
        <img src="https://gta.ufrj.br/avadip/images/logo.jpg" alt="Logo AVADiP" class="logo-img">
        <br>
        <div class="client-id">{{ id }}</div>
        <div class="label">Saúde da Bateria (SOH)</div>
        <div class="value">{{ soh }}<span class="unit">%</span></div>
        <div class="status-box">{{ status }}</div>
    </div>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, **DASHBOARD_DATA)

def run_flask():
    app.run(host='0.0.0.0', port=FLASK_PORT, debug=False, use_reloader=False)

def load_data():
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        sys.exit(1)

    X = df[['Voltage', 'Current', 'Temperature']].values
    y = df['SOH'].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return train_test_split(X, y, test_size=0.2, random_state=42)

class BatteryClient(fl.client.NumPyClient):
    def __init__(self, X_train, y_train, X_test, y_test):
        self.model = SGDRegressor(
            penalty="l2", max_iter=1, warm_start=True, learning_rate="constant", eta0=0.001, random_state=42
        )
        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test
        self.model.partial_fit(np.zeros((1, 3)), [0]) 

    def get_parameters(self, config):
        return [self.model.coef_, self.model.intercept_]

    def set_parameters(self, parameters):
        self.model.coef_ = parameters[0]
        self.model.intercept_ = parameters[1]

    def fit(self, parameters, config):
        DASHBOARD_DATA["status"] = "Treinando Modelo..."
        DASHBOARD_DATA["color"] = "#007bff"

        self.set_parameters(parameters)
        self.model.partial_fit(self.X_train, self.y_train)
        return self.get_parameters(config={}), len(self.X_train), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        y_pred = self.model.predict(self.X_test)
        mse = mean_squared_error(self.y_test, y_pred)

        estimated_soh = np.mean(y_pred)

        DASHBOARD_DATA["soh"] = f"{estimated_soh:.1f}"

        if estimated_soh >= 90:
            DASHBOARD_DATA["status"] = "BATERIA SAUDÁVEL"
            DASHBOARD_DATA["color"] = "#28a745" 
        elif estimated_soh >= 75:
            DASHBOARD_DATA["status"] = "DEGRADAÇÃO LEVE"
            DASHBOARD_DATA["color"] = "#fd7e14" 
        else:
            DASHBOARD_DATA["status"] = "CRÍTICO: MANUTENÇÃO"
            DASHBOARD_DATA["color"] = "#dc3545" 

        return float(mse), len(self.X_test), {"mse": float(mse)}

def main():
    X_train, X_test, y_train, y_test = load_data()

    site_thread = threading.Thread(target=run_flask, daemon=True)
    site_thread.start()

    try:
        fl.client.start_numpy_client(
            server_address=args.server,
            client=BatteryClient(X_train, y_train, X_test, y_test)
        )
    except Exception as e:
        pass

    DASHBOARD_DATA["status"] = "Treinamento Finalizado"
    DASHBOARD_DATA["color"] = "#28a745"

    try:
        while True:
            time.sleep(10)
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
