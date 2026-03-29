import flwr as fl
import numpy as np
from sklearn.linear_model import SGDRegressor

def get_initial_parameters():
    model = SGDRegressor(
        penalty="l2",
        max_iter=1,
        warm_start=True,
        learning_rate="constant",
        eta0=0.001,
        random_state=42,
    )
    model.partial_fit(np.zeros((1, 3)), [0])
    return fl.common.weights_to_parameters([model.coef_, model.intercept_])

if __name__ == "__main__":
    strategy = fl.server.strategy.FedAvg(
        min_fit_clients=2,
        min_available_clients=2,
        min_eval_clients=2,
        initial_parameters=get_initial_parameters(),
    )

    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config={"num_rounds": 100},
        strategy=strategy,
    )
