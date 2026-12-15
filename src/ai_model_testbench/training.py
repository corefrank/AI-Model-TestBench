import logging
import numpy as np
import torch
from .registry import Autoencoder, Registry
from . import eon


def train(cfg: dict) -> None:
    t = cfg["training"]
    torch.manual_seed(t["seed"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit, cal, _ = eon.split(eon.load())
    k = t["kpi"]
    params = eon.scaler(fit, k)
    x, c = [
        torch.from_numpy(eon.windows(frame[k].to_numpy(), dict(training=t, **params)))
        for frame in (fit, cal)
    ]
    net = Autoencoder(t["window"])
    opt = torch.optim.Adam(net.parameters(), lr=t["lr"])
    for epoch in range(t["epochs"]):
        total = 0.0
        for batch in x[torch.randperm(len(x))].split(t["batch"]):
            opt.zero_grad()
            err = (net(batch) - batch).square()
            loss = err.mean() + err[:, :, -8:].mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        logging.info("epoch=%d loss=%.7f", epoch + 1, total / len(x))
    with torch.inference_mode():
        scores = eon.scores(c.numpy(), net.eval()(c).numpy())
    params["threshold"] = float(np.quantile(scores, t["quantile"]))
    logging.info("fit_windows=%d cal_windows=%d parameters=%s", len(x), len(c), params)
    Registry(cfg).save(net, params)
