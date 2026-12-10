"""NVFlare's federated Newton-Raphson server, plus TWO additions. Everything else is NVFlare's own FedAvgLR, unchanged.

1. EARLY STOP: after each round we look at the biggest change made to any number. If that change is below `stop_below` for `patience`
   rounds in a row, the numbers have settled and we stop (num_rounds is only the upper limit). Stopping early also saves privacy,
   because every round a hospital reports costs it some privacy.
2. AVERAGE THE LAST ROUNDS: with privacy noise the numbers never settle to one value, they jitter around the answer. When training
   ends (early or at the limit) the saved model is the average of the numbers from the last `average_last` rounds, which cancels much of
   the jitter. This costs no extra privacy (the numbers were already produced from the noisy reports; averaging is only arithmetic).
   It is skipped unless at least 2 x average_last rounds ran, so the average never includes rounds that were still climbing.
It also saves, next to weights.npy, what the server RECEIVED in the last round (the hospitals' gradient and Hessian, averaged, with any
privacy noise already in them) and how training ended: models/server_received_last_round.npz. results_report.py turns this into the
end-of-run report. Nothing extra is collected from the hospitals; this is the same information the server already uses for its step.
"""

import os

import numpy as np

from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.np.constants import NPConstants
from nvflare.app_common.workflows.lr.fedavg import FedAvgLR


class EarlyStopFedAvgLR(FedAvgLR):
    # NVFlare writes a job's component arguments by reading this signature, and follows it up to the parent classes only when it has
    # BOTH *args and **kwargs. Without *args every inherited argument (damping_factor, num_rounds, ...) was silently dropped.
    def __init__(self, *args, stop_below: float = 0.001, patience: int = 3, average_last: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.stop_below = stop_below
        self.patience = patience
        self.average_last = average_last  # 1 = off
        self._last_change = float("inf")
        self._received = None  # (average gradient, average Hessian, number of hospitals) of the latest round

    def newton_raphson_aggregator_fn(self, results):
        reports = [r.params for r in results if r.params and "gradient" in r.params and "hessian" in r.params]
        if reports:  # every hospital counts once (NVFlare's weight is 1 when no step count is sent), so this equals the server's average
            self._received = (np.mean([p["gradient"] for p in reports], axis=0), np.mean([p["hessian"] for p in reports], axis=0), len(reports))
        out = super().newton_raphson_aggregator_fn(results)
        update = out.params.get("newton_raphson_updates") if out is not None and out.params else None
        self._last_change = float(np.abs(update).max()) if update is not None else float("inf")
        return out

    def run(self) -> None:
        """Same loop as FedAvgLR.run, with a stop check at the end of every round."""
        self.info(f"starting Federated Averaging Newton Raphson with early stopping (at most {self.num_rounds} rounds) ...")
        model = self.load_model()
        model.start_round = self.start_round
        model.total_rounds = self.num_rounds
        self.fl_ctx.set_prop(AppConstants.NUM_ROUNDS, self.num_rounds, private=True, sticky=False)
        quiet, history, stopped_early = 0, [], False  # history: the model numbers after every round
        for self.current_round in range(self.start_round, self.start_round + self.num_rounds):
            self.info(f"Round {self.current_round} started.")
            clients = self.sample_clients(self.num_clients)
            model.current_round = self.current_round
            self.fl_ctx.set_prop(AppConstants.CURRENT_ROUND, self.current_round, private=True, sticky=False)
            self.event(AppEventType.ROUND_STARTED)
            self._last_change = float("inf")  # a round whose aggregator is skipped must not reuse the last round's change
            results = self.send_model_and_wait(targets=clients, data=model)
            if self.abort_signal and self.abort_signal.triggered:
                self.info("aborted while waiting for client results.")
                return
            self.update_model(model, self.aggregate(results, aggregate_fn=self.newton_raphson_aggregator_fn))
            self.save_model(model)
            self.event(AppEventType.ROUND_DONE)
            history.append(np.array(model.params[NPConstants.NUMPY_KEY], dtype=float, copy=True))

            quiet = quiet + 1 if self._last_change < self.stop_below else 0
            self.info(f"EARLY-STOP round {self.current_round + 1}: biggest change {self._last_change:.5f} "
                      f"({'below' if self._last_change < self.stop_below else 'above'} {self.stop_below}); "
                      f"quiet rounds in a row: {quiet} of {self.patience}")
            if quiet >= self.patience:
                self.info(f"EARLY-STOP: stopping after round {self.current_round + 1} of at most {self.num_rounds}")
                stopped_early = True
                break

        k = self.average_last
        averaged = k > 1 and len(history) >= 2 * k
        if averaged:
            last = np.mean(history[-k:], axis=0)
            moved = float(np.abs(last - history[-1]).max())
            model.params[NPConstants.NUMPY_KEY] = last.astype(model.params[NPConstants.NUMPY_KEY].dtype)
            self.save_model(model)
            self.info(f"AVERAGING: the saved model is the average of the last {k} rounds ({len(history) - k + 1} to {len(history)}); "
                      f"it differs from the final round's numbers by at most {moved:.5f}")
        elif k > 1:
            self.info(f"AVERAGING: skipped, only {len(history)} rounds ran and at least {2 * k} are needed (so the average cannot include rounds still climbing)")
        self._save_received(len(history), stopped_early, k if averaged else 1)
        self.info("Finished FedAvg.")

    def _save_received(self, rounds_run, stopped_early, averaged_over):
        """Keep the last round's received reports beside weights.npy, so they come back with the job's results."""
        if self._received is None:
            return
        g, h, n = self._received
        folder = os.path.join(self.fl_ctx.get_workspace().get_result_root(self.fl_ctx.get_job_id()), "models")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "server_received_last_round.npz")
        np.savez(path, gradient=g, hessian=h, n_hospitals=n, rounds_run=rounds_run, max_rounds=self.num_rounds,
                 stopped_early=stopped_early, averaged_over=averaged_over, stop_below=self.stop_below)
        self.info(f"RESULTS: saved the last round's received reports ({n} hospitals, round {rounds_run}) to {path}")
