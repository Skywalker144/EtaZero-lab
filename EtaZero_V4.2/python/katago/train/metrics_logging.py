import logging
import math
import json
import sys
import warnings
import numpy as np


class TrainingFileHandler(logging.FileHandler):
    """Retire a failed file without affecting stderr or the training checkpoint."""
    def handleError(self, record):
        error = sys.exc_info()[1]
        if not isinstance(error, OSError):
            return super().handleError(record)
        warnings.warn(f'Cannot write training log {self.baseFilename}: {error}', RuntimeWarning)
        self.setLevel(logging.CRITICAL + 1)
        self.close()

    def close(self):
        try:
            super().close()
        except OSError as error:
            warnings.warn(f'Cannot close training log {self.baseFilename}: {error}', RuntimeWarning)


def training_log_handlers(path, rank):
    handlers = []
    try:
        handlers.append(TrainingFileHandler(path, mode='a'))
    except OSError as error:
        warnings.warn(f'Cannot open training log {path}: {error}', RuntimeWarning)
    if rank == 0 or not handlers:
        handlers.append(logging.StreamHandler())
    return handlers


def open_metrics_log(path):
    try:
        return open(path, 'a')
    except OSError as error:
        warnings.warn(f'Cannot open metric log {path}: {error}', RuntimeWarning)
        return None


def close_metrics_log(stream):
    if stream is not None:
        try:
            stream.close()
        except OSError as error:
            warnings.warn(f'Cannot close metric log {stream.name}: {error}', RuntimeWarning)

# _sum metrics dict entries will get reported as a moving average of their values
# _batch metrics dict entries will reported as the average per-batch value over the time since the last log
# All other values will get reported as a total sum across the entire run so far.

def accumulate_metrics(metric_sums, metric_weights, metrics, batch_size, decay, new_weight):
    if decay != 1.0:
        for metric in metric_sums:
            if metric.endswith("_sum"):
                metric_sums[metric] *= decay
                metric_weights[metric] *= decay

    for metric in metrics:
        if metric.endswith("_sum"):
            metric_sums[metric] += metrics[metric] * new_weight
            metric_weights[metric] += batch_size * new_weight
        elif metric.endswith("_batch"):
            metric_sums[metric] += metrics[metric] * new_weight
            metric_weights[metric] += 1 * new_weight
        else:
            metric_sums[metric] += metrics[metric]
            metric_weights[metric] += batch_size

def log_metrics(metric_sums, metric_weights, metrics, metrics_out):
    metrics_to_print = {}
    for metric in metric_sums:
        # Lookahead can give every observation so far zero logging weight.
        if metric.endswith(("_sum", "_batch")) and metric_weights[metric] == 0:
            continue
        if metric.endswith("_sum"):
            metrics_to_print[metric[:-4]] = np.float64(metric_sums[metric]) / metric_weights[metric]
        elif metric.endswith("_batch"):
            metrics_to_print[metric] = np.float64(metric_sums[metric]) / metric_weights[metric]
            metric_sums[metric] *= 0.001
            metric_weights[metric] *= 0.001
        else:
            metrics_to_print[metric] = metric_sums[metric]
    for metric in metrics:
        if metric not in metric_sums:
            metrics_to_print[metric] = metrics[metric]

    logging.info(", ".join(["%s = %f" % (metric, metrics_to_print[metric]) for metric in metrics_to_print]))
    if metrics_out is not None:
        line = json.dumps(metrics_to_print) + "\n"
        try:
            metrics_out.write(line)
            metrics_out.flush()
        except OSError as error:
            warnings.warn(f'Cannot write metric log {metrics_out.name}: {error}', RuntimeWarning)
            close_metrics_log(metrics_out)
            return None
    return metrics_out

def clear_metric_nonfinite(metric_sums, metric_weights):
    for metric in metric_sums:
        if not math.isfinite(metric_sums[metric]):
            logging.warning(f"NONFINITE VALUE OF METRIC {metric}, CLEARING IT BACK TO EMPTY")
            metric_sums[metric] = 0.0
            metric_weights[metric] = 0.0
