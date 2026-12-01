"""
Metrics of a binary prediction, per window and per incident (OFP).

Shared by P05 (offline evaluation) and P07 (evaluation of the deployed service),
so that both phases measure in exactly the same way.
"""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def scores_at(y, score, threshold):
    pred = (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def pr_auc(y, score):
    return float(average_precision_score(y, score)) if y.sum() > 0 else None


def roc_auc(y, score):
    return float(roc_auc_score(y, score)) if 0 < y.sum() < y.size else None


def best_f1_threshold(y, score):
    """Threshold with the highest F1 (0.5 if there are no positives)."""
    if y.sum() == 0:
        return 0.5
    p, r, t = precision_recall_curve(y, score)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)[:-1]
    return float(t[int(np.argmax(f1))]) if t.size else 0.5


def cover_seconds(window_strategy, step_s, ow_s):
    """
    Time that one window covers, for the false alarms per day:
      synchro   a window every step; a missing window means that no prediction was possible
                (missing data, window discarded): each window covers one step
      others    windows only where there are events; until the next window the last one still
                observes the plant: each window covers up to its OW
    """
    return step_s if window_strategy == "synchro" else ow_s


def covered_days(t0, cover_s):
    """Days covered by the windows starting at t0, each covering [t0, t0 + cover_s)."""
    t0 = np.unique(np.asarray(t0))
    if t0.size == 0:
        return 0.0
    return float(np.minimum(np.diff(t0), cover_s).sum() + cover_s) / 86400


def incident_evaluation(t0, label, episode, rows, pred, step_s, hold_s=0, cover_s=None):
    """
    OFP evaluation by incident (episode) on the windows `rows` (in time order) with predictions
    `pred` (0/1):
      anticipated incident  at least one of its positive windows is predicted positive
                            (a warning raised with the lead time LT and period PW)
      alarm                 a run of consecutive evaluated windows predicted positive, each one
                            starting at most max(step_s, hold_s) after the previous one
                            (hold_s = PW·Tu: the warnings of the run overlap)
      false alarm           an alarm that contains no positive window
      false alarms per day  false alarms ÷ days covered by the windows (covered_days; each window
                            covers cover_s, see cover_seconds; default: one step)
    """
    rows = np.asarray(rows)
    pos = label[rows] == 1
    incidents = np.unique(episode[rows][pos])
    anticipated = np.unique(episode[rows][pos & (pred == 1)])
    hit = np.flatnonzero(pred == 1)
    new_alarm = np.ones(hit.size, bool)
    new_alarm[1:] = (np.diff(t0[rows][hit]) > max(step_s, hold_s)) | (np.diff(hit) != 1)
    alarm_id = np.cumsum(new_alarm) - 1
    alarms = int(new_alarm.sum())
    true_alarms = np.unique(alarm_id[pos[hit]]).size if hit.size else 0
    days = covered_days(t0[rows], cover_s or step_s)
    return {"incidents": int(incidents.size), "anticipated": int(anticipated.size),
            "incident_recall": anticipated.size / incidents.size if incidents.size else None,
            "alarms": alarms, "false_alarms": alarms - int(true_alarms), "days": days,
            "false_alarms_per_day": (alarms - int(true_alarms)) / days if days else None}


def incidents(occ: np.ndarray, gap_s: float) -> np.ndarray:
    """
    Incident (episode) of every occurrence of a target event: consecutive occurrences closer
    than EPISODE_GAP (gap_s seconds) belong to the same incident (OFP event coalescence).
    `occ` must be sorted. Returns 0, 1, 2… per occurrence.
    """
    occ = np.asarray(occ)
    if occ.size == 0:
        return np.zeros(0, np.int32)
    return np.concatenate([[0], np.cumsum(np.diff(occ) > gap_s)]).astype(np.int32)


def window_incidents(target_time: np.ndarray, occ: np.ndarray, occ_incident: np.ndarray) -> np.ndarray:
    """Incident of every window from the instant of its first target event (-1: negative window)."""
    out = np.full(target_time.size, -1, np.int32)
    pos = target_time >= 0
    if pos.any():
        out[pos] = occ_incident[np.searchsorted(occ, target_time[pos])]
    return out
