"""Multi-target tracking: merged detections, gated GNN association.

Phase B of the multi-target roadmap. Unlike :class:`RadarTracker` (one
track, perfect association), :class:`MultiTracker` consumes a merged,
**unlabelled** detection stream and maintains any number of tracks:

1. every track predicts to the scan time,
2. candidate detections are gated by Mahalanobis distance (chi-squared
   threshold, 3 dof for the converted position), and a
   global-nearest-neighbour assignment picks the lowest-total-cost
   pairing,
3. unassigned detections initialise new tracks,
4. unmatched tracks coast; after ``max_missed_scans`` consecutive
   unmatched scans they are deleted (their history keeps whatever was
   estimated while alive).

The truth labels attached to :class:`~models.radar_measurement.MergedScan`
are evaluation-only: they never reach the association logic. The result
carries them (in ``labelled_updates`` and ``track_labels``) so tests and
plots can score association quality — track swaps, per-target RMSE.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from config import KalmanConfig, MeasurementErrorConfig
from estimation.kalman_filter import KalmanFilter, RadarTracker, TrackHistory
from models.radar_measurement import MergedScan
from models.state import STATE_DIM
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

#: chi-squared gates at the ~99.9 % quantile, for 3-dof (converted) and
#: 4-dof (EKF with radial velocity) innovation dimensions
CHI2_GATE_3DOF = 16.27
CHI2_GATE_4DOF = 21.11
_GATES = {3: CHI2_GATE_3DOF, 4: CHI2_GATE_4DOF}


@dataclass
class _Track:
    """Mutable internal per-track state."""

    id: int
    kf: KalmanFilter
    last_time: float
    missed_scans: int = 0
    n_updates: int = 0
    times: list[float] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    covariances: list[np.ndarray] = field(default_factory=list)
    updated: list[bool] = field(default_factory=list)
    nis: list[float] = field(default_factory=list)
    labels: list[int | None] = field(default_factory=list)  # evaluation only

    def record(self, time: float, kf: KalmanFilter, updated: bool, nis: float, label: int | None) -> None:
        self.times.append(time)
        self.states.append(kf.x.copy())
        self.covariances.append(kf.P.copy())
        self.updated.append(updated)
        self.nis.append(nis)
        self.labels.append(label)

    def finalize(self) -> TrackHistory:
        return TrackHistory(
            times=np.array(self.times, dtype=float),
            states=np.array(self.states, dtype=float).reshape(-1, STATE_DIM),
            covariances=np.array(self.covariances, dtype=float).reshape(-1, STATE_DIM, STATE_DIM),
            updated=np.array(self.updated, dtype=bool),
            nis=np.array(self.nis, dtype=float),
        )


@dataclass(frozen=True)
class LabelledUpdate:
    """One measurement update, tagged with the truth label (evaluation only)."""

    track_id: int
    label: int
    time: float
    position: np.ndarray


@dataclass
class MultiTrackResult:
    """Output of :meth:`MultiTracker.run`.

    Attributes:
        tracks: Per-track history (created order by id); deleted tracks
            keep the history accumulated while alive.
        track_ids: Track id per entry of ``tracks``.
        associations: Per scan: ``{track_id: truth label}`` for every
            updated track (evaluation only).
        track_labels: Per track, per sample: truth label of the update at
            that sample, or ``None`` for coasted samples (evaluation only).
        deleted_track_ids: Tracks removed by the miss counter.
        n_scans: Number of merged scans processed.
    """

    tracks: list[TrackHistory]
    track_ids: list[int]
    associations: list[dict[int, int]]
    track_labels: list[list[int | None]]
    labelled_updates: list[LabelledUpdate]
    deleted_track_ids: list[int]
    n_scans: int


def _gnn_assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """Smallest-total-cost assignment of tracks to detections.

    Brute force over the smaller dimension — appropriate for the handful
    of tracks this simulation carries. Pairs gated out carry ``inf`` cost
    and invalidate any assignment that uses them.
    """
    n_tr, n_det = cost.shape
    if n_tr == 0 or n_det == 0:
        return []
    best_pairs: list[tuple[int, int]] = []
    best_cost = np.inf
    if n_tr <= n_det:
        for perm in itertools.permutations(range(n_det), n_tr):
            c = float(sum(cost[ti, di] for ti, di in enumerate(perm)))
            if c < best_cost:
                best_cost, best_pairs = c, list(enumerate(perm))
    else:
        for perm in itertools.permutations(range(n_tr), n_det):
            c = float(sum(cost[ti, di] for di, ti in enumerate(perm)))
            if c < best_cost:
                best_cost, best_pairs = c, [(ti, di) for di, ti in enumerate(perm)]
    if not np.isfinite(best_cost):
        return []
    return best_pairs


class MultiTracker:
    """Gated GNN multi-target tracker over a merged detection stream.

    Args:
        config: Filter settings (same as :class:`RadarTracker`).
        radar_position: Fixed radar location, ENU [m].
        measurement_noise: Radar noise the filter assumes (1-sigma).
        gating_threshold: Mahalanobis distance gate (chi-squared, 3 dof).
        max_missed_scans: Consecutive unmatched scans before a track is
            deleted.
    """

    def __init__(
        self,
        config: KalmanConfig,
        radar_position: np.ndarray,
        measurement_noise: MeasurementErrorConfig,
        gating_threshold: float | None = None,
        max_missed_scans: int = 5,
        maturation_updates: int = 3,
        immature_gate_scale: float = 8.0,
    ) -> None:
        self._single = RadarTracker(config, radar_position, measurement_noise)
        dimension = 3 if config.mode == "converted" else 4
        self.gating_threshold = float(_GATES[dimension] if gating_threshold is None else gating_threshold)
        self.max_missed_scans = int(max_missed_scans)
        # A freshly initialised track's velocity error is still tens of m/s
        # while its covariance has already collapsed after the first update,
        # so young tracks get an inflated gate until they mature.
        self.maturation_updates = int(maturation_updates)
        self.immature_gate_scale = float(immature_gate_scale)

    def run(self, scans: list[MergedScan]) -> MultiTrackResult:
        """Track all targets through the merged, unlabelled scan stream."""
        tracks: list[_Track] = []
        next_id = 0
        labels_by_id: dict[int, list[int | None]] = {}
        associations: list[dict[int, int]] = []
        labelled: list[LabelledUpdate] = []
        deleted: list[int] = []
        finished: dict[int, TrackHistory] = {}
        n_scans = 0

        for scan in scans:
            n_scans += 1
            for tr in tracks:
                tr.kf.predict(scan.time - tr.last_time)
                tr.last_time = scan.time

            cost = np.full((len(tracks), len(scan.detections)), np.inf)
            for ti, tr in enumerate(tracks):
                gate = self.gating_threshold * (self.immature_gate_scale if tr.n_updates < self.maturation_updates else 1.0)
                for di, det in enumerate(scan.detections):
                    y, S = self._single.innovation(tr.kf, det.as_array())
                    d2 = float(y @ np.linalg.solve(S, y))
                    if d2 <= gate:
                        cost[ti, di] = d2
            pairs = _gnn_assign(cost)
            matched_tracks = {ti for ti, _ in pairs}
            matched_dets = {di for _, di in pairs}

            scan_assoc: dict[int, int] = {}
            for ti, di in sorted(pairs):
                tr = tracks[ti]
                det = scan.detections[di]
                label = scan.truth_labels[di]
                nis = self._single.update(tr.kf, det.as_array())
                tr.n_updates += 1
                tr.missed_scans = 0  # a successful update revives the track
                tr.record(scan.time, tr.kf, True, nis, label)
                scan_assoc[tr.id] = label
                if label is not None:
                    labelled.append(LabelledUpdate(tr.id, label, scan.time, tr.states[-1][:3].copy()))

            for ti, tr in enumerate(tracks):
                if ti not in matched_tracks:
                    tr.missed_scans += 1
                    tr.record(scan.time, tr.kf, False, np.nan, None)

            survivors = []
            for tr in tracks:
                if tr.missed_scans > self.max_missed_scans:
                    deleted.append(tr.id)
                    finished[tr.id] = tr.finalize()
                else:
                    survivors.append(tr)
            tracks = survivors

            for di, det in enumerate(scan.detections):
                if di in matched_dets:
                    continue
                label = scan.truth_labels[di]
                kf = self._single.initialise(det.as_array())
                tr = _Track(id=next_id, kf=kf, last_time=scan.time)
                labels_by_id[tr.id] = tr.labels
                next_id += 1
                tr.record(scan.time, kf, True, np.nan, label)
                tracks.append(tr)
                scan_assoc[tr.id] = label
                if label is not None:
                    labelled.append(LabelledUpdate(tr.id, label, scan.time, tr.states[-1][:3].copy()))

            associations.append(scan_assoc)

        for tr in tracks:
            finished[tr.id] = tr.finalize()
        order = sorted(finished)
        return MultiTrackResult(
            tracks=[finished[i] for i in order],
            track_ids=order,
            associations=associations,
            track_labels=[labels_by_id[i] for i in order],
            labelled_updates=labelled,
            deleted_track_ids=deleted,
            n_scans=n_scans,
        )


def majority_labels(result: MultiTrackResult) -> list[int | None]:
    """Per track: the truth label it was most often updated with (evaluation only)."""
    votes: list[dict[int, int]] = [{} for _ in result.tracks]
    id_to_index = {tid: i for i, tid in enumerate(result.track_ids)}
    for u in result.labelled_updates:
        v = votes[id_to_index[u.track_id]]
        v[u.label] = v.get(u.label, 0) + 1
    return [max(v, key=v.get) if v else None for v in votes]


def swap_count(result: MultiTrackResult) -> int:
    """Number of label changes along each track's update sequence.

    A swap means a track switched targets — the classic multi-target
    association failure around crossing routes.
    """
    last: dict[int, int] = {}
    swaps = 0
    for u in result.labelled_updates:
        prev = last.get(u.track_id)
        if prev is not None and prev != u.label:
            swaps += 1
        last[u.track_id] = u.label
    return swaps


def rmse_by_label(result: MultiTrackResult, truths: list) -> dict[int, float]:
    """Position RMSE per truth label, over that label's labelled updates."""
    sq: dict[int, list[float]] = {}
    for u in result.labelled_updates:
        err = u.position - truths[u.label].interpolate(u.time)[:3]
        sq.setdefault(u.label, []).append(float(err @ err))
    return {label: float(np.sqrt(np.mean(v))) for label, v in sq.items()}
