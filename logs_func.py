import os
import logging
import pandas as pd
from datetime import datetime, date as date_cls, timezone


# OpenTelemetry 
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter


def _compute_logs_endpoint() -> str:
    """Prefer OTEL_EXPORTER_OTLP_LOGS_ENDPOINT; else derive from OTEL_EXPORTER_OTLP_ENDPOINT."""
    logs_ep = os.getenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT")
    if logs_ep:
        return logs_ep
    base = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    return base.rstrip("/") + "/v1/logs"


def init_otlp_logging(service_name: str = "radar-tracker"):
    """
    Initialize OpenTelemetry logging pipeline with OTLP/HTTP exporter.
    Returns (logger, provider) so you can force_flush()/shutdown().
    """
    resource = Resource.create({"service.name": service_name})
    provider = LoggerProvider(resource=resource)
    exporter = OTLPLogExporter(endpoint=_compute_logs_endpoint())
    # processor = BatchLogRecordProcessor(exporter)
    processor = SimpleLogRecordProcessor(exporter)

    provider.add_log_record_processor(processor)

    handler = LoggingHandler(level=logging.INFO, logger_provider=provider)
    logger = logging.getLogger("radar_to_loki")
    logger.setLevel(logging.INFO)
    logger.propagate = False     # avoid double logging
    logger.handlers = []         # avoid duplicates on re-run
    logger.addHandler(handler)
    return logger, provider


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def send_deleted_logs(
    logger: logging.Logger,
    df: pd.DataFrame,
    track_col: str = "data.trk_id",
    event_ts_col: str = "event_ts",
    log_type: str = "deleted_track",
    return_table: bool = False,
) -> int | tuple[int, pd.DataFrame]:
    """
    Emit logs for *deleted-type tracks*:
      - At the track's first timestamp:  "Track {track_id} detected. Suspected as a deleted type track"
      - At the track's last  timestamp:  "Track {track_id} ended"

    Expect `df` to already be filtered to the deleted-type tracks. Timestamps
    are taken from `event_ts_col` and passed to `emit_with_event_time` so the
    log entry time matches the data time. All timestamp attributes are ISO-8601
    strings for OTLP exporter compatibility.
    """
    if track_col not in df or event_ts_col not in df:
        raise KeyError(
            f"send_deleted_logs: missing required columns: {track_col!r} and/or {event_ts_col!r}"
        )

    work = df.dropna(subset=[track_col]).copy()
    work["__evt"] = pd.to_datetime(work[event_ts_col], utc=True, errors="coerce")

    # One span per track: first/last timestamps and count
    spans = (
        work.groupby(track_col, dropna=False)
            .agg(start_evt=("__evt", "min"), end_evt=("__evt", "max"), point_count=("__evt", "size"))
            .reset_index()
    )

    def _norm_id(v):
        try:
            return int(v) if str(v).lstrip("-").isdigit() else str(v)
        except Exception:
            return str(v)

    def _ts_attr(v):
        """ISO8601 string for OTLP-safe attributes."""
        if isinstance(v, pd.Timestamp):
            if v.tzinfo is None:
                v = v.tz_localize("UTC")
            return v.isoformat()
        if isinstance(v, datetime):
            if v.tzinfo is None:
                v = v.replace(tzinfo=timezone.utc)
            return pd.Timestamp(v).isoformat()
        try:
            v2 = pd.to_datetime(v, utc=True, errors="coerce")
            if pd.isna(v2):
                return str(v)
            return v2.isoformat()
        except Exception:
            return str(v)

    sent = 0
    out_rows: list[dict] = []

    for _, row in spans.iterrows():
        start_ts = row["start_evt"]
        end_ts   = row["end_evt"]
        if pd.isna(start_ts):
            continue
        tid = row[track_col]
        tid_norm = _norm_id(tid)

        # DETECTED at start time
        attrs_detect = _drop_none({
            "log_type": log_type,
            "event": "detected",
            "track_id": tid_norm,
            "point_count": int(row.get("point_count", 0)),
            "start_ts": _ts_attr(start_ts),
        })
        body_detect = f"Track {tid_norm} detected. Suspected as a deleted type track"
        emit_with_event_time(logger, body_detect, attrs_detect, start_ts)
        sent += 1

        # ENDED at end time (if available)
        if pd.notna(end_ts):
            attrs_end = _drop_none({
                "log_type": log_type,
                "event": "ended",
                "track_id": tid_norm,
                "end_ts": _ts_attr(end_ts),
            })
            body_end = f"Track {tid_norm} ended"
            emit_with_event_time(logger, body_end, attrs_end, end_ts)
            sent += 1

        if return_table:
            out_rows.append({
                "track_id": tid_norm,
                "start_ts": start_ts,
                "end_ts": end_ts if pd.notna(end_ts) else None,
                "point_count": int(row.get("point_count", 0)),
            })

    if return_table:
        return sent, pd.DataFrame(out_rows)
    return sent

def send_short_logs(
    logger: logging.Logger,
    df: pd.DataFrame,
    track_col: str = "data.trk_id",
    event_ts_col: str = "event_ts",
    log_type: str = "short_track",
    return_table: bool = False,
) -> int | tuple[int, pd.DataFrame]:
    """
    Emit logs for *short tracks*:
      - At the track's first timestamp:  "Track {track_id} detected. Suspected as a short track"
      - At the track's last  timestamp:  "Track {track_id} ended"

    Expect `df` to already be filtered to the short tracks (e.g., `df_short`).
    Timestamps are taken from `event_ts_col` and passed to `emit_with_event_time`
    so the log entry time matches the data time. All timestamp attributes are
    rendered as ISO-8601 strings for OTLP exporter compatibility.
    """
    if track_col not in df or event_ts_col not in df:
        raise KeyError(
            f"send_short_logs: missing required columns: {track_col!r} and/or {event_ts_col!r}"
        )

    work = df.dropna(subset=[track_col]).copy()
    work["__evt"] = pd.to_datetime(work[event_ts_col], utc=True, errors="coerce")

    # One span per track: first/last timestamps and count
    spans = (
        work.groupby(track_col, dropna=False)
            .agg(start_evt=("__evt", "min"), end_evt=("__evt", "max"), point_count=("__evt", "size"))
            .reset_index()
    )

    def _norm_id(v):
        try:
            return int(v) if str(v).lstrip("-").isdigit() else str(v)
        except Exception:
            return str(v)

    def _ts_attr(v):
        """ISO8601 string for OTLP-safe attributes."""
        if isinstance(v, pd.Timestamp):
            if v.tzinfo is None:
                v = v.tz_localize("UTC")
            return v.isoformat()
        if isinstance(v, datetime):
            if v.tzinfo is None:
                v = v.replace(tzinfo=timezone.utc)
            return pd.Timestamp(v).isoformat()
        try:
            v2 = pd.to_datetime(v, utc=True, errors="coerce")
            if pd.isna(v2):
                return str(v)
            return v2.isoformat()
        except Exception:
            return str(v)

    sent = 0
    out_rows: list[dict] = []

    for _, row in spans.iterrows():
        start_ts = row["start_evt"]
        end_ts   = row["end_evt"]
        if pd.isna(start_ts):
            continue
        tid = row[track_col]
        tid_norm = _norm_id(tid)

        # DETECTED at start time
        attrs_detect = _drop_none({
            "log_type": log_type,
            "event": "detected",
            "track_id": tid_norm,
            "point_count": int(row.get("point_count", 0)),
            "start_ts": _ts_attr(start_ts),
        })
        body_detect = f"Track {tid_norm} detected. Suspected as a short track"
        emit_with_event_time(logger, body_detect, attrs_detect, start_ts)
        sent += 1

        # ENDED at end time (if available)
        if pd.notna(end_ts):
            attrs_end = _drop_none({
                "log_type": log_type,
                "event": "ended",
                "track_id": tid_norm,
                "end_ts": _ts_attr(end_ts),
            })
            body_end = f"Track {tid_norm} ended"
            emit_with_event_time(logger, body_end, attrs_end, end_ts)
            sent += 1

        if return_table:
            out_rows.append({
                "track_id": tid_norm,
                "start_ts": start_ts,
                "end_ts": end_ts if pd.notna(end_ts) else None,
                "point_count": int(row.get("point_count", 0)),
            })

    if return_table:
        return sent, pd.DataFrame(out_rows)
    return sent

def send_break_logs(
    # need revision of the errors (try, exeption, raise...)!!!!!
    logger: logging.Logger,
    df: pd.DataFrame,
    tod_col: str = "event_ts",
    track_col: str = "data.trk_id",
    cluster_col_preferred: str = "st_cluster_id_pure",
    cluster_col_fallback: str = "st_cluster_id",
    event_ts_col: str = "event_ts",
    log_type: str = "track_break",
    return_table: bool = False,
) -> int | tuple[int, pd.DataFrame]:
    
    
    if track_col not in df or tod_col not in df:
        raise KeyError(f"send_break_logs: missing {track_col!r} or {tod_col!r}")
    if event_ts_col not in df:
        raise KeyError(
            f"send_break_logs: missing {event_ts_col!r}. Did you call add_date_to_tod(...)?"
        )

    if cluster_col_preferred in df:
        cluster_col = cluster_col_preferred
        work = df.copy()
    elif cluster_col_fallback in df:
        cluster_col = cluster_col_fallback
        work = df.copy()
        mode_by_track = (
            work.groupby(track_col)[cluster_col]
                .agg(lambda s: s.value_counts(dropna=False).index[0] if len(s) else -1)
        )
        work[cluster_col + "_pure"] = work[track_col].map(mode_by_track)
        cluster_col = cluster_col + "_pure"
    else:
        raise KeyError("send_break_logs: neither st_cluster_id_pure nor st_cluster_id present")

    work = work.dropna(subset=[track_col]).copy()
    work["__evt"] = pd.to_datetime(work[event_ts_col], utc=True, errors="coerce")
    work["_ts"] = work[tod_col]

    
    spans = (
        work.groupby([cluster_col, track_col], dropna=False)
            .agg(
                start_evt=("__evt", "min"),
                end_evt=("__evt", "max"),
                start_TOD_s=("_ts", "min"),
                end_TOD_s=("_ts", "max"),
                point_count=("__evt", "size"),
            )
            .reset_index()
    )

    def _norm_id(v):
        try:
            return int(v) if str(v).lstrip("-").isdigit() else str(v)
        except Exception:
            return str(v)

    def _ts_attr(v):
        """Make an attribute-safe timestamp value (str) for OTEL."""
        if isinstance(v, pd.Timestamp):
            if v.tzinfo is None:
                v = v.tz_localize("UTC")
            return v.isoformat()
        if isinstance(v, datetime):
            if v.tzinfo is None:
                v = v.replace(tzinfo=timezone.utc)
            return pd.Timestamp(v).isoformat()
        try:
            v2 = pd.to_datetime(v, utc=True, errors="coerce")
            if pd.isna(v2):
                return str(v)
            return v2.isoformat()
        except Exception:
            return str(v)

    sent = 0
    break_rows: list[dict] = []

    for cid, g in spans.groupby(cluster_col, sort=False):
        try:
            if int(cid) == -1:
                continue
        except Exception:
            if cid == -1:
                continue

        g = g.sort_values("start_evt").reset_index(drop=True)
        for i in range(1, len(g)):
            prev = g.iloc[i - 1]
            curr = g.iloc[i]

            prev_tid = prev[track_col]
            curr_tid = curr[track_col]
            start_ts = curr["start_evt"]
            end_ts = curr["end_evt"]
            if pd.isna(start_ts):
                continue

            prev_tid_norm = _norm_id(prev_tid)
            curr_tid_norm = _norm_id(curr_tid)
            cid_norm = _norm_id(cid)

            attrs_detect = _drop_none({
                "log_type": log_type,
                "event": "detected",
                "cluster_id": cid_norm,
                "previous_track_id": prev_tid_norm,
                "prev_track_id": prev_tid_norm,
                "track_id": curr_tid_norm,
                "start_ts": _ts_attr(start_ts),   # <- SAFE STRING
            })
            
            body_detect = f"Track {curr_tid_norm} detected. Suspected as break from track {prev_tid_norm} (target {cid_norm})"
            
            emit_with_event_time(logger, body_detect, attrs_detect, start_ts)
            sent += 1

            if not pd.isna(end_ts):
                attrs_end = _drop_none({
                    "log_type": log_type,
                    "event": "ended",
                    "cluster_id": cid_norm,
                    "track_id": curr_tid_norm,
                    "end_ts": _ts_attr(end_ts),   # <- SAFE STRING
                })
                body_end = f"Track {curr_tid_norm} ended"
                emit_with_event_time(logger, body_end, attrs_end, end_ts)
                sent += 1

            if return_table:
                break_rows.append({
                    "cluster_id": cid_norm,
                    "previous_track_id": prev_tid_norm,
                    "track_id": curr_tid_norm,
                    "previous_end_ts": prev["end_evt"],
                    "start_ts": start_ts,
                    "end_ts": end_ts if pd.notna(end_ts) else None,
                })

    if return_table:
        return sent, pd.DataFrame(break_rows)
    return sent

def emit_with_event_time(py_logger: logging.Logger, body: str, attributes: dict, event_ts) -> None:
    """Send a single log line whose *entry timestamp* is taken from `event_ts`.

    For **python-logging-loki** the safest override is to set `record.created`
    (float seconds since epoch) and `record.msecs`. Many handlers (including
    LokiHandler) derive the pushed log timestamp from `record.created`.

    We also keep OTLP/stdlib in sync via the same fields.
    """
    # Normalize to pandas.Timestamp UTC
    if isinstance(event_ts, pd.Timestamp):
        ts = event_ts.tz_convert("UTC") if event_ts.tzinfo is not None else event_ts.tz_localize("UTC")
    elif isinstance(event_ts, datetime):
        ts = pd.Timestamp(event_ts, tz="UTC") if event_ts.tzinfo is None else pd.Timestamp(event_ts).tz_convert("UTC")
    else:
        ts = pd.to_datetime(event_ts, utc=True, errors="coerce")

    if pd.isna(ts):
        ts = pd.Timestamp.utcnow().tz_localize("UTC")

    epoch_sec = ts.value / 1_000_000_000  # float seconds

    rec = py_logger.makeRecord(
        name=py_logger.name,
        level=logging.INFO,
        fn="",
        lno=0,
        msg=body,
        args=(),
        exc_info=None,
        extra={
            # custom attributes go under this key; Loki will store them in the JSON
            "otel.attributes": attributes,
        },
    )

    # Force the record's time to our desired event time
    rec.created = epoch_sec
    rec.msecs = (epoch_sec - int(epoch_sec)) * 1000.0

    py_logger.handle(rec)
