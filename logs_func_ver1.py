import os
import logging
import pandas as pd
import numpy as np
from datetime import datetime, date as timezone


# OpenTelemetry 
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter


def int_or_nan(x):
    if pd.isna(x):
        return np.nan
    try:
        return int(x)
    except Exception:
        try:
            return int(float(x))
        except Exception:
            return np.nan

def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}

def _norm_id(v):
    try:
        return int(v) if str(v).lstrip("-").isdigit() else str(v)
    except Exception:
        return str(v)

# def _is_na_datetime(v):

#     if pd.isna(v):
#         return str(v)
#     return v2.isoformat()




def init_otlp_logging(service_name: str = "radar-tracker", otel_endpoint: str = "http://localhost:4318/v1/logs"):
    """
    Initialize OpenTelemetry logging pipeline with OTLP/HTTP exporter.
    Returns (logger, provider) so you can force_flush()/shutdown().
    """
    resource = Resource.create({"service.name": service_name})
    provider = LoggerProvider(resource=resource)
    exporter = OTLPLogExporter(endpoint=otel_endpoint)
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

def send_deleted_logs(
    logger: logging.Logger,
    df: pd.DataFrame,
    track_col: str = "data.trk_id",
    event_ts_col: str = "event_ts",
    log_type: str = "deleted_track",
    return_table: bool = False,
) -> int | tuple[int, pd.DataFrame]:
    """
    Emit logs for "deleted" tracks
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

    log_counter = 0
    out_rows: list[dict] = []

    for _, row in spans.iterrows():
        start_ts = row["start_evt"].isoformat()
        end_ts   = row["end_evt"].isoformat()
        if pd.isna(start_ts):
            continue
        tid = row[track_col]
        tid_norm = _norm_id(tid)

        # DETECTED at start time
        attrs_detect = _drop_none({
            "log_type": log_type,
            "event": "delete type",
            "track_id": tid_norm,
            "point_count": int(row.get("point_count", 0)),
            "start_ts": start_ts,
        })
        body_detect = f"Track {tid_norm} detected. Suspected as a deleted type track."
        
        emit_with_event_time(logger, body_detect, attrs_detect, start_ts)
        log_counter += 1

        if return_table:
            out_rows.append({
                "track_id": tid_norm,
                "start_ts": start_ts,
                "end_ts": end_ts if pd.notna(end_ts) else None,
                "point_count": int(row.get("point_count", 0)),
            })

    if return_table:
        return log_counter, pd.DataFrame(out_rows)
    return log_counter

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
    work = df.copy()
    work = df.dropna(subset=[track_col]).copy()
    work["__evt"] = pd.to_datetime(work[event_ts_col], utc=True, errors="coerce")

    # One span per track: first/last timestamps and count
    spans = (
        work.groupby(track_col, dropna=False)
            .agg(start_evt=("__evt", "min"), end_evt=("__evt", "max"), point_count=("__evt", "size"))
            .reset_index()
    )

    log_counter = 0
    out_rows: list[dict] = []

    for _, row in spans.iterrows():
        start_ts = row["start_evt"].isoformat()
        end_ts   = row["end_evt"].isoformat()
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
            "start_ts": start_ts,
        })
        body_detect = f"Track {tid_norm} detected. Suspected as a short track."
        emit_with_event_time(logger, body_detect, attrs_detect, start_ts)
        log_counter += 1

        # ENDED at end time (if available)
        if pd.notna(end_ts):
            attrs_end = _drop_none({
                "log_type": log_type,
                "event": "ended",
                "track_id": tid_norm,
                "end_ts": end_ts,
            })
            body_end = f"Track {tid_norm} ended"
            emit_with_event_time(logger, body_end, attrs_end, end_ts)
            log_counter += 1

        if return_table:
            out_rows.append({
                "track_id": tid_norm,
                "start_ts": start_ts,
                "end_ts": end_ts if pd.notna(end_ts) else None,
                "point_count": int(row.get("point_count", 0)),
            })

    if return_table:
        return log_counter, pd.DataFrame(out_rows)
    return log_counter

def send_break_logs(
    logger: logging.Logger,
    df: pd.DataFrame,
    track_col: str = "data.trk_id",
    event_ts_col: str = "event_ts",
    cluster_col: str = "st_cluster_id",
    prev_track_col: str = "prev_track",    
    log_type: str = "track_break",
    return_table: bool = False,
) -> int | tuple[int, pd.DataFrame]:
    """
    Emit 'track_break' logs per cluster using df[prev_track_col] to decide
    which track a given track is a break of. If prev_track is missing/NaN or
    equals the track itself, the track is treated as a ROOT.

    Returns the count of emitted records, or (count, table) if return_table=True.
    """

    # --- validate inputs ---
    missing = [c for c in (track_col, event_ts_col, event_ts_col) if c not in df]
    if missing:
        raise KeyError(f"send_break_logs: missing required columns: {missing}")
    if prev_track_col not in df.columns:
        raise KeyError(f"send_break_logs: missing column '{prev_track_col}'")

    # normalize times for span calc
    work = df.copy()
    work = work.dropna(subset=[track_col]).copy()
    work["__evt"] = pd.to_datetime(work[event_ts_col], utc=True, errors="coerce")
    work["_ts"] = work[event_ts_col]

    # per-track spans inside each cluster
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

    # map: track_id -> prev_track (first non-null in the original df)
    prev_map = (
        df[[track_col, prev_track_col]]
        .groupby(track_col)[prev_track_col]
        .apply(lambda s: s.dropna().iloc[0] if s.dropna().size else np.nan)
        .to_dict()
    )

    log_counter = 0
    break_rows: list[dict] = []

    # iterate clusters
    for cid, g in spans.groupby(cluster_col, sort=False):
        # skip noise cluster -1
        try:
            if int(cid) == -1:
                continue
        except Exception:
            if cid == -1:
                continue

        cid_norm = _norm_id(cid)

        # end-time lookup for "previous_end_ts" (within this cluster)
        end_map = {row[track_col]: row["end_evt"] for _, row in g.iterrows()}

        # process each track span in this cluster (order by start time just for stable output)
        g = g.sort_values("start_evt").reset_index(drop=True)
        for _, row in g.iterrows():
            curr_tid = row[track_col]
            curr_start = row["start_evt"].isoformat()
            curr_end = row["end_evt"].isoformat()
            if pd.isna(curr_start):
                continue

            curr_tid_norm = _norm_id(curr_tid)
            prev_tid_raw = int_or_nan(prev_map.get(curr_tid_norm, np.nan))

            # ROOT when prev is missing/empty/self
            if pd.isna(prev_tid_raw) or prev_tid_raw == "" or prev_tid_raw == curr_tid:
                attrs_root = _drop_none({
                    "log_type": log_type,
                    "event": "detected",
                    "root": True,
                    "cluster_id": cid_norm,
                    "track_id": curr_tid_norm,
                    "start_ts": curr_start,
                })
                body_root = f"Track {curr_tid_norm} detected. (target {cid_norm})"
                emit_with_event_time(logger, body_root, attrs_root, curr_start)
                log_counter += 1
                
                print(f"log: Track {curr_tid_norm} detected. (target {cid_norm})")
                if pd.notna(curr_end):
                    attrs_root_end = _drop_none({
                        "log_type": log_type,
                        "event": "ended",
                        "cluster_id": cid_norm,
                        "track_id": curr_tid_norm,
                        "end_ts": curr_end,
                    })
                    body_root_end = f"Track {curr_tid_norm} ended"
                    emit_with_event_time(logger, body_root_end, attrs_root_end, curr_end)
                    log_counter += 1

                if return_table:
                    break_rows.append({
                        "cluster_id": cid_norm,
                        "previous_track_id": None,
                        "track_id": curr_tid_norm,
                        "previous_end_ts": None,
                        "start_ts": curr_start,
                        "end_ts": curr_end if pd.notna(curr_end) else None,
                        "is_root": True,
                    })
                continue

            # BREAK: use prev_track from mapping (regardless of time order)
            prev_tid_norm = _norm_id(prev_tid_raw)
            prev_end_ts = end_map.get(prev_tid_raw)  # may be None if prev not in this cluster's spans

            attrs_detect = _drop_none({
                "log_type": log_type,
                "event": "detected",
                "cluster_id": cid_norm,
                "previous_track_id": prev_tid_norm,
                "prev_track_id": prev_tid_norm,   # compatibility
                "track_id": curr_tid_norm,
                "start_ts": curr_start,
            })
            body_detect = (
                f"Track {curr_tid_norm} detected. Suspected as break of track {prev_tid_norm} (target {cid_norm}."
            )
            emit_with_event_time(logger, body_detect, attrs_detect, curr_start)
            log_counter += 1

            if pd.notna(curr_end):
                attrs_end = _drop_none({
                    "log_type": log_type,
                    "event": "ended",
                    "cluster_id": cid_norm,
                    "track_id": curr_tid_norm,
                    "end_ts": curr_end,
                })
                body_end = f"Track {curr_tid_norm} ended"
                emit_with_event_time(logger, body_end, attrs_end, curr_end)
                log_counter += 1

            if return_table:
                break_rows.append({
                    "cluster_id": cid_norm,
                    "previous_track_id": prev_tid_norm,
                    "track_id": curr_tid_norm,
                    "previous_end_ts": prev_end_ts,
                    "start_ts": curr_start,
                    "end_ts": curr_end if pd.notna(curr_end) else None,
                    "is_root": False,
                })

    if return_table:
        return log_counter, pd.DataFrame(break_rows)
    return log_counter


def send_split_logs(
    logger: logging.Logger,
    df: pd.DataFrame,
    track_col: str = "data.trk_id",
    cluster_col: str = "st_cluster_id",
    root_split_col: str = "root_split",     # <-- NEW: where the split-source is stored
    event_ts_col: str = "event_ts",
    log_type: str = "track_split",
    return_table: bool = True,
) -> int | tuple[int, pd.DataFrame]:
    """
    Emit 'track_split' logs per cluster
    """
    # --- validate inputs ---
    missing = [c for c in (track_col, event_ts_col) if c not in df]
    if missing:
        raise KeyError(f"send_split_logs: missing required columns: {missing}")
    if root_split_col not in df.columns:
        raise KeyError(
            f"send_split_logs: '{root_split_col}' column not found. "
            "Populate it (e.g., via plot_splits_in_cluster) before calling."
        )

    # normalize times
    work = df.copy()
    work = work.dropna(subset=[track_col]).copy()
    work["__evt"] = pd.to_datetime(work[event_ts_col], utc=True, errors="coerce")
    work["_ts"] = work[event_ts_col]

    # per-track spans inside each cluster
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

    # map: track_id -> root_split (first non-null in the df)
    # (handles the fact a track appears on many rows)
    rs_map = (
        df[[track_col, root_split_col]]
        .groupby(track_col)[root_split_col]
        .apply(lambda s: s.dropna().iloc[0] if s.dropna().size else np.nan)
        .to_dict()
    )

    log_counter = 0
    out_rows: list[dict] = []

    # walk clusters
    for cid, g in spans.groupby(cluster_col, sort=False):
        # skip noise cluster -1
        try:
            if int(cid) == -1:
                continue
        except Exception:
            if cid == -1:
                continue

        cid_norm = _norm_id(cid)

        # iterate each track span in this cluster (order by start time)
        g = g.sort_values("start_evt").reset_index(drop=True)
        for _, row in g.iterrows():
            tid = row[track_col]
            start_ts = row["start_evt"].isoformat()
            end_ts = row["end_evt"].isoformat()
            if pd.isna(start_ts):
                continue

            tid_norm = _norm_id(tid)
            root_tid = rs_map.get(tid, np.nan)

            if pd.isna(root_tid) or root_tid == "" or root_tid == tid:
                # treat as ROOT
                attrs_root = _drop_none({
                    "log_type": log_type,
                    "event": "detected",
                    "root": True,
                    "cluster_id": cid_norm,
                    "track_id": tid_norm,
                    "start_ts": start_ts,
                })
                body_root = f"Track {tid_norm} detected. (target {cid_norm})"
                emit_with_event_time(logger, body_root, attrs_root, start_ts)
                log_counter += 1

                if pd.notna(end_ts):
                    attrs_root_end = _drop_none({
                        "log_type": log_type,
                        "event": "ended",
                        "cluster_id": cid_norm,
                        "track_id": tid_norm,
                        "end_ts": end_ts,
                    })
                    body_root_end = f"Track {tid_norm} ended"
                    emit_with_event_time(logger, body_root_end, attrs_root_end, end_ts)
                    log_counter += 1

                if return_table:
                    out_rows.append({
                        "cluster_id": cid_norm,
                        "root": True,
                        "split_from_track_id": None,
                        "track_id": tid_norm,
                        "start_ts": start_ts,
                        "end_ts": end_ts if pd.notna(end_ts) else None,
                    })

            else:
                # SPLIT from root_split
                src_norm = _norm_id(root_tid)
                attrs_detect = _drop_none({
                    "log_type": log_type,
                    "event": "detected",
                    "cluster_id": cid_norm,
                    "split_from_track_id": src_norm,
                    "track_id": tid_norm,
                    "start_ts": start_ts,
                })
                body_detect = (
                    f"Track {tid_norm} detected. Suspected as split of track {src_norm} (target {cid_norm})"
                )
                emit_with_event_time(logger, body_detect, attrs_detect, start_ts)
                log_counter += 1

                if pd.notna(end_ts):
                    attrs_end = _drop_none({
                        "log_type": log_type,
                        "event": "ended",
                        "cluster_id": cid_norm,
                        "track_id": tid_norm,
                        "end_ts": end_ts,
                    })
                    body_end = f"Track {tid_norm} ended"
                    emit_with_event_time(logger, body_end, attrs_end, end_ts)
                    log_counter += 1

                if return_table:
                    out_rows.append({
                        "cluster_id": cid_norm,
                        "root": False,
                        "split_from_track_id": src_norm,
                        "track_id": tid_norm,
                        "start_ts": start_ts,
                        "end_ts": end_ts if pd.notna(end_ts) else None,
                    })

    if return_table:
        return log_counter, pd.DataFrame(out_rows)
    return log_counter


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



def send_run_stats_log(logger, service_name, timestamp, counter):
    # not working - need revision!
    import json

    stats = {
        "delete_count": int(counter[0]),
        "short_count":  int(counter[1]),
        "break_count":  int(counter[2]),
        "split_count":  int(counter[3]),
    }

    # JSON body (will be shown as the log line)
    body = json.dumps({"type": "stats", "service": service_name, **stats})

    # Attributes become Loki structured metadata. The special key below
    # tells Loki to PROMOTE selected attributes into real labels.
    attrs = {
        "log_type": "stats",
        "service_name": service_name,

        # --- Loki OTLP specials ---
        "loki.attribute.labels": "log_type,service_name",
        "loki.format": "json",

        # Optional: severity fields are also shown nicely
        "severity_text": "INFO",
    }

    emit_with_event_time(logger, body, attrs, timestamp)


def otel_shutdown(otel_logger, otel_provider):
    try:
        # 1) Detach and close OTEL handlers from your logger
        for h in list(otel_logger.handlers):
            try:
                h.flush()
            except Exception:
                print('no flush')
            otel_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                print('no close')

        # 2) Flush and shutdown the OTEL provider explicitly
        if otel_provider:
            
            otel_provider.force_flush()
            otel_provider.shutdown()
            print('force otel_provider shutdown')

        # 3) (Optional) Proactively shutdown Python logging so atexit has nothing left to do
        import logging
        logging.shutdown()
        print('force otel_provider shutdown')
        
    except Exception as e:
        print(f"[warn] OTEL cleanup: {e}")

