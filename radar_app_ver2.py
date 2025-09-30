# --- add at the top with your other imports ---
import sys
import argparse
# ----------------------------------------------
import os
from datetime import datetime, date as date_cls, timezone

# Data analysis
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# PMD functions
import dbscan_func_ver1
import influx_func_ver1
import logs_func_ver1

#  -- Configurations --
def load_properties(filepath):
    props = {}
    with open(filepath, 'r') as f:
        for line in f:
            if '=' in line and not line.strip().startswith('#'):
                key, value = line.strip().split('=', 1)
                props[key.strip()] = value.strip()
    return props


def _str2bool(v: str) -> bool:
    v = (v or "").strip().lower()
    if v in ("1", "true", "t", "yes", "y", "on"):
        return True
    if v in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean (on/off/true/false), got {v!r}")

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="PMD radar application."
    )
    # Keep only --config required here; the rest can come from config.properties.
    p.add_argument("--config", default="config.properties", help="Path to config.properties")

    # Optional CLI overrides for values that normally come from config file.
    p.add_argument("--date", dest="curr_date", default=None,
                   help="Run date YYYY-MM-DD used to build event_ts (overrides config)")
    p.add_argument("--service", dest="service_name", default=None,
                   help="Service name for logging/metrics (overrides config)")
    p.add_argument("--data-flag", dest="data_flag", type=int, choices=[0, 1], default=None,
                   help="0=radar (from props file), 1=gps (hardcoded path) (overrides config)")
    p.add_argument("--fig-flag", dest="fig_flag", type=_str2bool, default=None, metavar="{on|off}",
                   help="Show figures (default comes from config; override here)")

    # Influx kept as a CLI switch (still can be added to config later if desired)
    p.add_argument("--influx", type=_str2bool, default=True, metavar="{on|off}",
                   help="Write to InfluxDB (default: on)")
    return p.parse_args(argv)



def stretch_column(df, column, valueLow, valueHigh):
    col_min = df[column].min()
    col_max = df[column].max()
    
    if col_max == col_min:
        df[column] = valueLow  
    else:
        df[column] = (df[column] - col_min) / (col_max - col_min) * (valueHigh - valueLow) + valueLow    
    return df



def add_date_to_tod(
    df: pd.DataFrame,
    run_date,                     
    tod_col: str = "TOD",
    out_col: str = "event_ts",
    local_tz: str = "Asia/Jerusalem"  # adjust if your TOD is in another tz
) -> pd.DataFrame:
    if tod_col not in df:
        raise KeyError(f"add_date_to_tod: missing column {tod_col!r}")

    # Normalize the date input to 'YYYY-MM-DD'
    if isinstance(run_date, (pd.Timestamp, datetime, date_cls)):
        date_str = pd.Timestamp(run_date).strftime("%Y-%m-%d")
    else:
        date_str = pd.Timestamp(str(run_date)).strftime("%Y-%m-%d")

    out = df.copy()

    # If TOD is numeric seconds, convert to HH:MM:SS first for robustness
    s = out[tod_col]
    if pd.api.types.is_numeric_dtype(s):
        secs = s.astype(float).clip(lower=0)
        hh = (secs // 3600).astype(int)
        mm = ((secs % 3600) // 60).astype(int)
        ss = (secs % 60).astype(int)
        tod_str = (hh.map("{:02d}".format) + ":" +
                   mm.map("{:02d}".format) + ":" +
                   ss.map("{:02d}".format))
    else:
        tod_str = s.astype(str).str.strip()

    # Parse naive local datetimes from 'YYYY-MM-DD HH:MM:SS[.ffffff]'
    dt_local_naive = pd.to_datetime(date_str + " " + tod_str, errors="coerce", utc=False)

    # Localize to the provided tz (handling DST), then convert to UTC
    dt_local = dt_local_naive.dt.tz_localize(local_tz, nonexistent="shift_forward", ambiguous="NaT")

    out[out_col] = dt_local
    # convenient extras for downstream systems if needed
    out[f"{out_col}_iso"] = dt_local.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ").str.replace(r"\.0+Z$", "Z", regex=True)
    out[f"{out_col}_ns"] = dt_local.astype("int64")  # epoch ns

    return out


def remove_rows_by_value(
    df: pd.DataFrame,
    col: str,
    delete_value,
    track_col: str = "data.trk_id",
):
    
    if col not in df:
        raise KeyError(f"Column {col!r} not found in DataFrame.")
    if track_col not in df:
        raise KeyError(f"Column {track_col!r} not found in DataFrame.")

    s = df[col]

    # Build match mask; handle lists/sets and NaN cleanly
    if isinstance(delete_value, (list, tuple, set, pd.Series, np.ndarray)):
        vals = list(delete_value)
        has_nan = any(pd.isna(v) for v in vals)
        vals_no_nan = [v for v in vals if not pd.isna(v)]
        mask_del = s.isin(vals_no_nan)
        if has_nan:
            mask_del |= s.isna()
    else:
        mask_del = s.isna() if pd.isna(delete_value) else (s == delete_value)

    # Determine tracks where *all* rows match
    df_nonnull = df.dropna(subset=[track_col])
    all_match_by_track = (
        df_nonnull.groupby(track_col)[col]
        .apply(lambda g: bool(mask_del.loc[g.index].all()))
    )
    full_del_ids = set(all_match_by_track[all_match_by_track].index)

    # Build outputs
    is_full_track = df[track_col].isin(full_del_ids)
    remove_df = df[is_full_track].copy()                  # whole tracks removed
    data_df   = df[~is_full_track & ~mask_del].copy()     # others minus matching rows

    data_df.reset_index(drop=True, inplace=True)
    remove_df.reset_index(drop=True, inplace=True)
    return data_df, remove_df

def remove_short_tracks(df: pd.DataFrame, min_points: int, track_col: str = "data.trk_id"):
    """
    Remove rows that belong to tracks with fewer than `min_points` samples.
    Returns a tuple: (df_kept, short_df).
    """
    if track_col not in df:
        raise KeyError(f"Column {track_col!r} not found in DataFrame.")

    if min_points is None or int(min_points) <= 1:
        return df.copy(), df.iloc[0:0].copy()

    counts = df.groupby(track_col).size()
    short_ids = counts[counts < int(min_points)].index

    mask_short = df[track_col].isin(short_ids)
    short_df = df.loc[mask_short].copy().reset_index(drop=True)
    df_kept  = df.loc[~mask_short].copy().reset_index(drop=True)

    return df_kept, short_df
# Spatio-Temporal DBSCAN (ST-DBSCAN)

def set_cluster_ids_to_first_track(
    df: pd.DataFrame,
    cluster_col: str = "st_cluster_id",
    track_col: str = "data.trk_id",
    ts_col: str = "event_ts",
    out_col: str | None = None,      # None = overwrite cluster_col
    keep_noise: int = -1,            # leave noise clusters as-is
) -> pd.DataFrame:
    """
    For each cluster, find the track with the earliest start time, and
    relabel the cluster id to that track's ID.

    Returns a new DataFrame (does not modify input).
    """
    if not {cluster_col, track_col, ts_col}.issubset(df.columns):
        missing = {cluster_col, track_col, ts_col} - set(df.columns)
        raise KeyError(f"Missing columns: {missing}")

    work = df.copy()
    work[ts_col] = pd.to_datetime(work[ts_col], utc=True, errors="coerce")

    # Per (cluster, track) start time
    spans = (
        work.dropna(subset=[cluster_col, track_col, ts_col])
            .groupby([cluster_col, track_col])[ts_col]
            .min()
            .reset_index(name="start")
    )

    # First track per cluster (earliest start)
    first_by_cluster = (
        spans.sort_values(["start", track_col])  # tie-break by smaller track id
             .groupby(cluster_col, as_index=True)
             .first()[track_col]
    )

    # Build mapping: cluster_id -> first_track_id (as int when possible)
    def _as_int_or_orig(v):
        try:
            return int(v)
        except Exception:
            return v

    root_map = {cid: _as_int_or_orig(tid) for cid, tid in first_by_cluster.items()}

    # Optionally keep noise clusters unchanged
    if keep_noise is not None and keep_noise in root_map:
        root_map[keep_noise] = keep_noise

    target_col = out_col or cluster_col
    out = work.copy()

    # Relabel: cluster -> first track id
    out[target_col] = out[cluster_col].map(root_map).fillna(out[cluster_col])

    # If everything is numeric except noise, cast to int where possible
    try:
        out[target_col] = pd.to_numeric(out[target_col], errors="ignore")
    except Exception:
        pass

    return out



def enforce_track_purity(
    df,
    cluster_col="st_cluster_id",
    track_col="data.trk_id",
    prefer_non_noise=True,
    out_col=None,
    fill_missing_with_noise=True,  # set False to keep NA (nullable Int64)
):
    if cluster_col not in df or track_col not in df:
        raise KeyError(f"Missing columns: {cluster_col!r} or {track_col!r}")
    counts = (
        df[[track_col, cluster_col]]
        .dropna(subset=[track_col])
        .groupby([track_col, cluster_col], dropna=False)
        .size()
        .reset_index(name="n")
    )

    def pick_cluster(g):
        # sort by count desc, then cluster id asc for tie-break
        g = g.sort_values(["n", cluster_col], ascending=[False, True])
        if prefer_non_noise:
            non_noise = g[g[cluster_col] != -1]
            if len(non_noise):
                return int(non_noise.iloc[0][cluster_col])
        return int(g.iloc[0][cluster_col])

    # mapping: track_id -> chosen cluster
    mapping = counts.groupby(track_col).apply(pick_cluster).to_dict()

    new_col = out_col or f"{cluster_col}"
    mapped = df[track_col].map(mapping)

    if fill_missing_with_noise:
        df_out = df.copy()
        df_out[new_col] = mapped.fillna(-1).astype(int)  # safe now
    else:
        # keep NA using pandas' nullable integer dtype
        df_out = df.copy()
        df_out[new_col] = mapped.astype("Int64")

    # Optional: inspect which track_ids were missing from mapping
    missing_tracks = pd.unique(df_out.loc[mapped.isna(), track_col])
    return df_out, mapping, missing_tracks







def main(argv=None):
    args = parse_args(argv)

    # load properties from file first
    PROPERTIES_FILE = args.config
    props = load_properties(PROPERTIES_FILE)
    data_flag = props.get("run.data_flag")
    # choose dataset / parameters
    if data_flag == '1':
        path = props.get("data.path")
        file_name = props.get("data.file_name")
        sheet_name = props.get("data.sheet_name")

        eps_spatial_m = 3_000
        eps_temporal_s = 200
        min_samples = 5
        distance_m = 18
    elif data_flag == '0':
        path = "C:/Users/maaya/ERO/radar_proj/data"
        file_name = "radar_data.xlsx"
        sheet_name = "GPS"

        eps_spatial_m = 280
        eps_temporal_s = 400
        min_samples = 5
        distance_m = 30
    else:
        raise ValueError("data_flag must be 0 or 1")





    # Helpers to read typed values from properties
    def _prop_bool(key: str, default: bool) -> bool:
        val = props.get(key, None)
        if val is None:
            return default
        try:
            return _str2bool(val)
        except Exception:
            return default

    def _prop_int(key: str, default: int) -> int:
        try:
            return int(props.get(key, default))
        except Exception:
            return default

    def _prop_str(key: str, default: str) -> str:
        return props.get(key, default)

    # pull run settings from config, allow CLI to override if provided
    curr_date    = args.curr_date or _prop_str("run.curr_date", "2025-09-17")
    service_name = args.service_name or _prop_str("run.service_name", "pmd-radar-A16")
    data_flag    = args.data_flag if args.data_flag is not None else _prop_int("run.data_flag", 1)
    fig_flag     = args.fig_flag if args.fig_flag is not None else _prop_bool("run.fig_flag", True)
    influx_flag  = args.influx  # still CLI-driven unless you add run.influx to config

    min_track_points = 3

    # ------------- pipeline -------------
    df = pd.read_excel(os.path.join(path, file_name), sheet_name=sheet_name)

    # stretch (gps)
    if data_flag == 1:
        df = stretch_column(df, "data.trk_X", -5000, 30000)
        df = stretch_column(df, "data.trk_Y", -4000, 40000)
        df = stretch_column(df, "data.trk_Z", -6000, 60000)


    # timestamps
    df = add_date_to_tod(
        df,
        run_date=curr_date,
        tod_col="TOD",
        out_col="event_ts",
        local_tz="Asia/Jerusalem"
    )

    # delete-type filtering
    df_clean, df_delete = remove_rows_by_value(df, "data.trk_del_type", [4])
    print(f"delete tracks: {df_delete['data.trk_id'].unique() if not df_delete.empty else 'no tracks'}")

    # short tracks
    df_clean, df_short = remove_short_tracks(df_clean, min_track_points, track_col="data.trk_id")
    print(f"Short tracks: {df_short['data.trk_id'].unique() if not df_short.empty else 'no tracks'}")

    # clustering
    loop_eps_sp = eps_spatial_m
    loop_eps_tm = eps_temporal_s
    print(f"loop sp = {loop_eps_sp}, loop tmp = {loop_eps_tm}")

    df_cluster = dbscan_func_ver1.st_dbscan(
        df_clean,
        eps_spatial_m=loop_eps_sp,
        eps_temporal_s=loop_eps_tm,
        min_samples=min_samples,
        spatial_cols=("data.trk_X", "data.trk_Y", "data.trk_Z"),
        tod_col="TOD",
        out_col="st_cluster_id",
    )
    print("dbscan - end")


    df_cluster_pure, mapping, missing_tracks = enforce_track_purity(
        df_cluster, cluster_col="st_cluster_id", track_col="data.trk_id"
    )

    df_cluster_pure = set_cluster_ids_to_first_track(
        df_cluster_pure,
        cluster_col="st_cluster_id",   
        track_col="data.trk_id",
        ts_col="event_ts",
        out_col="st_cluster_id"     
    )



    dbscan_func_ver1.print_cluster_tracks(
        df_cluster_pure, cluster_col="st_cluster_id", track_col="data.trk_id"
    )

    # splits / breaks discovery
    df_splits, df_breaks, pairs_intervals, intervals_by_track, spans = \
        dbscan_func_ver1.create_splits_in_cluster(
            df_cluster_pure,
            track_col="data.trk_id",
            ts_col="event_ts",
            spatial_cols=("data.trk_X", "data.trk_Y", "data.trk_Z"),
            cluster_col="st_cluster_id",
        )

    if fig_flag:
        fig, ax3d, ax_time = dbscan_func_ver1.plot_splits_in_cluster(
            df_splits,
            pairs_intervals,
            intervals_by_track,
            spans,
            spatial_cols=("data.trk_X", "data.trk_Y", "data.trk_Z"),
            track_col="data.trk_id",
            ts_col="event_ts",
            cluster_col="st_cluster_id",
        )
        plt.show()

    print("split tracks:", pd.unique(df_splits['data.trk_id']) if not df_splits.empty else [])
    print("break tracks:", pd.unique(df_breaks['data.trk_id']) if not df_breaks.empty else [])

    # optional: plot selected tracks
    select_tracks = []  # fill with IDs to plot
    if select_tracks:
        dbscan_func_ver1.plot_selected_tracks_3d(
            df_cluster_pure,
            select_tracks,
            "data.trk_id",
        )

    common_ids = dbscan_func_ver1.find_common_break_split_ids(df_breaks, df_splits)
    print("Tracks in both break and split:", common_ids)

    # overview figures
    if fig_flag:
        fig = dbscan_func_ver1.init_fig()
        _ = dbscan_func_ver1.plot_raw_data(df_cluster_pure, fig)
        _ = dbscan_func_ver1.plot_cluster_data(df_cluster_pure, fig)
        _ = dbscan_func_ver1.plot_del_type(df_delete, fig)
        _ = dbscan_func_ver1.plot_short(df_short, fig)
        plt.show()
        plt.pause(0.1)

    # ---------- OpenTelemetry ----------
    otel_logger, otel_provider = logs_func_ver1.init_otlp_logging(service_name=service_name)
    try:
        m_deleted = logs_func_ver1.send_deleted_logs(
            otel_logger, df_delete, track_col="data.trk_id", event_ts_col="event_ts",
            log_type="deleted_track",
        )
        print(f"Deleted logs: Sent {m_deleted} logs.")

        m_short = logs_func_ver1.send_short_logs(
            otel_logger, df_short, track_col="data.trk_id", event_ts_col="event_ts",
            log_type="short_track",
        )
        print(f"Short logs: Sent {m_short} logs.")

        m_split = logs_func_ver1.send_split_logs(
            otel_logger,
            df_splits,
            tod_col="event_ts",
            track_col="data.trk_id",
            log_type="track_split",
        )
        print(f"Split logs: Sent {m_split} logs.")

        m_break = logs_func_ver1.send_break_logs(
            otel_logger,
            df_breaks,
            tod_col="event_ts",
            track_col="data.trk_id",
            cluster_col="st_cluster_id",
            event_ts_col="event_ts",
            log_type="track_break",
        )
        print(f"Break logs: Sent {m_break} logs.")
    finally:
        if otel_provider:
            otel_provider.force_flush()
            otel_provider.shutdown()
    print('opentelemetry - Done!')

    # ---------- InfluxDB ----------
    if influx_flag:
        INFLUX_URL = props.get("influxdb.url")
        INFLUX_TOKEN = props.get("influxdb.token")
        INFLUX_ORG = props.get("influxdb.org")
        INFLUX_BUCKET = props.get("influxdb.bucket")
        INFLUX_BUCKET_NAME = props.get("influxdb.bucket.name")
        INFLUX_MEASUREMENTS = props.get('influxdb.measurements')

        written = influx_func_ver1.send_df_to_influx(
            df=df_cluster_pure,
            bucket=INFLUX_BUCKET_NAME,
            measurements=INFLUX_MEASUREMENTS,
            url=INFLUX_URL,
            org=INFLUX_ORG,
            token=INFLUX_TOKEN,
            time_col="event_ts",
            local_tz="Asia/Jerusalem",
            tag_cols=["data.trk_id", "st_cluster_id"],
            field_cols=["data.trk_X", "data.trk_Y", "data.trk_Z"],
        )
        print(f"InfluxDB: wrote {written} points to bucket.")

    return 0  # success


if __name__ == "__main__":
    os.system('cls')  
    try:
        sys.exit(main())
    except Exception as e:
        # fail visibly with a non-zero exit code
        print(f"[FATAL] {e}", file=sys.stderr)
        sys.exit(1)
