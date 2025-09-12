import os
from datetime import datetime, date as date_cls, timezone

# Data analysis
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KDTree

# PMD functions
import dbscan_func 
import influx_func
import logs_func

os.system('cls')

#  -- Configurations --
def load_properties(filepath):
    props = {}
    with open(filepath, 'r') as f:
        for line in f:
            if '=' in line and not line.strip().startswith('#'):
                key, value = line.strip().split('=', 1)
                props[key.strip()] = value.strip()
    return props

PROPERTIES_FILE = "config.properties"

data_flag = 1     # 0 - radar; 1 - gps   
fig_flag = False   # True - show figures, False - disable       
influx_flag = True # True - send data to influx, False - disable      

# curr_date = "2025-07-09"  
curr_date = "2025-09-11"  
service_name = "pmd-radar-A7"

min_track_points = 3

props = load_properties(PROPERTIES_FILE)

# Upload data from file
if data_flag == 0:

    path = props.get("data.path")
    file_name = props.get("data.file_name")
    sheet_name = props.get("data.sheet_name")
    
    eps_spatial_m = 3_000
    eps_temporal_s = 200
    min_samples = 5

elif data_flag == 1:

    path = "C:/Users/maaya/ERO/radar_proj/data"
    file_name = "radar_data.xlsx"
    sheet_name = "GPS"

    eps_spatial_m = 280
    eps_temporal_s = 400
    min_samples = 5
else:
    raise('data_flag not defined')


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



def remove_rows_by_value(df: pd.DataFrame, col: str, delete_value, track_col: str = "data.trk_id"):
    if col not in df:
        raise KeyError(f"Column {col!r} not found in DataFrame.")
    out = df.copy()
    # --- build row-level delete mask ---
    if isinstance(delete_value, (list, tuple, set, pd.Series, np.ndarray)):
        mask_del = out[col].isin(delete_value)
    else:
        mask_del = out[col].isna() if pd.isna(delete_value) else (out[col] == delete_value)
    out["_is_del"] = mask_del
    # --- find tracks for which *all* rows are delete rows ---
    full_del_ids = []
    if track_col in out.columns:
        # consider only rows with non-null track id
        grp = out.dropna(subset=[track_col]).groupby(track_col, dropna=False)
        all_del = grp["_is_del"].all()
        full_del_ids = list(all_del[all_del].index)


    # --- build outputs ---
    data_df = out[~out["_is_del"]].copy()

    if track_col in out.columns and len(full_del_ids):
        remove_df = out[out[track_col].isin(full_del_ids)].copy()
    else:
    # empty with same columns
        remove_df = out.iloc[0:0].copy()

    # cleanup helper column
    for d in (data_df, remove_df):
        if "_is_del" in d:
            d.drop(columns=["_is_del"], inplace=True)
            d.reset_index(drop=True, inplace=True)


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
def st_dbscan(
    dataframe: pd.DataFrame,
    eps_spatial_m: float = 30000,
    eps_temporal_s: float = 7,
    min_samples: int = 10,
    spatial_cols: tuple[str, str, str] = ("data.trk_X", "data.trk_Y", "data.trk_Z"),
    tod_col: str = "TOD",
    out_col: str = "st_cluster_id",
) -> pd.DataFrame:
    req = set(spatial_cols) | {tod_col}
    if not req.issubset(dataframe.columns):
        missing = req - set(dataframe.columns)
        raise ValueError(f"st_dbscan: missing columns: {missing}")

    df = dataframe.copy()
    S = df.loc[:, list(spatial_cols)].to_numpy(dtype=float)

    # Robust time parsing: supports HH:MM:SS and HH:MM:SS.ffffff and datetime.time
    strings = df[tod_col].astype(str).str.strip()
    td = pd.to_timedelta(strings, errors="coerce")
    if td.isna().all():
        # fallback via to_datetime if needed
        parsed = pd.to_datetime(strings, format="%H:%M:%S.%f", errors="coerce")
        parsed = parsed.fillna(pd.to_datetime(strings, format="%H:%M:%S", errors="coerce"))
        if parsed.isna().all():
            raise ValueError(f"st_dbscan: could not parse any {tod_col} as time-of-day (expected HH:MM:SS[.ffffff])")
        T = (parsed - parsed.min()).dt.total_seconds().to_numpy()
    else:
        T = td.dt.total_seconds().to_numpy()

    try:
        tree = KDTree(S, metric='euclidean')
        spatial_nbrs = tree.query_radius(S, r=eps_spatial_m)
    except Exception:
        N = len(S)
        spatial_nbrs = []
        for i in range(N):
            d = np.linalg.norm(S - S[i], axis=1)
            spatial_nbrs.append(np.where(d <= eps_spatial_m)[0])

    N = len(S)
    labels = np.full(N, -1, dtype=int)

    visited = np.zeros(N, dtype=bool)
    cluster_id = 0

    def st_neighbors(i: int) -> np.ndarray:
        cand = spatial_nbrs[i]
        return cand[np.abs(T[cand] - T[i]) <= eps_temporal_s]

    for i in range(N):
        if visited[i]:
            continue
        visited[i] = True
        nbrs = st_neighbors(i)
        if nbrs.size < min_samples:
            labels[i] = -1
            continue
        labels[i] = cluster_id
        seeds = list(nbrs)
        k = 0
        while k < len(seeds):
            j = int(seeds[k])
            if not visited[j]:
                visited[j] = True
                j_nbrs = st_neighbors(j)
                if j_nbrs.size >= min_samples:
                    new_pts = [int(x) for x in j_nbrs if x not in seeds]
                    seeds.extend(new_pts)
            if labels[j] == -1:
                labels[j] = cluster_id
            elif labels[j] < 0:
                labels[j] = cluster_id
            k += 1
        cluster_id += 1

    df[out_col] = labels
    return df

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

    new_col = out_col or f"{cluster_col}_pure"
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




# -- Main --
df = pd.read_excel(os.path.join(path, file_name), sheet_name=sheet_name)

if data_flag == 1:
    df = stretch_column(df, "data.trk_X", -5000, 30000)
    df = stretch_column(df, "data.trk_Y", -4000, 40000)
    df = stretch_column(df, "data.trk_Z", -6000, 60000)

# Add timestamps to df
df = add_date_to_tod(
    df,
    run_date=curr_date,
    tod_col="TOD",
    out_col="event_ts",                 
    local_tz="Asia/Jerusalem"          
)

df_clean, df_delete = remove_rows_by_value(df, "data.trk_del_type", [4])
print(f"delete tracks: :  {df_delete['data.trk_id'].unique() if not df_delete.empty else 'no tracks'}")

# Remove short tracks (fewer than threshold points)
df_clean, df_short = remove_short_tracks(df_clean, min_track_points, track_col="data.trk_id")
print(f"Short tracks: :  {df_short['data.trk_id'].unique() if not df_short.empty else 'no tracks'}")


loop_eps_sp = eps_spatial_m 
loop_eps_tm = eps_temporal_s 
print("loop sp = " + str(loop_eps_sp) + ", loop tmp = " + str(loop_eps_tm))

df_cluster = st_dbscan(
    df_clean,
    eps_spatial_m = loop_eps_sp,
    eps_temporal_s = loop_eps_tm,
    min_samples = min_samples,
    spatial_cols = ("data.trk_X", "data.trk_Y", "data.trk_Z"),
    tod_col = "TOD",
    out_col = "st_cluster_id",
)
print("dbscan - end")

df_cluster_pure, mapping, missing_tracks = enforce_track_purity(df_cluster, cluster_col="st_cluster_id", track_col="data.trk_id")

# -- Figures and plots --
if fig_flag == True:

    fig = dbscan_func.init_fig()
    art1 = dbscan_func.plot_raw_data(df_cluster_pure,fig)
    art2 = dbscan_func.plot_cluster_data(df_cluster_pure,fig)
    art3 = dbscan_func.plot_del_type(df_delete,fig)
    art4 = dbscan_func.plot_short(df_short,fig)
    plt.show()
    plt.pause(0.1)

# add a hover_curser - need to debug
# dbscan_func.enable_hover_cursor(scatter_artists)

# -- OpenTelemetry --

#  -- initialization --
otel_logger, otel_provider = logs_func.init_otlp_logging(service_name=service_name)
#  -- send logs --
m_deleted = logs_func.send_deleted_logs(
    otel_logger,
    df_delete, 
    track_col="data.trk_id",
    event_ts_col="event_ts",
    log_type="deleted_track",
)
print(f"Deleted logs: Sent {m_deleted} logs.")

m_short = logs_func.send_short_logs(
    otel_logger,
    df_short,                      
    track_col="data.trk_id",
    event_ts_col="event_ts",
    log_type="short_track"
)
print(f"Short logs: Sent {m_short} logs.")

m_break = logs_func.send_break_logs(
    otel_logger,
    df_cluster_pure,
    tod_col="event_ts",
    track_col="data.trk_id",
    cluster_col_preferred="st_cluster_id_pure",
    event_ts_col="event_ts",
    log_type="track_break",
)
print(f"Break logs: Sent {m_break} logs.")


# --- OpenTelemetry: flush and shutdown once we're done emitting logs ---
if otel_provider:
    otel_provider.force_flush()
    otel_provider.shutdown()

print('opentelemetry - Done!')

# -- InfluxDB --
if influx_flag == True:
    # --- InfluxDB write 
    INFLUX_URL = props.get("influxdb.url")
    INFLUX_TOKEN = props.get("influxdb.token")
    INFLUX_ORG = props.get("influxdb.org")
    INFLUX_BUCKET = props.get("influxdb.bucket")
    INFLUX_BUCKET_NAME = props.get("influxdb.bucket.name")
    INFLUX_MEASUREMENTS = props.get('influxdb.measurements')

    written = influx_func.send_df_to_influx(
    df=df_cluster_pure,
    bucket = INFLUX_BUCKET_NAME,
    measurements=INFLUX_MEASUREMENTS,
    url=INFLUX_URL,
    org=INFLUX_ORG,
    token=INFLUX_TOKEN,
    time_col="event_ts",
    local_tz="Asia/Jerusalem",
    tag_cols=["data.trk_id", "st_cluster_id_pure"],
    field_cols=["data.trk_X", "data.trk_Y", "data.trk_Z"],
    )
    print(f"InfluxDB: wrote {written} points to bucket.")
