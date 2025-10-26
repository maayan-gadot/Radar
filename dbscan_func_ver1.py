from sklearn.neighbors import KDTree
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import colorsys
from collections import defaultdict, deque
from scipy.spatial import cKDTree as KDTree



def init_fig():
    fig = plt.figure(figsize=(8, 6))
        
    return fig


# Color shades for tracks within clusters 
def cluster_track_shaded_colors(
    df,
    cluster_col: str = "st_cluster_id",
    track_col: str = "data.trk_id",
    base_cmap: str = "tab20",
):
    clusters = [c for c in sorted(df[cluster_col].dropna().unique()) if c != -1]
    base = plt.get_cmap(base_cmap, max(len(clusters), 1))
    color_map = {}

    for idx, c in enumerate(clusters):
        r, g, b, a = base(idx % base.N)
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        tracks = sorted(df.loc[df[cluster_col] == c, track_col].dropna().unique())
        n = max(len(tracks), 1)
        for j, tid in enumerate(tracks):
            lj = 0.35 + 0.45 * (j / (n - 1) if n > 1 else 0.5)
            r2, g2, b2 = colorsys.hls_to_rgb(h, lj, s)
            color_map[(c, tid)] = (r2, g2, b2, 1.0)

    # noise cluster coloring
    for tid in df.loc[df[cluster_col] == -1, track_col].dropna().unique():
        color_map[(-1, tid)] = (0.85, 0.85, 0.85, 0.6)

    return color_map


# degregation?
# def cluster_plot_title(fig,loop_eps_sp,loop_eps_tm):
#    ax = fig.add_subplot(122, projection="3d")
#    ax.set_title("ST-DBSCAN clusters.   eps_spt = " + str(loop_eps_sp) + "eps_tmp = " + str(loop_eps_tm))
 
# degregation?
# def plot_raw_data(df,fig):
    
#     ax = fig.add_subplot(121, projection='3d')
#     ids = df["data.trk_id"].unique()

#     colors = plt.cm.tab10(np.linspace(0, 1, len(ids)))  # colormap with distinct colors
#     color_map = dict(zip(ids, colors))

#     # Plot each id separately
#     for id_val, group_df in df.groupby("data.trk_id"):
#         ax.scatter(group_df["data.trk_X"], group_df["data.trk_Y"], group_df["data.trk_Z"],
#                 label=f"id {id_val}", color=color_map[id_val], s=40)

         
#     ax.set_title("Radar - raw data")
#     ax.set_xlabel("X [m]")
#     ax.set_ylabel("Y [m]")
#     ax.set_zlabel("Z [m]")
#     ax.view_init(elev=45, azim=45)
   


def plot_raw_data(
        df,
        fig, 
        track_col = "data.trk_id",
        x_col = "data.trk_X",
        y_col = "data.trk_Y",
        z_col = "data.trk_Z", 
        cmap_name="tab20"):
    ax = fig.add_subplot(1, 2, 1, projection="3d")

    

    # factorize -> integer codes per track (fast) + stable order
    codes, ids = pd.factorize(df[track_col], sort=True)

    # get a cyclic colormap and map each row to a color
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(codes % cmap.N)

    # one scatter call (much faster than looping groups)
    ax.scatter(df[x_col].to_numpy(), df[y_col].to_numpy(), df[z_col].to_numpy(),
               s=40, c=colors, marker="o", linewidths=0)

    # optional small legend using proxy markers (don’t spam for many tracks)
    if len(ids) <= 12:
        proxies = [Line2D([0], [0], marker='o', linestyle='', color=cmap(i % cmap.N),
                          label=f"id {tid}") for i, tid in enumerate(ids)]
        ax.legend(handles=proxies, loc="best")

    ax.set_title("Radar - raw data")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    ax.view_init(elev=45, azim=45)
    return ax


def plot_cluster_data(df,fig):
    legend_handles = []
    scatter_artists = []
    cmap_by_pair = cluster_track_shaded_colors(df, cluster_col="st_cluster_id", track_col="data.trk_id", base_cmap="tab20")
    ax = fig.add_subplot(122, projection='3d')
    for (cid, tid), g in df.groupby(["st_cluster_id", "data.trk_id"]):
        col = cmap_by_pair.get((cid, tid), (0.7,0.7,0.7,0.6))
        ax.plot(g["data.trk_X"], g["data.trk_Y"], g["data.trk_Z"], color=col, linewidth=1.0, alpha=0.8)
        art = ax.scatter(g["data.trk_X"], g["data.trk_Y"], g["data.trk_Z"], s=8, color=col,
                        label=None if cid != -1 else "noise")
        art._df_ref = g[["data.trk_X","data.trk_Y","data.trk_Z","TOD","st_cluster_id","data.trk_id"]].reset_index(drop=True)
        scatter_artists.append(art)

    for cid in sorted(df["st_cluster_id"].unique()):
        if cid == -1:
            legend_handles.append(plt.Line2D([0],[0], color=(0.85,0.85,0.85,0.6), lw=2, label="noise"))
        else:
            any_pair = next(((c,t) for (c,t) in cmap_by_pair.keys() if c == cid), None)
            if any_pair:
                legend_handles.append(plt.Line2D([0],[0], color=cmap_by_pair[any_pair], lw=2, label=f"cluster {cid}"))


    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    ax.view_init(elev=45, azim=45)


    return scatter_artists
 
def plot_del_type(df,fig):
    scatter_artists = []
    ax = fig.gca()
    art2 = ax.scatter(df["data.trk_X"], df["data.trk_Y"], df["data.trk_Z"], color='black')
    art2._df_ref = df[["data.trk_X","data.trk_Y","data.trk_Z","TOD",]].reset_index(drop=True)
    scatter_artists.append(art2)
    return scatter_artists

def plot_short(df,fig):
    scatter_artists = []
    legend_handles = []
    # Overlay points from short tracks in red
    ax = fig.gca()
    if not df.empty:
        art3 = ax.scatter(df["data.trk_X"], df["data.trk_Y"], df["data.trk_Z"], color='black')
        art3._df_ref = df[["data.trk_X","data.trk_Y","data.trk_Z","TOD"]].reset_index(drop=True)
        scatter_artists.append(art3)


def print_cluster_tracks(df, cluster_col="st_cluster_id_pure", track_col="data.trk_id", include_noise=False):
    """
    Print the track IDs contained in each cluster and return a mapping:
    {cluster_id: [sorted unique track_ids]}.
    """
    if cluster_col not in df or track_col not in df:
        raise KeyError(f"Missing columns: {cluster_col!r} or {track_col!r}")

    # Build mapping cluster -> sorted unique track ids (drop NaNs)
    mapping = (
        df.groupby(cluster_col)[track_col]
          .apply(lambda s: sorted(pd.unique(s.dropna())))
          .to_dict()
    )

    for cid, tracks in sorted(mapping.items(), key=lambda kv: kv[0]):
        if cid == -1 and not include_noise:
            continue
        label = "noise" if cid == -1 else f"cluster {cid}"
        print(f"{label}: {np.asarray(tracks).tolist()} ({len(tracks)} tracks)")

    return mapping

## st_dbscan function: working version. 
# def st_dbscan(
#     dataframe: pd.DataFrame,
#     eps_spatial_m: float = 30000,
#     eps_temporal_s: float = 7,
#     min_samples: int = 10,
#     spatial_cols: tuple[str, str, str] = ("data.trk_X", "data.trk_Y", "data.trk_Z"),
#     tod_col: str = "TOD",
#     out_col: str = "st_cluster_id",
# ) -> pd.DataFrame:

#     df = dataframe.copy()
#     S = df.loc[:, list(spatial_cols)].to_numpy(dtype=float)

#     # Robust time parsing: supports HH:MM:SS and HH:MM:SS.ffffff and datetime.time
#     strings = df[tod_col].astype(str).str.strip()
#     td = pd.to_timedelta(strings, errors="coerce")
#     if td.isna().all():
#         # fallback via to_datetime if needed
#         parsed = pd.to_datetime(strings, format="%H:%M:%S.%f", errors="coerce")
#         parsed = parsed.fillna(pd.to_datetime(strings, format="%H:%M:%S", errors="coerce"))
#         if parsed.isna().all():
#             raise ValueError(f"st_dbscan: could not parse any {tod_col} as time-of-day (expected HH:MM:SS[.ffffff])")
#         T = (parsed - parsed.min()).dt.total_seconds().to_numpy()
#     else:
#         T = td.dt.total_seconds().to_numpy()

#     try:
#         tree = KDTree(S, metric='euclidean')
#         spatial_nbrs = tree.query_radius(S, r=eps_spatial_m)
#     except Exception:
#         N = len(S)
#         spatial_nbrs = []
#         for i in range(N):
#             d = np.linalg.norm(S - S[i], axis=1)
#             spatial_nbrs.append(np.where(d <= eps_spatial_m)[0])

#     N = len(S)
#     labels = np.full(N, -1, dtype=int)

#     visited = np.zeros(N, dtype=bool)
#     cluster_id = 0

#     def st_neighbors(i: int) -> np.ndarray:
#         cand = spatial_nbrs[i]
#         return cand[np.abs(T[cand] - T[i]) <= eps_temporal_s]

#     for i in range(N):
#         if visited[i]:
#             continue
#         visited[i] = True
#         nbrs = st_neighbors(i)
#         if nbrs.size < min_samples:
#             labels[i] = -1
#             continue
#         labels[i] = cluster_id
#         seeds = list(nbrs)
#         k = 0
#         while k < len(seeds):
#             j = int(seeds[k])
#             if not visited[j]:
#                 visited[j] = True
#                 j_nbrs = st_neighbors(j)
#                 if j_nbrs.size >= min_samples:
#                     new_pts = [int(x) for x in j_nbrs if x not in seeds]
#                     seeds.extend(new_pts)
#             if labels[j] == -1:
#                 labels[j] = cluster_id
#             elif labels[j] < 0:
#                 labels[j] = cluster_id
#             k += 1
#         cluster_id += 1

#     df[out_col] = labels
#     return df

def st_dbscan(
    dataframe: pd.DataFrame,
    eps_spatial_m: float = 30000,
    eps_temporal_s: float = 7,
    min_samples: int = 10,
    spatial_cols: tuple[str, str, str] = ("data.trk_X", "data.trk_Y", "data.trk_Z"),
    tod_col: str = "TOD",
    out_col: str = "st_cluster_id",
) -> pd.DataFrame:
    """Same semantics as st_dbscan, but faster inner loop & spatial index."""
    df = dataframe.copy()

    # --- coords ---
    S = df.loc[:, list(spatial_cols)].to_numpy(dtype=float)
    N = len(S)

    # --- time parsing (same logic as yours) ---
    strings = df[tod_col].astype(str).str.strip()
    td = pd.to_timedelta(strings, errors="coerce")
    if td.isna().all():
        parsed = pd.to_datetime(strings, format="%H:%M:%S.%f", errors="coerce")
        parsed = parsed.fillna(pd.to_datetime(strings, format="%H:%M:%S", errors="coerce"))
        if parsed.isna().all():
            raise ValueError(
                f"st_dbscan_fast: could not parse any {tod_col} as time-of-day "
                "(expected HH:MM:SS[.ffffff])"
            )
        T = (parsed - parsed.min()).dt.total_seconds().to_numpy()
    else:
        T = td.dt.total_seconds().to_numpy()

    # --- spatial neighbors via (c)KDTree ---
    try:
        tree = KDTree(S)
        spatial_nbrs = tree.query_ball_point(S, r=eps_spatial_m)  # list of arrays
    except Exception:
        # pure NumPy fallback
        spatial_nbrs = []
        for i in range(N):
            d = np.linalg.norm(S - S[i], axis=1)
            spatial_nbrs.append(np.flatnonzero(d <= eps_spatial_m))

    labels  = np.full(N, -1, dtype=int)
    visited = np.zeros(N, dtype=bool)
    cluster_id = 0

    # local helper: apply temporal gate on precomputed spatial candidates
    def st_neighbors(i: int) -> np.ndarray:
        cand = np.asarray(spatial_nbrs[i], dtype=int)
        if cand.size == 0:
            return cand
        return cand[np.abs(T[cand] - T[i]) <= eps_temporal_s]

    for i in range(N):
        if visited[i]:
            continue
        visited[i] = True

        nbrs = st_neighbors(i)
        if nbrs.size < min_samples:
            # leave as noise
            continue

        # seed a new cluster
        labels[i] = cluster_id
        # deque for BFS expansion
        q = deque(nbrs.tolist())

        # boolean membership to avoid O(n) `in` checks
        in_cluster = np.zeros(N, dtype=bool)
        in_cluster[i] = True
        in_cluster[nbrs] = True

        while q:
            j = q.popleft()

            if not visited[j]:
                visited[j] = True
                j_nbrs = st_neighbors(j)

                if j_nbrs.size >= min_samples:
                    # add only those not already in the cluster
                    new_pts = j_nbrs[~in_cluster[j_nbrs]]
                    if new_pts.size:
                        q.extend(new_pts.tolist())
                        in_cluster[new_pts] = True

            # assign label if it was noise or unlabeled
            if labels[j] < 0:
                labels[j] = cluster_id

        cluster_id += 1

    df[out_col] = labels
    return df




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





def plot_overlapping_tracks_3d(
    df: pd.DataFrame,
    x_col="data.trk_X",
    y_col="data.trk_Y",
    z_col="data.trk_Z",
    tod_col="TOD",
    track_col="data.trk_id",    
    min_overlap_s: float = 0.0,
    include_touching: bool = False,
    show_fig: bool = True,
    spatial_threshold=2000,          # float or (thr_x, thr_y, thr_z)
    figsize=(9, 7),
    legend_max: int = 15,            # (kept for API compat; not used in time-colored mode)
    cmap_name: str = "viridis",
    
):
    """
    Plot *only the time-overlapping segments* of tracks in color, with color mapped to
    the **overlap time** (not per-track). All other points are shown in gray.

    Time overlap is checked on per-track spans [min(TOD), max(TOD)] and optionally
    gated by per-axis spatial proximity of track AABBs (via `spatial_threshold`).

    Returns
    -------
    overlapping_ids : list
        Sorted list of track IDs that participate in at least one qualifying overlap.
    """

    # --- helpers ---
    def _parse_threshold(th):
        if np.isscalar(th):
            v = float(th)
            return (v, v, v)
        if hasattr(th, "__len__") and len(th) == 3:
            return tuple(float(t) for t in th)
        raise ValueError("spatial_threshold must be a float or a 3-tuple/list (thr_x, thr_y, thr_z).")

    def _to_seconds(series: pd.Series) -> np.ndarray:
        if np.issubdtype(series.dtype, np.number):
            return series.to_numpy(dtype=float)
        strings = series.astype(str).str.strip()
        td = pd.to_timedelta(strings, errors="coerce")
        if td.isna().all():
            parsed = pd.to_datetime(strings, format="%H:%M:%S.%f", errors="coerce")
            parsed = parsed.fillna(pd.to_datetime(strings, format="%H:%M:%S", errors="coerce"))
            if parsed.isna().all():
                raise ValueError(f"Could not parse {tod_col!r} into seconds (expect HH:MM:SS[.ffffff]).")
            return (parsed - parsed.min()).dt.total_seconds().to_numpy(float)
        return td.dt.total_seconds().to_numpy(float)

    def _interval_sep(a_min, a_max, b_min, b_max) -> float:
        # distance between two 1D intervals (0 if they overlap)
        return max(0.0, max(a_min - b_max, b_min - a_max))

    def _merge_intervals(intervals):
        if not intervals:
            return []
        intervals = sorted(intervals)
        merged = [list(intervals[0])]
        for s, e in intervals[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return [tuple(x) for x in merged]

    thr_x, thr_y, thr_z = _parse_threshold(spatial_threshold)

    # --- build per-track spans + bounding boxes ---
    ts_all = _to_seconds(df[tod_col])

    tmp = df[[track_col, x_col, y_col, z_col]].copy()
    tmp["_ts"] = ts_all
    tmp = tmp.dropna(subset=[track_col])  # ignore rows with missing track id

    agg = (
        tmp.groupby(track_col)
           .agg(start_s=("_ts", "min"),
                end_s=("_ts", "max"),
                min_x=(x_col, "min"), max_x=(x_col, "max"),
                min_y=(y_col, "min"), max_y=(y_col, "max"),
                min_z=(z_col, "min"), max_z=(z_col, "max"))
           .reset_index()
    )

    # early exit
    if show_fig:
        if len(agg) < 2:
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(df[x_col], df[y_col], df[z_col], s=8, c=(0.8,0.8,0.8), alpha=0.35, label="all points")
            ax.set_title("Tracks (no pair candidates)")
            ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
            plt.tight_layout(); plt.show()
            return []

    ids = agg[track_col].to_numpy()
    starts = agg["start_s"].to_numpy()
    ends   = agg["end_s"].to_numpy()
    min_x  = agg["min_x"].to_numpy(); max_x = agg["max_x"].to_numpy()
    min_y  = agg["min_y"].to_numpy(); max_y = agg["max_y"].to_numpy()
    min_z  = agg["min_z"].to_numpy(); max_z = agg["max_z"].to_numpy()

    # --- collect overlap intervals per track ---
    intervals_by_track = defaultdict(list)

    for i in range(len(agg)):
        for j in range(i+1, len(agg)):
            # temporal overlap on spans
            ov_start = max(starts[i], starts[j])
            ov_end   = min(ends[i], ends[j])
            ov_len   = ov_end - ov_start
            time_ok = ((ov_len >= 0.0) if include_touching else (ov_len > 0.0)) and (ov_len >= min_overlap_s)
            if not time_ok:
                continue

            # per-axis AABB separation (spatial gating)
            sep_x = _interval_sep(min_x[i], max_x[i], min_x[j], max_x[j])
            sep_y = _interval_sep(min_y[i], max_y[i], min_y[j], max_y[j])
            sep_z = _interval_sep(min_z[i], max_z[i], min_z[j], max_z[j])
            space_ok = (sep_x <= thr_x) and (sep_y <= thr_y) and (sep_z <= thr_z)
            if not space_ok:
                continue

            # record overlap interval for both tracks
            intervals_by_track[ids[i]].append((ov_start, ov_end))
            intervals_by_track[ids[j]].append((ov_start, ov_end))

    # merge intervals per track
    for tid in list(intervals_by_track.keys()):
        intervals_by_track[tid] = _merge_intervals(intervals_by_track[tid])

    overlapping_ids = sorted(intervals_by_track.keys())

    # --- Build mask for points inside any overlap interval (per track) ---
    mask = np.zeros(len(df), dtype=bool)
    if overlapping_ids:
        for tid in overlapping_ids:
            m_tid = (df[track_col] == tid).to_numpy()
            rngs = intervals_by_track[tid]
            if not rngs:
                continue
            # accumulate intervals for this track
            m_any = np.zeros(len(df), dtype=bool)
            for s, e in rngs:
                if include_touching:
                    m_rng = (ts_all >= s) & (ts_all <= e)
                else:
                    m_rng = (ts_all > s) & (ts_all < e)
                m_any |= m_rng
            mask |= (m_tid & m_any)

    # --- Plot ---
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    # Base points in gray
    ax.scatter(df[x_col], df[y_col], df[z_col], s=8, c=(0.82, 0.82, 0.82), alpha=0.25, label="non-overlap")

# Overlay only overlapping segments, colored by time
    if mask.any():
        sc = ax.scatter(df.loc[mask, x_col], df.loc[mask, y_col], df.loc[mask, z_col],
                        s=14, c=ts_all[mask], cmap=cmap_name, alpha=0.95)
        cbar = plt.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
        cbar.set_label("overlap time (s)")

    ax.set_title("Time-overlapping segments colored by time (spatially gated)")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    plt.tight_layout(); plt.show()

    return overlapping_ids


# Helper: merge possibly overlapping intervals
def _merge_intervals(intervals: list[tuple[pd.Timestamp, pd.Timestamp]]):
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda t: t[0])
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [tuple(x) for x in merged]




def create_splits_in_cluster(
    df: pd.DataFrame,
    track_col: str = "data.trk_id",
    ts_col: str = "event_ts",
    spatial_cols: tuple[str, str, str] = ("data.trk_X", "data.trk_Y", "data.trk_Z"),
    cluster_col: str = "st_cluster_id",
    include_touching: bool = True,
    min_overlap_s: float = 0.0,
    
):
    """
    Detect time overlaps only, scoped within each cluster. Pairs are reported as:
      Track <tid_b> split of <tid_a>.

    Returns
    -------
    If return_data is False:
        fig, ax3d, ax_time, df_splits, df_others
    If return_data is True:
        fig, ax3d, ax_time, df_splits, df_others, intervals_by_track

    Notes
    -----
    - df_splits contains ONLY the 'second' tracks (tid_b) from overlapping pairs,
      and has column 'root_split' with the chosen first track (tid_a).
    - df_others contains all remaining tracks (including the 'first' tracks, tid_a),
      and now has column 'prev_track' = previous non-split track in SAME cluster
      by start-time order; NaN if this is the first in that cluster.
    """
    
    def _as_int_or_na(v):
        if pd.isna(v) or v == "":
            return pd.NA
        try:
            return int(v)
        except Exception:
            try:
                return int(float(v))
            except Exception:
                return pd.NA



    if len(spatial_cols) != 3:
        raise ValueError("plot_splits_in_cluster: spatial_cols must be a 3-tuple (x,y,z)")

    xcol, ycol, zcol = spatial_cols

    data = df.dropna(subset=[track_col]).copy()
    data[ts_col] = pd.to_datetime(data[ts_col], utc=True, errors="coerce")

    if cluster_col not in data.columns:
        raise KeyError(f"plot_splits_in_cluster: missing cluster column '{cluster_col}'")

    # Per-track spans and (mode) cluster assignment
    gsrc = data.dropna(subset=[track_col])
    spans = (
        gsrc.groupby(track_col)[ts_col]
            .agg(start="min", end="max")
            .reset_index()
            .dropna(subset=["start", "end"])
    )
    cluster_mode = (
        gsrc[[track_col, cluster_col]]
        .groupby(track_col)[cluster_col]
        .agg(lambda s: s.value_counts(dropna=False).index[0] if len(s) else np.nan)
        .reset_index()
        .rename(columns={cluster_col: "cluster_id"})
    )
    meta = spans.merge(cluster_mode, on=track_col, how="left")

    # Compute overlap windows per track (cluster-scoped)
    intervals_by_track: dict = {tid: [] for tid in meta[track_col]}
    pairs_intervals: dict[tuple, list] = {}   # key: (cluster_id, tid_a, tid_b)

    ids    = meta[track_col].to_numpy()
    starts = meta["start"].to_numpy()
    ends   = meta["end"].to_numpy()

    for cid_val, idxs in meta.groupby("cluster_id").groups.items():
        idxs = list(idxs)
        if len(idxs) < 2:
            continue
        for a_pos in range(len(idxs)):
            i = idxs[a_pos]
            for b_pos in range(a_pos + 1, len(idxs)):
                j = idxs[b_pos]

                s = max(starts[i], starts[j])
                e = min(ends[i], ends[j])
                dur = (e - s).total_seconds()
                time_ok = ((dur >= 0.0) if include_touching else (dur > 0.0)) and (dur >= float(min_overlap_s))
                if not time_ok:
                    continue

                tid_a, tid_b = ids[i], ids[j]  # define ordering; b is the "second"
                intervals_by_track[tid_a].append((s, e))
                intervals_by_track[tid_b].append((s, e))
                key = (cid_val, tid_a, tid_b)
                pairs_intervals.setdefault(key, []).append((s, e))

    # Merge per-track intervals
    for tid in list(intervals_by_track.keys()):
        intervals_by_track[tid] = _merge_intervals(intervals_by_track[tid])

    # Build second_ids (the "split" tracks) and choose a single root (first) for each
    second_ids = {tid_b for (cid_val, tid_a, tid_b) in pairs_intervals.keys()}

    # Precompute start times for tie-breaks
    start_map = spans.set_index(track_col)["start"].to_dict()

    # Choose root (first) for each second by max total overlap seconds (tie -> earlier start)
    root_map: dict = {}
    for cid_val, tid_a, tid_b in pairs_intervals.keys():
        merged_ints = _merge_intervals(pairs_intervals[(cid_val, tid_a, tid_b)])
        total_sec = sum((e - s).total_seconds() for s, e in merged_ints)
        prev = root_map.get(tid_b)
        if prev is None:
            root_map[tid_b] = (tid_a, total_sec)
        else:
            prev_a, prev_sec = prev
            if (total_sec > prev_sec) or (
                np.isclose(total_sec, prev_sec) and start_map.get(tid_a, pd.Timestamp.max) < start_map.get(prev_a, pd.Timestamp.max)
            ):
                root_map[tid_b] = (tid_a, total_sec)
    root_split_map = {b: a for b, (a, _) in root_map.items()}

    # Data splits
    df_splits = data[data[track_col].isin(second_ids)].copy()
    df_splits["root_split"] = df_splits[track_col].map(root_split_map)

    df_others = data[~data[track_col].isin(second_ids)].copy()

    # --- NEW: prev_track for df_others (only within same cluster, ignore split tracks) ---
    # Build per-track prev mapping using only non-split tracks inside each cluster
    meta_others = meta[~meta[track_col].isin(second_ids)].copy()
    prev_map: dict = {}
    for cid_val, g in meta_others.groupby("cluster_id"):
        # sort by (start time, track id) for stability
        g_sorted = g.sort_values(["start", track_col], ascending=[True, True])
        prev_tid = np.nan
        for tid in g_sorted[track_col]:
            prev_map[tid] = _as_int_or_na(prev_tid)
            prev_tid = tid

    df_others["prev_track"] = df_others[track_col].map(prev_map)
    # force integer-with-NA (no decimals in display/CSV)

    # --- Print pairs by cluster (info) ---
    print(f"\nOverlapping pairs within clusters (using '{cluster_col}'):")
    if pairs_intervals:
        for key in sorted(pairs_intervals.keys(), key=lambda k: (str(k[0]), str(k[1]), str(k[2]))):
            cid_val, tid_a, tid_b = key
            merged = _merge_intervals(pairs_intervals[key])
            ints_str = "; ".join([f"[{s.isoformat()} .. {e.isoformat()}]" for s, e in merged])
            root_flag = "  <-- chosen root" if root_split_map.get(tid_b) == tid_a else ""
            print(f"  Target {cid_val} ; Track {tid_b} split of {tid_a} ; {ints_str}{root_flag}")
    else:
        print("  No qualifying overlapping pairs found inside clusters.")

        
    return df_splits, df_others, pairs_intervals,intervals_by_track, spans
    


def plot_splits_in_cluster(
    data,
    pairs_intervals,    
    intervals_by_track,
    spans,
    spatial_cols: tuple[str, str, str] = ("data.trk_X", "data.trk_Y", "data.trk_Z"),
    track_col: str = "data.trk_id",
    ts_col: str = "event_ts",
    cluster_col: str = "st_cluster_id",
    include_touching: bool = True,
    figsize=(14, 6),
    base_alpha: float = 0.20,
    base_size: int = 6,
    overlap_size: int = 28,
    cmap_name: str = "tab20",
         ):         # if True, also return intervals_by_track

    # --- Plot ---
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0])
    ax3d = fig.add_subplot(gs[0, 0], projection='3d')
    ax_time = fig.add_subplot(gs[0, 1])

    # Base layer in gray
    ax3d.scatter(
        data[spatial_cols[0]].to_numpy(),
        data[spatial_cols[1]].to_numpy(),
        data[spatial_cols[2]].to_numpy(),
        s=base_size, alpha=base_alpha, marker='o', linewidths=0, color='0.75'
    )

    # Helper: mask points (track == tid) & (ts in any intervals)
    def _mask_for_intervals(tid, intervals):
        if not intervals:
            return np.zeros(len(data), dtype=bool)
        ts_arr = data[ts_col].to_numpy()
        tid_arr = data[track_col].to_numpy()
        m_tid = (tid_arr == tid)
        m_any = np.zeros(len(data), dtype=bool)
        for s, e in intervals:
            m_rng = (ts_arr >= s) & (ts_arr <= e) if include_touching else (ts_arr > s) & (ts_arr < e)
            m_any |= m_rng
        return m_tid & m_any

    # Overlay per pair; color both tracks, black edge on the second track
    if pairs_intervals:
        cmap = plt.get_cmap(cmap_name)
        pair_list = sorted(pairs_intervals.keys(), key=lambda k: (str(k[0]), str(k[1]), str(k[2])))
        for k, (cid_val, tid_a, tid_b) in enumerate(pair_list):
            col = cmap(k % max(8, cmap.N))
            merged_ints = _merge_intervals(pairs_intervals[(cid_val, tid_a, tid_b)])

            m_a = _mask_for_intervals(tid_a, merged_ints)
            if m_a.any():
                ax3d.scatter(
                    data.loc[m_a, spatial_cols[0]],
                    data.loc[m_a, spatial_cols[1]],
                    data.loc[m_a, spatial_cols[2]],
                    s=overlap_size, marker='o', linewidths=0.0, color=col, alpha=0.95
                )

            m_b = _mask_for_intervals(tid_b, merged_ints)
            if m_b.any():
                ax3d.scatter(
                    data.loc[m_b, spatial_cols[0]],
                    data.loc[m_b, spatial_cols[1]],
                    data.loc[m_b, spatial_cols[2]],
                    s=overlap_size, marker='o', edgecolors='k', linewidths=0.7, color=col, alpha=0.95
                )

    ax3d.set_xlabel(spatial_cols[0]); ax3d.set_ylabel(spatial_cols[1]); ax3d.set_zlabel(spatial_cols[2])
    ax3d.set_title(f"Within-cluster overlap points (base gray) · using '{cluster_col}'")

    # Timeline – full spans + overlap intervals in red
    first_ts = data.groupby(track_col)[ts_col].min().to_dict()
    all_tids = sorted(first_ts.keys(), key=lambda t: first_ts[t])
    ymap = {tid: i for i, tid in enumerate(all_tids)}

    for _, row in spans.iterrows():
        y = ymap.get(row[track_col])
        if y is None:
            continue
        ax_time.hlines(y, row['start'], row['end'], colors='0.8', linewidth=3, alpha=0.9)

    for tid, ints in intervals_by_track.items():
        if not ints:
            continue
        y = ymap.get(tid)
        for s, e in ints:
            ax_time.hlines(y, s, e, colors='red', linewidth=4, alpha=0.95)

    ax_time.set_yticks(list(ymap.values()))
    ax_time.set_yticklabels([str(t) for t in all_tids])
    ax_time.set_ylabel(track_col)
    ax_time.set_xlabel(ts_col)
    ax_time.set_title("Time view: track spans (red = within-cluster overlap intervals)")

    fig.tight_layout()
    return fig, ax3d, ax_time


def find_common_break_split_ids(break_df, split_df, track_col: str = "data.trk_id") -> list:
    """
    Return the list of track IDs that appear in BOTH `break_df` and `split_df`.

    - Preserves the order of first appearance in `break_df`.
    - Ignores NaN / None IDs.
    """

    if track_col not in break_df.columns or track_col not in split_df.columns:
        raise KeyError(f"Missing '{track_col}' in one or both DataFrames.")

    # unique IDs in the order they first appear in break_df
    break_ids_ordered = list(dict.fromkeys(break_df[track_col].dropna().tolist()))
    # fast membership check from split_df
    split_ids_set = set(split_df[track_col].dropna().tolist())

    return [tid for tid in break_ids_ordered if tid in split_ids_set]


def plot_selected_tracks_3d(
    df: pd.DataFrame,
    track_ids: list,
    track_col: str = "data.trk_id",
    spatial_cols: tuple[str, str, str] = ("data.trk_X", "data.trk_Y", "data.trk_Z"),
    ax=None,
    cmap_name: str = "tab20",
    size: int = 10,
    alpha: float = 0.9,
    figsize=(9, 7),
    show: bool = True,
    return_artists: bool = False,
):
    """
    Scatter-plot only the given track_ids in 3D, each with a different color.

    Returns
    -------
    ax                       (if return_artists=False)
    or (ax, artists_dict)    (if return_artists=True)
    """
    if len(spatial_cols) != 3:
        raise ValueError("spatial_cols must be a 3-tuple (x, y, z)")

    xcol, ycol, zcol = spatial_cols

    # Filter rows for requested tracks and drop rows missing XYZ
    df_sub = df[df[track_col].isin(track_ids)].dropna(subset=[xcol, ycol, zcol]).copy()
    if df_sub.empty:
        raise ValueError("No data found for the provided track_ids after filtering/NaN drop.")

    # Preserve user-provided order; ignore IDs with no rows
    present_ids = df_sub[track_col].dropna().unique().tolist()
    ordered_ids = [tid for tid in track_ids if tid in present_ids]
    missing = [tid for tid in track_ids if tid not in present_ids]
    if missing:
        print(f"[plot_selected_tracks_3d] Warning: no rows for track_ids: {missing}")

    # Prepare axes
    created_ax = False
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
        created_ax = True

    # Color map
    cmap = plt.get_cmap(cmap_name)
    n_colors = max(8, cmap.N)

    artists = {"tracks": []}
    for idx, tid in enumerate(ordered_ids):
        g = df_sub[df_sub[track_col] == tid]
        if g.empty:
            continue
        color = cmap(idx % n_colors)
        art = ax.scatter(
            g[xcol].to_numpy(),
            g[ycol].to_numpy(),
            g[zcol].to_numpy(),
            s=size,
            alpha=alpha,
            marker="o",
            linewidths=0,
            color=color,
            label=str(tid),
        )
        artists["tracks"].append(art)

    # Cosmetics
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    ax.set_zlabel(zcol)
    ax.set_title("Selected tracks (3D)")
    ax.legend(loc="best", title=track_col)

    if created_ax and show:
        plt.tight_layout()
        plt.show()

    if return_artists:
        return ax, artists
    return ax

