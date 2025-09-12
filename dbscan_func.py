import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import colorsys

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



def cluster_plot_title(fig,loop_eps_sp,loop_eps_tm):
   ax = fig.add_subplot(122, projection="3d")
   ax.set_title("ST-DBSCAN clusters.   eps_spt = " + str(loop_eps_sp) + "eps_tmp = " + str(loop_eps_tm))
 

def plot_raw_data(df,fig):
    
    ax = fig.add_subplot(121, projection='3d')

    ids = df["data.trk_id"].unique()

    colors = plt.cm.tab10(np.linspace(0, 1, len(ids)))  # colormap with distinct colors
    color_map = dict(zip(ids, colors))

    # Plot each id separately
    for id_val, group_df in df.groupby("data.trk_id"):
        ax.scatter(group_df["data.trk_X"], group_df["data.trk_Y"], group_df["data.trk_Z"],
                label=f"id {id_val}", color=color_map[id_val], s=40)

         
    ax.set_title("Radar - raw data")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.view_init(elev=45, azim=45)
   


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





    
