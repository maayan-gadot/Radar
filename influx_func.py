#  Influx
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
import pandas as pd
import numpy as np
from datetime import datetime

def send_df_to_influx(
    df: pd.DataFrame,
    bucket: str = "Radar",
    measurements: str = "radar_points",
    url: str | None = None,
    org: str | None = None,
    token: str | None = None,
    time_col: str = "event_ts", # tz-aware Timestamp per row (UTC preferred)
    default_run_date: str | datetime | None = None, # if time_col missing, combine with TOD
    local_tz: str = "Asia/Jerusalem",
    tag_cols: list[str] | None = None, # will default to track/cluster columns if present
    field_cols: list[str] | None = None, # will default to all numeric cols except tags/time
    batch_size: int = 5000,
    ) -> int:
    """Write DataFrame rows to InfluxDB 2.x as points.
    """

    # Ensure we have a time column
    df2 = df.copy()
    if time_col not in df2.columns:
        if default_run_date is None:
            raise RuntimeError(f"time_col '{time_col}' not found and default_run_date not provided.")
    if "TOD" not in df2.columns:
        raise RuntimeError(
            f"time_col '{time_col}' not found and no 'TOD' column to derive from."
        )
    # df2 = add_date_to_tod(df2, run_date=default_run_date, tod_col="TOD", out_col=time_col, local_tz=local_tz)


    # Default tags/fields
    if tag_cols is None:
        tag_candidates = [
        "data.trk_id",
        "st_cluster_id_pure" if "st_cluster_id_pure" in df2.columns else None,
        "st_cluster_id" if "st_cluster_id" in df2.columns else None,
        ]
        tag_cols = [c for c in tag_candidates if c and c in df2.columns]


    if field_cols is None:
        # numeric columns except tags and time
        exclude = set(tag_cols + [time_col])
        field_cols = [
            c for c in df2.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df2[c])
        ]
        # If nothing numeric, fallback to a minimal field set
        if not field_cols:
            field_cols = [c for c in df2.columns if c not in exclude][:3]
    total = 0
    with InfluxDBClient(url=url, token=token, org=org, timeout=60000) as client:
        write_api = client.write_api(write_options=SYNCHRONOUS)
        points = []

        # Pre-locate indices for speed
        for _, row in df2.iterrows():
            # Timestamp handling
            # Build and send points in batches
            ts = row.get(time_col)
            if pd.isna(ts):
                continue # skip rows without a timestamp
            ts = pd.Timestamp(ts)
            if ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")


            p = Point(measurements).time(ts, WritePrecision.NS)


            # Tags (store as strings)
            for tcol in tag_cols:
                val = row.get(tcol)
                if pd.isna(val):
                    continue
                try:
                    sval = str(int(val)) if isinstance(val, (int, np.integer)) or (isinstance(val, float) and val.is_integer()) else str(val)
                except Exception:
                    sval = str(val)
                p = p.tag(str(tcol), sval)


            # Fields
            has_field = False
            for fcol in field_cols:
                if fcol == time_col:
                    continue
                val = row.get(fcol)
                if pd.isna(val):
                    continue
                try:
                    if isinstance(val, (bool, np.bool_)):
                        p = p.field(str(fcol), bool(val))
                    elif isinstance(val, (int, np.integer)):
                        p = p.field(str(fcol), int(val))
                    elif isinstance(val, (float, np.floating)):
                        p = p.field(str(fcol), float(val))
                    else:
                        p = p.field(str(fcol), str(val))
                    has_field = True
                except Exception:
                    # skip problematic field
                    continue


            # Influx requires at least one field
            if not has_field:
                p = p.field("_count", 1)


            points.append(p)
            if len(points) >= batch_size:
                write_api.write(bucket=bucket, org=org, record=points)
                total += len(points)
                points.clear()


        if points:
            write_api.write(bucket=bucket, org=org, record=points)
            total += len(points)


    return total

