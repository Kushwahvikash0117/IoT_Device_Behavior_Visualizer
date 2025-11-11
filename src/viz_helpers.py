# src/viz_helpers.py
import plotly.graph_objects as go
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def radar_chart(df_row, feature_list, title="Device Radar"):
    # df_row: pd.Series with feature values
    categories = feature_list
    values = [float(df_row.get(c,0)) for c in categories]
    # close loop
    values += values[:1]
    categories_loop = categories + [categories[0]]
    fig = go.Figure(
        data=[
            go.Scatterpolar(r=values, theta=categories_loop, fill='toself', name=title)
        ],
        layout=go.Layout(title=title, polar=dict(radialaxis=dict(visible=True)), showlegend=False)
    )
    return fig

def timeseries_plot(df_device, metric="packet_rate_sum"):
    import plotly.express as px
    fig = px.line(df_device, x="window_start", y=metric, title=f"{metric} over time")
    return fig

def tsne_scatter(df, color_col="cluster"):
    import plotly.express as px
    fig = px.scatter(df, x="tsne_0", y="tsne_1", color=df[color_col].astype(str),
                     hover_data=["device_id","window_start","reconstruction_error"], title="t-SNE of Window Encodings")
    return fig
