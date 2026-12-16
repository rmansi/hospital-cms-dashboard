"""Hospital Cost & Outcome Dashboard.

Interactive Dash app over real CMS data (data/processed_data.csv, written by main_notebook.ipynb).
Run:  python project-code/app.py   then open http://127.0.0.1:8050
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dash_table, dcc, html

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed_data.csv"

df = pd.read_csv(DATA_PATH, dtype={"Facility ID": str})
df["Status"] = df["Above_Expected"].map({1: "Above expected (ERR > 1)", 0: "At or below expected"})
df["Label"] = df["Facility Name"].str.title() + " - " + df["City/Town"].str.title() + ", " + df["State"]

STATUS_COLORS = {"Above expected (ERR > 1)": "#d1495b", "At or below expected": "#2e86ab"}
ALL = "All"

CARD_STYLE = {"background": "white", "borderRadius": "8px", "padding": "16px 20px",
              "boxShadow": "0 1px 3px rgba(0,0,0,0.12)", "flex": "1", "minWidth": "180px"}
PANEL_STYLE = {"background": "white", "borderRadius": "8px", "padding": "12px",
               "boxShadow": "0 1px 3px rgba(0,0,0,0.12)"}


def options(values):
    return [{"label": ALL, "value": ALL}] + [{"label": v, "value": v} for v in sorted(values.dropna().unique())]


def kpi(title, value_id):
    return html.Div([html.Div(title, style={"color": "#6c757d", "fontSize": "0.85rem"}),
                     html.Div(id=value_id, style={"fontSize": "1.6rem", "fontWeight": "600"})], style=CARD_STYLE)


app = Dash(__name__, title="Hospital Cost & Outcome Dashboard")
server = app.server

app.layout = html.Div(style={"fontFamily": "Segoe UI, Arial, sans-serif", "background": "#f4f6f8",
                             "padding": "20px 28px", "minHeight": "100vh"}, children=[
    html.H2("Hospital Cost & Outcome Dashboard", style={"marginBottom": "4px"}),
    html.P(f"{len(df):,} US acute care hospitals - CMS Hospital Readmissions Reduction Program ("
           "July 2020 - June 2023), Medicare inpatient payments (2023) and Hospital General Information.",
           style={"color": "#6c757d", "marginTop": 0}),

    html.Div(style={"display": "flex", "gap": "16px", "marginBottom": "16px"}, children=[
        html.Div([html.Label("State"), dcc.Dropdown(id="state", options=options(df["State"]), value=ALL,
                                                    clearable=False)], style={"width": "200px"}),
        html.Div([html.Label("Ownership"), dcc.Dropdown(id="ownership", options=options(df["Hospital Ownership"]),
                                                        value=ALL, clearable=False)], style={"width": "380px"}),
    ]),

    html.Div(style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "marginBottom": "16px"}, children=[
        kpi("Hospitals", "kpi-n"),
        kpi("Readmitting more than expected", "kpi-above"),
        kpi("Median Excess Readmission Ratio", "kpi-err"),
        kpi("Median Medicare payment per discharge", "kpi-pay"),
    ]),

    html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"}, children=[
        html.Div(dcc.Graph(id="map"), style=PANEL_STYLE),
        html.Div(dcc.Graph(id="scatter"), style=PANEL_STYLE),
    ]),

    html.Div(style={**PANEL_STYLE, "marginTop": "16px"}, children=[
        html.H4("Hospital report card", style={"marginTop": 0}),
        dcc.Dropdown(id="hospital", placeholder="Search a hospital by name or city...",
                     options=[{"label": l, "value": f} for l, f in sorted(zip(df["Label"], df["Facility ID"]))]),
        html.Div(id="report-card", style={"marginTop": "12px"}),
    ]),

    html.P("Excess Readmission Ratio (ERR) = a hospital's predicted 30-day readmission rate divided by the rate "
           "expected for a similar hospital with the same patients. ERR > 1 means more readmissions than expected. "
           "Model probability comes from a random forest using cost, patient-mix and hospital features only "
           "(out-of-fold predictions, test ROC-AUC about 0.70).",
           style={"color": "#6c757d", "fontSize": "0.8rem", "marginTop": "16px"}),
])


def filter_df(state, ownership):
    out = df
    if state != ALL:
        out = out[out["State"] == state]
    if ownership != ALL:
        out = out[out["Hospital Ownership"] == ownership]
    return out


@app.callback(
    Output("kpi-n", "children"), Output("kpi-above", "children"), Output("kpi-err", "children"),
    Output("kpi-pay", "children"), Output("map", "figure"), Output("scatter", "figure"),
    Input("state", "value"), Input("ownership", "value"),
)
def update(state, ownership):
    d = filter_df(state, ownership)
    if d.empty:
        empty = px.scatter(title="No hospitals match these filters")
        return "0", "-", "-", "-", empty, empty

    by_state = (filter_df(ALL, ownership).groupby("State")
                .agg(hospitals=("ERR", "size"), pct_above=("Above_Expected", "mean"), mean_err=("ERR", "mean"))
                .reset_index())
    by_state["pct_above"] *= 100
    fig_map = px.choropleth(by_state, locations="State", locationmode="USA-states", scope="usa",
                            color="pct_above", color_continuous_scale="RdBu_r", range_color=(20, 80),
                            hover_data={"hospitals": True, "mean_err": ":.3f", "pct_above": ":.0f"},
                            labels={"pct_above": "% above expected", "mean_err": "Mean ERR"},
                            title="Share of hospitals readmitting more than expected")
    fig_map.update_layout(margin=dict(l=0, r=0, t=40, b=0))

    fig_scatter = px.scatter(d, x="Mdcr_Pymt_per_Dschrg", y="ERR", color="Status", log_x=True, opacity=0.6,
                             color_discrete_map=STATUS_COLORS, hover_name="Facility Name",
                             hover_data={"State": True, "Hospital Ownership": True, "ERR": ":.3f",
                                         "Mdcr_Pymt_per_Dschrg": ":$,.0f", "Status": False},
                             labels={"Mdcr_Pymt_per_Dschrg": "Medicare payment per discharge ($, log scale)",
                                     "ERR": "Excess Readmission Ratio"},
                             title="Cost vs readmission outcome")
    fig_scatter.add_hline(y=1, line_dash="dash", line_color="gray")
    fig_scatter.update_layout(legend=dict(orientation="h", y=-0.2), margin=dict(t=40))

    return (f"{len(d):,}", f"{d['Above_Expected'].mean():.0%}", f"{d['ERR'].median():.3f}",
            f"${d['Mdcr_Pymt_per_Dschrg'].median():,.0f}", fig_map, fig_scatter)


REPORT_ROWS = [
    ("Excess Readmission Ratio", "ERR", "{:.3f}"),
    ("Model probability of ERR > 1", "Predicted_Prob_Above_1", "{:.0%}"),
    ("CMS star rating", "Hospital overall rating", "{:.0f}"),
    ("Medicare discharges (2023)", "Tot_Dschrgs", "{:,.0f}"),
    ("Medicare payment per discharge", "Mdcr_Pymt_per_Dschrg", "${:,.0f}"),
    ("Charges per discharge", "Charges_per_Dschrg", "${:,.0f}"),
    ("Charges / Medicare payment", "Cost_Ratio_Charges_vs_Medicare", "{:.2f}"),
    ("Total / Medicare payment", "Cost_Ratio_Total_vs_Medicare", "{:.2f}"),
    ("Average length of stay (days)", "Avg_Length_of_Stay", "{:.1f}"),
    ("Patient risk score", "Bene_Avg_Risk_Scre", "{:.2f}"),
    ("Dual-eligible patients", "Dual_Eligible_Share", "{:.0%}"),
]


def fmt(template, value):
    return "n/a" if pd.isna(value) else template.format(value)


@app.callback(Output("report-card", "children"), Input("hospital", "value"))
def report_card(facility_id):
    if not facility_id:
        return html.P("Pick a hospital to compare it with the median hospital in its state.",
                      style={"color": "#6c757d"})
    h = df[df["Facility ID"] == facility_id].iloc[0]
    peers = df[df["State"] == h["State"]]
    rows = [{"Metric": label, "This hospital": fmt(template, h[col]),
             f"{h['State']} median ({len(peers)} hospitals)": fmt(template, peers[col].median())}
            for label, col, template in REPORT_ROWS]
    verdict_color = STATUS_COLORS[h["Status"]]
    return html.Div([
        html.Div([html.B(h["Facility Name"].title()),
                  html.Span(f"  {h['City/Town'].title()}, {h['State']} - {h['Hospital Ownership']}",
                            style={"color": "#6c757d"})]),
        html.Div(h["Status"], style={"color": "white", "background": verdict_color, "display": "inline-block",
                                     "padding": "2px 10px", "borderRadius": "12px", "margin": "8px 0",
                                     "fontSize": "0.85rem"}),
        dash_table.DataTable(rows, style_cell={"textAlign": "left", "padding": "6px", "fontFamily": "inherit"},
                             style_header={"fontWeight": "600", "background": "#f4f6f8"}),
    ])


if __name__ == "__main__":
    app.run(debug=False)
