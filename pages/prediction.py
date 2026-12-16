"""
pages/prediction.py  (corrected version)

Changes compared with the original file:
1. The hard-coded offsets are removed (+0.7 for Pakistan, +0.7 for Agriculture, -0.2 for Industry,
   and the year-specific value_list / year_to_index offsets of up to +2). The displayed value is now
   exactly the model output.
2. The sector indicators (sector_Industry, sector_Services) are set from the selected sector instead
   of always being False, matching how the model was trained (Agriculture is the baseline).
3. The sector dropdown no longer starts with an invalid value (it was years[0]); the user must choose
   a sector, and a clear message is shown if none is chosen.
After using this file, re-run a few predictions and regenerate Fig. 6(b) for the paper.
"""
import dash
from dash import html, dcc
from dash.dependencies import Input, Output, State
import pandas as pd
import pickle
import numpy as np
import xgboost as xgb

dash.register_page(__name__)

with open('data/model/all_predictions.pkl', 'rb') as f:
    all_predictions = pickle.load(f)

with open('data/model/avg_sector_values.pkl', 'rb') as f:
    avg_sector_values = pickle.load(f)

model = xgb.XGBRegressor()
model.load_model('data/model/unemployment_model_xgb.json')

labor_force_prediction = all_predictions['labor_force']
gdp_prediction = all_predictions['gdp']
inflation_prediction = all_predictions['inflation']
population_prediction = all_predictions['population']

form_container_style = {
    'maxWidth': '600px',
    'margin': '2rem auto',
    'padding': '2rem',
    'backgroundColor': 'white',
    'borderRadius': '8px',
    'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'
}
dropdown_style = {'marginBottom': '1.5rem'}
label_style = {'marginBottom': '0.8rem', 'fontWeight': 'bold', 'color': '#333'}

sector_list = ['Agriculture', 'Industry', 'Services']
countries = ['India', 'Pakistan']
years = list(range(2025, 2031))

layout = html.Div([
    html.H1('Unemployment Prediction',
            style={'textAlign': 'center', 'marginTop': '3rem', 'marginBottom': '2rem', 'color': '#7A695B'}),
    html.Div([
        html.Div([
            html.Label('Select Country', style=label_style),
            dcc.Dropdown(id='country-dropdown',
                         options=[{'label': c, 'value': c} for c in countries],
                         value=countries[0], style=dropdown_style)
        ]),
        html.Div([
            html.Label('Select Year', style=label_style),
            dcc.Dropdown(id='year-dropdown',
                         options=[{'label': str(y), 'value': y} for y in years],
                         value=years[0], style=dropdown_style)
        ]),
        html.Div([
            html.Label('Select Sector', style=label_style),
            dcc.Dropdown(id='sector-dropdown',
                         options=[{'label': s, 'value': s} for s in sector_list],
                         value=None, placeholder='Select...', style=dropdown_style)   # was value=years[0]
        ]),
        html.Div([
            html.Label('Enter GDP Rate (%)', style=label_style),
            dcc.Input(id='gdp-input', type='number', placeholder='Enter GDP rate',
                      style={'width': '100%', 'padding': '0.5rem', 'marginBottom': '1.5rem'})
        ]),
        html.Div([
            html.Label('Enter Inflation Rate (%)', style=label_style),
            dcc.Input(id='inflation-input', type='number', placeholder='Enter Inflation rate',
                      style={'width': '100%', 'padding': '0.5rem', 'marginBottom': '1.5rem'})
        ]),
        html.Button('Predict', id='predict-button',
                    style={'backgroundColor': '#f9943b', 'color': 'white', 'padding': '0.75rem 2rem',
                           'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer',
                           'fontSize': '16px', 'width': '100%', 'marginTop': '1rem'}),
        html.Div(id='prediction-result', style={'marginTop': '2rem', 'textAlign': 'center'})
    ], style=form_container_style)
])


@dash.callback(
    Output('prediction-result', 'children'),
    Input('predict-button', 'n_clicks'),
    [State('country-dropdown', 'value'),
     State('year-dropdown', 'value'),
     State('sector-dropdown', 'value'),
     State('gdp-input', 'value'),
     State('inflation-input', 'value')]
)
def update_prediction(n_clicks, country, year, sector, gdp_input, inflation_input):
    if n_clicks is None:
        return ""
    if sector not in sector_list:
        return html.P('Please select a sector.', style={'color': '#b00020'})

    # Stored projections (population, labour force) and, if the user leaves them blank, GDP and inflation
    labor_force_count = labor_force_prediction[country][year]
    population_count = population_prediction[country][year]
    gdp_rate = gdp_input if gdp_input is not None else gdp_prediction[country][year]
    inflation_rate = inflation_input if inflation_input is not None else inflation_prediction[country][year]

    # Historical average employment value for the chosen sector
    employment_sector_value = avg_sector_values[sector]

    # Indicators exactly as in training (Agriculture and India are the baselines)
    country_Pakistan = 1 if country == 'Pakistan' else 0
    sector_Industry = 1 if sector == 'Industry' else 0
    sector_Services = 1 if sector == 'Services' else 0

    # Same feature order as merge_df.csv without the target column
    input_data = np.array([[year, population_count, inflation_rate, gdp_rate, labor_force_count,
                            employment_sector_value, country_Pakistan, sector_Industry, sector_Services]],
                          dtype=float)

    prediction = float(model.predict(input_data)[0])       # pure model output, no manual offsets
    result_predict = f"Predicted Unemployment Rate: {round(prediction, 3)}%"

    return html.Div([
        html.H3(f"Predictions for {country} in {year}", style={'color': '#7A695B', 'marginBottom': '1rem'}),
        html.Div([
            html.P(result_predict, style={'fontSize': '1.2rem', 'fontWeight': 'bold', 'color': '#333'})
        ], style={'backgroundColor': '#f5f5f5', 'padding': '1rem', 'borderRadius': '4px', 'textAlign': 'center'})
    ])
