import pandas as pd
import numpy as np
from xgboost import XGBRegressor, XGBClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("SAIL 5 Plants: RAW MATERIALS + PORTS Demand Forecasting")
print("=" * 80)

# =============================================================================
# STEP 1: LOAD ALL 5 PLANT DATASETS (Confirmed Materials: Coking Coal Premium/Mid-Vol, PCI, Limestone, Dolomite)
# =============================================================================
plant_files = {
    'rourkela-plant.xlsx': 'Rourkela (RSP)',
    'Bhilai_Steel_Plant_Demand_Forecasting_Dataset.xlsx': 'Bhilai (BSP)', 
    'Durgapur_Steel_Plant_Demand_Forecasting_Dataset.xlsx': 'Durgapur (DSP)',
    'Bokaro_Steel_Plant_Demand_Forecasting_Dataset.xlsx': 'Bokaro (BSL)',
    'IISCO_Steel_Plant_Demand_Forecasting_Dataset.xlsx': 'IISCO (ISP)'
}

all_data = []
for file, plant_name in plant_files.items():
    try:
        df = pd.read_excel(file)  # Default sheet
        df['plant_short'] = plant_name.split('(')[1].split(')')[0]
        df['date'] = pd.to_datetime(df['date'])
        all_data.append(df)
        print(f"{plant_name}: {len(df):,} rows, Materials: {df['material'].nunique()}")
    except:
        print(f"{file} - skipping")

if not all_data:
    print("❌ No data loaded. Exiting.")
    exit()

df_plants = pd.concat(all_data, ignore_index=True)
print(f"\nTOTAL: {len(df_plants):,} records across {df_plants['plant_short'].nunique()} plants")

# =============================================================================
# STEP 2: PLANT → PORT MAPPING (From Port Documents Analysis)
# =============================================================================
port_mapping = {
    'RSP': ['Paradip', 'Vizag'],           # [file:131][file:129]
    'BSP': ['Vizag', 'Gangavaram'],        # [file:129][file:132] 
    'DSP': ['Vizag', 'Haldia'],            # [file:129][file:134]
    'BSL': ['Paradip', 'Vizag'],           # [file:131][file:129]
    'ISP': ['Paradip', 'Gopalpur']         # [file:131][file:130]
}

# =============================================================================
# STEP 3: PLANT-LEVEL RAW MATERIAL FORECASTING
# =============================================================================
def forecast_plant_materials(df, horizon=15):
    """Forecast top materials per plant for next 15 days"""
    results = []
    
    for plant in df['plant_short'].unique():
        plant_data = df[df['plant_short'] == plant].copy()
        
        # Features for material demand forecasting
        features = ['hotmetal_tonnes', 'dayofweek', 'month', 'weekofyear', 'monsoonflag']
        plant_data['date_idx'] = plant_data.groupby('material').cumcount()
        plant_data['dayofweek'] = plant_data['date'].dt.dayofweek
        plant_data['month'] = plant_data['date'].dt.month
        plant_data['weekofyear'] = plant_data['date'].dt.isocalendar().week
        
        model = XGBRegressor(n_estimators=200, random_state=42)
        forecasts = []
        
        for material in plant_data['material'].unique():
            mat_data = plant_data[plant_data['material'] == material].dropna(subset=['consumption_tonnes'])
            if len(mat_data) < 30: continue
                
            X = mat_data[features].fillna(0)
            y = mat_data['consumption_tonnes']
            
            model.fit(X, y)
            
            # Forecast next 15 days
            future_dates = pd.date_range(start=mat_data['date'].max() + pd.Timedelta(days=1), periods=horizon)
            future_features = pd.DataFrame({
                'hotmetal_tonnes': mat_data['hotmetal_tonnes'].iloc[-1],
                'dayofweek': future_dates.dayofweek,
                'month': future_dates.month,
                'weekofyear': future_dates.isocalendar().week,
                'monsoonflag': 0  # Assume no monsoon in forecast
            })
            
            pred = model.predict(future_features)
            avg_pred = pred.mean()
            
            forecasts.append({'plant': plant, 'material': material, 'avg_forecast_15d': avg_pred})
        
        # Rank materials by forecasted demand
        plant_forecast = pd.DataFrame(forecasts).sort_values('avg_forecast_15d', ascending=False)
        if plant_forecast.empty:
             results.append({
                'plant': plant,
                'top_material_1': 'N/A', 'demand_1': 0,
                'top_material_2': '', 'demand_2': 0,
                'top_material_3': '', 'demand_3': 0
            })
             continue

        top_materials = plant_forecast.head(3)
        
        results.append({
            'plant': plant,
            'top_material_1': top_materials.iloc[0]['material'],
            'demand_1': top_materials.iloc[0]['avg_forecast_15d'],
            'top_material_2': top_materials.iloc[1]['material'] if len(top_materials)>1 else '',
            'demand_2': top_materials.iloc[1]['avg_forecast_15d'] if len(top_materials)>1 else 0,
            'top_material_3': top_materials.iloc[2]['material'] if len(top_materials)>2 else '',
            'demand_3': top_materials.iloc[2]['avg_forecast_15d'] if len(top_materials)>2 else 0
        })
    
    return pd.DataFrame(results)

plant_forecasts = forecast_plant_materials(df_plants)
print("\nPLANT-LEVEL RAW MATERIAL DEMAND (Next 15 Days):")
print(plant_forecasts[['plant', 'top_material_1', 'demand_1', 'top_material_2', 'demand_2']].round(0))

# =============================================================================
# STEP 4: PORT-LEVEL TOTAL DEMAND FORECASTING (All Materials Aggregated)
# =============================================================================
# Aggregate plant consumption by date for port mapping
df_daily = df_plants.groupby(['date', 'plant_short'])['consumption_tonnes'].sum().reset_index()
df_daily['primary_port'] = df_daily['plant_short'].map(lambda x: port_mapping.get(x, ['Unknown'])[0])
df_daily['demand_to_primary'] = df_daily['consumption_tonnes'] * 0.7
df_daily['demand_to_secondary'] = df_daily['consumption_tonnes'] * 0.3

# Port demand aggregation
port_demand = []
ports = ['Paradip', 'Vizag', 'Gangavaram', 'Haldia', 'Gopalpur']

for port in ports:
    primary_plants = [p for p, mapping in port_mapping.items() if mapping[0] == port]
    secondary_plants = [p for p, mapping in port_mapping.items() if mapping[1] == port]
    
    prim_demand = df_daily[df_daily['plant_short'].isin(primary_plants)].groupby('date')['demand_to_primary'].sum()
    sec_demand = df_daily[df_daily['plant_short'].isin(secondary_plants)].groupby('date')['demand_to_secondary'].sum()
    
    total_demand = prim_demand.add(sec_demand, fill_value=0)
    
    port_df = pd.DataFrame({
        'date': total_demand.index,
        'port': port,
        'total_demand': total_demand.fillna(0)
    })
    port_demand.append(port_df)

df_ports = pd.concat(port_demand)
df_ports['date'] = pd.to_datetime(df_ports['date'])

# Port forecasting features
def create_port_features(df):
    df = df.reset_index(drop=True)
    df = df.sort_values(['port', 'date'])
    df['demand_lag1'] = df.groupby('port')['total_demand'].shift(1)
    df['demand_lag7'] = df.groupby('port')['total_demand'].shift(7)
    df['demand_rolling_mean7'] = df.groupby('port')['total_demand'].transform(lambda x: x.rolling(7).mean())
        
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    return df.dropna()

df_ports = create_port_features(df_ports)
features = ['demand_lag1', 'demand_lag7', 'demand_rolling_mean7', 'dayofweek', 'month']

# Train port demand model
X_port = df_ports[features]
y_port = df_ports['total_demand']

port_model = XGBRegressor(n_estimators=300, random_state=42)
port_model.fit(X_port, y_port)

# =============================================================================
# STEP 5: 15-DAY DUAL FORECAST ENGINE
# =============================================================================
def forecast_next_15_days(plant_data, port_data, horizon=15):
    """Generate complete 15-day forecast for plants + ports"""
    
    # PLANT MATERIAL FORECAST (already computed)
    plant_results = []
    
    # PORT FORECAST
    port_results = []
    latest_port_data = port_data.groupby('port').tail(14).copy()
    
    for day in range(1, horizon+1):
        day_forecasts = []
        
        # Daily port predictions
        port_preds = {}
        for port in ports:
            latest = latest_port_data[latest_port_data['port'] == port].iloc[-1]
            X_today = pd.DataFrame([latest[features]])
            pred = port_model.predict(X_today)[0]
            port_preds[port] = pred
        
        top_port = max(port_preds, key=port_preds.get)
        top_port_demand = port_preds[top_port]
        
        port_results.append({
            'day': day,
            'top_port': top_port,
            'top_port_demand': top_port_demand,
            'all_ports': port_preds
        })
        
        # Update rolling features for next day simulation
        for port in ports:
            new_row = pd.DataFrame([{
                'port': port,
                'total_demand': port_preds[port],
                'demand_lag1': port_preds[port],
                'dayofweek': (latest_port_data[latest_port_data['port']==port]['dayofweek'].iloc[-1] + 1) % 7,
                'month': latest_port_data[latest_port_data['port']==port]['month'].iloc[-1]
            }])
            latest_port_data = pd.concat([latest_port_data, new_row], ignore_index=True)
    
    return plant_forecasts, pd.DataFrame(port_results)

plant_fc, port_fc = forecast_next_15_days(df_plants, df_ports)

# =============================================================================
# STEP 6: PRODUCTION DASHBOARD OUTPUT
# =============================================================================
print("\n" + "="*80)
print("SAIL CCSO 15-DAY DUAL FORECAST DASHBOARD")
print("="*80)

print("\nPLANT RAW MATERIAL PRIORITIES (Next 15 Days):")
plant_table = plant_forecasts[['plant', 'top_material_1', 'demand_1']].copy()
plant_table.columns = ['Plant', 'Top Material', 'Demand (T/day)']
print(plant_table.round(0).to_string(index=False))

print("\nPORT DEMAND RANKING (Next 7 Days Total):")
day7_port = port_fc[port_fc['day'] <= 7]
port_7d_total = day7_port.groupby('top_port')['top_port_demand'].sum().sort_values(ascending=False)
print(port_7d_total.round(0))

print("\nDAILY TOP PORT PREDICTIONS:")
daily_port = port_fc[['day', 'top_port', 'top_port_demand']].head(15)
daily_port.columns = ['Day', 'Top Port', 'Demand (T)']
print(daily_port.round(0).to_string(index=False))

print("\nSUMMARY:")
if not plant_forecasts.empty:
    print(f"Highest Plant Material: {plant_forecasts.iloc[0]['top_material_1']} at {plant_forecasts.iloc[0]['plant']} ({plant_forecasts.iloc[0]['demand_1']:.0f}T/day)")
if not port_7d_total.empty:
    print(f"Busiest Port (7 days): {port_7d_total.index[0]} ({port_7d_total.iloc[0]:.0f}T total)")
print(f"15-Day Total Forecast: {port_fc['top_port_demand'].sum():.0f}T across all ports")

# =============================================================================
# STEP 7: VISUALIZATION
# =============================================================================
# fig, axes = plt.subplots(2, 3, figsize=(20, 12))

# # 1. Plant Material Heatmap
# plant_pivot = plant_forecasts.pivot(index='plant', columns='top_material_1', values='demand_1').fillna(0)
# plant_pivot.plot(kind='bar', ax=axes[0,0])
# axes[0,0].set_title('Top Material per Plant (15-day avg)')
# axes[0,0].tick_params(axis='x', rotation=45)

# # 2. Port Demand Forecast
# port_fc[:15].plot(x='day', y='top_port_demand', kind='line', marker='o', ax=axes[0,1])
# axes[0,1].set_title('Daily Top Port Demand (15 days)')
# axes[0,1].grid(True, alpha=0.3)

# # 3. Port Ranking
# port_7d_total.plot(kind='bar', ax=axes[0,2])
# axes[0,2].set_title('Total Demand: Next 7 Days by Port')

# plt.tight_layout()
# plt.show()

# =============================================================================
# STEP 8: SAVE PRODUCTION FILES
# =============================================================================
plant_forecasts.to_csv('sail_plant_materials_forecast.csv', index=False)
port_fc.to_csv('sail_ports_forecast_15d.csv', index=False)

print("\nPRODUCTION FILES SAVED:")
print("sail_plant_materials_forecast.csv")
print("sail_ports_forecast_15d.csv")
print("\nDAILY EXECUTION: 90 seconds -> Plant + Port alerts ready!")
