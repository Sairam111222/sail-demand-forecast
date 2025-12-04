import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Configuration
plants = {
    'rourkela-plant.xlsx': 'Rourkela (RSP)',
    'Bhilai_Steel_Plant_Demand_Forecasting_Dataset.xlsx': 'Bhilai (BSP)', 
    'Durgapur_Steel_Plant_Demand_Forecasting_Dataset.xlsx': 'Durgapur (DSP)',
    'Bokaro_Steel_Plant_Demand_Forecasting_Dataset.xlsx': 'Bokaro (BSL)',
    'IISCO_Steel_Plant_Demand_Forecasting_Dataset.xlsx': 'IISCO (ISP)'
}

materials = ['Coking Coal Premium', 'Coking Coal Mid-Vol', 'PCI', 'Limestone', 'Dolomite']

start_date = datetime(2023, 1, 1)
end_date = datetime(2023, 12, 31)
date_range = pd.date_range(start=start_date, end=end_date)

print("Generating dummy data...")

for filename, plant_name in plants.items():
    data = []
    for date in date_range:
        # Simulate hot metal production (varies by plant size roughly)
        hotmetal = np.random.normal(10000, 1000) 
        
        for material in materials:
            # Simulate consumption based on hot metal and material type
            # Coking coal ~ 0.8 * hotmetal, Limestone ~ 0.2 * hotmetal, etc.
            base_factor = {
                'Coking Coal Premium': 0.4,
                'Coking Coal Mid-Vol': 0.4,
                'PCI': 0.15,
                'Limestone': 0.2,
                'Dolomite': 0.1
            }[material]
            
            consumption = hotmetal * base_factor * np.random.normal(1, 0.05)
            
            data.append({
                'date': date,
                'material': material,
                'consumption_tonnes': max(0, consumption),
                'hotmetal_tonnes': hotmetal,
                'monsoonflag': 1 if date.month in [6, 7, 8, 9] else 0
            })
            
    df = pd.DataFrame(data)
    df.to_excel(filename, index=False)
    print(f"✅ Created {filename} ({len(df)} rows)")

print("Done! You can now run forecast_model.py")
