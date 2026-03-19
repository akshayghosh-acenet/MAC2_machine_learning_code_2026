import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset

# from sklearn.model_selection import train_test_split
# from sklearn.metrics import mean_squared_error, r2_score
# from sklearn.pipeline import Pipeline
# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler,OneHotEncoder,OrdinalEncoder
# from sklearn.compose import ColumnTransformer

###############################################################################################################

def generate_data(n):
    # generate synthetic data with a non-linear relationship

    # numerical features
    sst = np.random.normal(loc=25, scale=8, size=n)  # Sea surface temperature
    nutrient_levels = np.random.gamma(shape=2, scale=1, size=n)  # Nutrients
    sunlight_hours = np.random.normal(loc=12, scale=2, size=n)  # Sunlight

    # clip to realistic ranges
    sst = np.clip(sst, 10, 40)
    sunlight_hours = np.clip(sunlight_hours, 6, 26)

    # Categorical features
    ocean_region = np.random.choice(['coastal', 'open_ocean', 'upwelling_zone'],
                                    size=n,
                                    p = [0.6,0.3,0.1])
    weather_condition = np.random.choice(['sunny', 'cloudy', 'stormy'],
                                         size=n,
                                         p = [0.7,0.2,0.1])

    # initialize phyto concentration and dominant species
    phyto_concentration = []
    dominant_species = []
    
    for i in range(n):
        base = (
            2.5 * sst[i] +
            30 * np.sin(0.3 * 1 * sst[i]) +
            20 * 10 * 6 * np.power((1/6**2) * nutrient_levels[i], 2) +
            (-3.5) * np.exp((1 / np.exp(3.5)) * sunlight_hours[i])
        )

        # add ocean region effect
        if ocean_region[i] == 'coastal':
            base += np.random.normal(loc=15, scale=3)  # mean 15, std dev 3
        elif ocean_region[i] == 'open_ocean':
            base += np.random.normal(loc=5, scale=2)
        elif ocean_region[i] == 'upwelling_zone':
            base += np.random.normal(loc=25, scale=4)

        # add weather condition effect
        if weather_condition[i] == 'sunny':
            base += np.random.normal(loc=10, scale=2) 
        elif weather_condition[i] == 'cloudy':
            base += np.random.normal(loc=0, scale=3) 
        elif weather_condition[i] == 'stormy':
            base += np.random.normal(loc=-10, scale=3) 

        # add noise and base offset
        base += np.random.normal(0, 3) + 50
        phyto_concentration.append(base)

        # classification target: dominant phytoplankton species
        # diatoms like cold water and high nutrients
        diatom_score = (30 - sst[i]) * 1.5 + (nutrient_levels[i] * 3) + np.random.normal(0, 5)
        
        # cyanobacteria like hot water and tolerate low nutrients
        cyano_score = (sst[i] - 20) * 2 - (nutrient_levels[i] * 2) + np.random.normal(0, 5)
        
        # dinoflagellates like warm water and moderate/high nutrients
        dino_score = (sst[i] - 15) * 1.2 + (nutrient_levels[i] * 2) + np.random.normal(0, 5)
        
        # Determine the winner for this sample
        scores = {'Diatom': diatom_score, 'Cyan': cyano_score, 'Dino': dino_score}
        dominant_species.append(max(scores, key=scores.get))

    # build DataFrame
    df = pd.DataFrame({
        'Sea_Surface_Temperature': sst,
        'Nutrient_Levels': nutrient_levels,
        'Sunlight_Hours': sunlight_hours,
        'Ocean_Region': ocean_region,
        'Weather_Condition': weather_condition,
        'Phytoplankton_Concentration': phyto_concentration,
        'Dominant_Species': dominant_species
    })

    return df

def induce_nans(df, percentage=3, columns=None):
    """
    Induces NaN values into a dataframe by a specified percentage.

    Parameters:
    - df: The dataframe where NaNs will be induced.
    - percentage: The percentage of NaN values to introduce (between 0 and 100).
    - columns: List of column names to target. If None, all columns will be considered.

    Returns:
    - DataFrame with NaNs induced at the specified percentage.
    """
    # Ensure the percentage is valid
    if not (0 <= percentage <= 100):
        raise ValueError("Percentage must be between 0 and 100.")

    # Default to all columns if no specific columns are provided
    if columns is None:
        columns = df.columns

    # Create a copy of the dataframe to avoid modifying the original
    df_copy = df.copy()

    # Loop through specified columns
    for col in columns:
        # Generate a boolean mask for where NaNs should go
        nan_mask = np.random.rand(len(df_copy)) < (percentage / 100)
        df_copy.loc[nan_mask, col] = np.nan

    return df_copy

def induce_outliers(df, percentage=1, columns=None):
    """
    Induces extreme outlier values (sensor malfunctions) into a dataframe.
    """
    if not (0 <= percentage <= 100):
        raise ValueError("Percentage must be between 0 and 100.")

    if columns is None:
        columns = df.select_dtypes(include=['number']).columns

    df_copy = df.copy()

    for col in columns:
        outlier_mask = np.random.rand(len(df_copy)) < (percentage / 100)
        
        # Simulate a broken sensor by multiplying the true value by an extreme 
        # positive or negative factor (e.g., reporting -125C or 250C)
        noise_factors = np.random.choice([-5, 5, 10], size=outlier_mask.sum())
        df_copy.loc[outlier_mask, col] = df_copy.loc[outlier_mask, col] * noise_factors

    return df_copy



###############################################################################################################

# MAIN

np.random.seed(1997)

num_samples = 10000
data = generate_data(num_samples)

data = induce_nans(data,5,columns = ['Sea_Surface_Temperature','Nutrient_Levels','Sunlight_Hours','Ocean_Region','Weather_Condition'])
data = induce_outliers(data, 0.5, columns=['Sea_Surface_Temperature', 'Nutrient_Levels', 'Sunlight_Hours'])

# data.to_csv("./ocean_data_mac2.csv")
data.to_csv('./classification_ocean_data.csv')