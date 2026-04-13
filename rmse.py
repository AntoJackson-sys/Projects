import matplotlib.pyplot as plt

variables = ['APCP', 'LAND', 'PRMSL', 'TMP', 'UGRD', 'VGRD', 'RH']
rmse_values = [0.1856, 0.0218, 174.5705, 5.9507, 0.5182, 0.9180, 7.7621]

plt.figure(figsize=(10,6))
plt.bar(variables, rmse_values)

plt.yscale('log')  # Important line

plt.xlabel("Meteorological Variables")
plt.ylabel("RMSE (Log Scale)")
plt.title("RMSE Comparison of Meteorological Variables (Log Scale)")
plt.grid(axis='y')

plt.tight_layout()
plt.show()