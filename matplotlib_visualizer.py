import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Example coordinates
latitude, longitude = -4.5752, 71.9938

# Create world map
fig = plt.figure(figsize=(10,5))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.stock_img()
ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax.add_feature(cfeature.COASTLINE)

# Plot the point
ax.plot(longitude, latitude, 'ro', markersize=8, transform=ccrs.PlateCarree())
plt.title(f"Location: {latitude}, {longitude}")
plt.show()
