import folium

# Example coordinates
latitude, longitude = -4.5752, 71.9938

# Create a world map centered at the given coordinates
m = folium.Map(location=[latitude, longitude], zoom_start=4)

# Add a marker
folium.Marker(
    location=[latitude, longitude],
    popup=f"Lat: {latitude}, Lon: {longitude}",
    tooltip="Click for info"
).add_to(m)

# Save to HTML and open in browser
m.save("location_map.html")
print("✅ Map saved as location_map.html")
