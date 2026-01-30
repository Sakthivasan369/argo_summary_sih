"""
COMPREHENSIVE GUIDE: Plotly & Folium for Ocean Data Visualization
================================================================

This guide explains how Plotly and Folium work, their strengths, and how to 
integrate them effectively for ocean data visualization.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium.plugins import HeatMap, TimestampedGeoJson, MarkerCluster
from datetime import datetime, timedelta
import json

# =====================================
# PART 1: HOW PLOTLY WORKS
# =====================================

class PlotlyExplainer:
    """
    Plotly Architecture:
    -------------------
    1. Two main interfaces:
       - plotly.express (px) → High-level, simple syntax
       - plotly.graph_objects (go) → Low-level, full control
    
    2. Interactive by default:
       - Hover, zoom, pan, select
       - Crossfilter-style interactions
       - Animation support
    
    3. Output formats:
       - HTML (self-contained)
       - JSON (for web apps)
       - Static images (PNG, PDF)
       - Dash web apps
    """
    
    @staticmethod
    def create_sample_ocean_data():
        """Generate sample ocean data for demonstration."""
        np.random.seed(42)
        dates = pd.date_range('2025-01-01', periods=365, freq='D')
        
        # Create buoy data
        buoys = ['A1', 'B1', 'C1', 'D1']
        locations = {
            'A1': {'lat': 10.5, 'lon': 72.3, 'region': 'Bay of Bengal'},
            'B1': {'lat': 11.2, 'lon': 73.1, 'region': 'Bay of Bengal'}, 
            'C1': {'lat': 15.8, 'lon': 68.2, 'region': 'Arabian Sea'},
            'D1': {'lat': 16.1, 'lon': 69.5, 'region': 'Arabian Sea'}
        }
        
        data = []
        for date in dates:
            for buoy in buoys:
                # Seasonal temperature variation
                day_of_year = date.timetuple().tm_yday
                base_temp = 26 + 3 * np.sin(2 * np.pi * day_of_year / 365)
                
                data.append({
                    'date': date,
                    'buoy_id': buoy,
                    'latitude': locations[buoy]['lat'],
                    'longitude': locations[buoy]['lon'],
                    'region': locations[buoy]['region'],
                    'temperature': base_temp + np.random.normal(0, 1),
                    'salinity': 34.5 + np.random.normal(0, 0.5),
                    'pressure': 1013 + np.random.normal(0, 5)
                })
        
        return pd.DataFrame(data)
    
    @staticmethod
    def demo_plotly_express():
        """Demonstrate Plotly Express - the quick way."""
        df = PlotlyExplainer.create_sample_ocean_data()
        
        print("🚀 PLOTLY EXPRESS EXAMPLES")
        print("="*40)
        
        # 1. Time series (trend analysis)
        fig_trend = px.line(
            df, 
            x='date', 
            y='temperature',
            color='buoy_id',
            title='Ocean Temperature Trends by Buoy',
            labels={'temperature': 'Temperature (°C)'}
        )
        fig_trend.show()
        
        # 2. Comparison bar chart
        monthly_avg = df.groupby([df['date'].dt.month, 'region'])['temperature'].mean().reset_index()
        monthly_avg['month'] = monthly_avg['date']
        
        fig_bar = px.bar(
            monthly_avg,
            x='month',
            y='temperature', 
            color='region',
            title='Monthly Temperature Comparison by Region',
            barmode='group'
        )
        fig_bar.show()
        
        # 3. Scatter plot (correlation)
        fig_scatter = px.scatter(
            df,
            x='temperature',
            y='salinity',
            color='region',
            hover_data=['buoy_id', 'date'],
            title='Temperature vs Salinity Correlation'
        )
        fig_scatter.show()
        
        # 4. Geographic scatter (buoy positions)
        buoy_summary = df.groupby(['buoy_id', 'latitude', 'longitude', 'region']).agg({
            'temperature': 'mean',
            'salinity': 'mean'
        }).reset_index()
        
        fig_map = px.scatter_mapbox(
            buoy_summary,
            lat='latitude',
            lon='longitude',
            color='temperature',
            size='salinity',
            hover_data=['buoy_id'],
            mapbox_style='open-street-map',
            title='Buoy Locations with Temperature Data',
            zoom=5
        )
        fig_map.show()
    
    @staticmethod
    def demo_plotly_graph_objects():
        """Demonstrate Plotly Graph Objects - full control."""
        df = PlotlyExplainer.create_sample_ocean_data()
        
        print("🔧 PLOTLY GRAPH OBJECTS EXAMPLES")
        print("="*40)
        
        # Advanced subplot example
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Temperature', 'Salinity', 'Pressure', '3D Scatter'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"type": "scene"}]]
        )
        
        # Temperature time series
        for buoy in df['buoy_id'].unique():
            buoy_data = df[df['buoy_id'] == buoy]
            fig.add_trace(
                go.Scatter(
                    x=buoy_data['date'],
                    y=buoy_data['temperature'],
                    name=f'Temp {buoy}',
                    line=dict(width=2)
                ),
                row=1, col=1
            )
        
        # Salinity box plot
        for region in df['region'].unique():
            region_data = df[df['region'] == region]
            fig.add_trace(
                go.Box(
                    y=region_data['salinity'],
                    name=region,
                    showlegend=False
                ),
                row=1, col=2
            )
        
        # Pressure heatmap (monthly vs buoy)
        pivot_data = df.pivot_table(
            values='pressure', 
            index=df['date'].dt.month, 
            columns='buoy_id', 
            aggfunc='mean'
        )
        
        fig.add_trace(
            go.Heatmap(
                z=pivot_data.values,
                x=pivot_data.columns,
                y=pivot_data.index,
                colorscale='Viridis',
                showlegend=False
            ),
            row=2, col=1
        )
        
        # 3D scatter
        fig.add_trace(
            go.Scatter3d(
                x=df['temperature'],
                y=df['salinity'],
                z=df['pressure'],
                mode='markers',
                marker=dict(
                    size=3,
                    color=df['temperature'],
                    colorscale='Plasma',
                    opacity=0.7
                ),
                showlegend=False
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            title='Multi-Parameter Ocean Data Dashboard'
        )
        
        fig.show()

# =====================================
# PART 2: HOW FOLIUM WORKS  
# =====================================

class FoliumExplainer:
    """
    Folium Architecture:
    -------------------
    1. Built on Leaflet.js (JavaScript mapping library)
    2. Renders to HTML with full interactivity
    3. Specializes in geospatial visualizations
    4. Supports multiple tile layers and plugins
    
    Key Features:
    - Markers, popups, tooltips
    - Heatmaps, choropleths
    - GeoJSON support
    - Custom tile layers
    """
    
    @staticmethod
    def demo_folium_basics():
        """Demonstrate basic Folium functionality."""
        print("🗺️  FOLIUM BASICS")
        print("="*40)
        
        # Create base map
        m = folium.Map(
            location=[12.0, 70.0],  # Center on Indian Ocean
            zoom_start=6,
            tiles='OpenStreetMap'
        )
        
        # Add different tile layers
        folium.TileLayer('Stamen Terrain').add_to(m)
        folium.TileLayer('Stamen Toner').add_to(m)
        folium.TileLayer('CartoDB positron').add_to(m)
        
        # Add layer control
        folium.LayerControl().add_to(m)
        
        return m
    
    @staticmethod
    def demo_folium_markers():
        """Demonstrate Folium markers and popups."""
        df = PlotlyExplainer.create_sample_ocean_data()
        
        # Get latest data for each buoy
        latest_data = df.groupby('buoy_id').tail(1)
        
        m = folium.Map(location=[12.0, 70.0], zoom_start=6)
        
        # Add markers for each buoy
        for _, row in latest_data.iterrows():
            # Create popup content
            popup_html = f"""
            <div style='width: 200px'>
                <h4>Buoy {row['buoy_id']}</h4>
                <p><b>Region:</b> {row['region']}</p>
                <p><b>Temperature:</b> {row['temperature']:.1f}°C</p>
                <p><b>Salinity:</b> {row['salinity']:.1f} PSU</p>
                <p><b>Pressure:</b> {row['pressure']:.1f} hPa</p>
                <p><b>Date:</b> {row['date'].strftime('%Y-%m-%d')}</p>
            </div>
            """
            
            # Color code by temperature
            color = 'red' if row['temperature'] > 27 else 'blue'
            
            folium.Marker(
                location=[row['latitude'], row['longitude']],
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=f"Buoy {row['buoy_id']} - {row['temperature']:.1f}°C",
                icon=folium.Icon(color=color, icon='tint')
            ).add_to(m)
        
        return m
    
    @staticmethod
    def demo_folium_heatmap():
        """Demonstrate Folium heatmap."""
        df = PlotlyExplainer.create_sample_ocean_data()
        
        # Create temperature heatmap data
        heatmap_data = []
        for _, row in df.iterrows():
            # Folium HeatMap expects [lat, lon, intensity]
            heatmap_data.append([
                row['latitude'],
                row['longitude'], 
                row['temperature']
            ])
        
        m = folium.Map(location=[12.0, 70.0], zoom_start=6)
        
        # Add heatmap
        HeatMap(
            heatmap_data,
            gradient={0.2: 'blue', 0.4: 'cyan', 0.6: 'lime', 0.8: 'yellow', 1.0: 'red'},
            min_opacity=0.2,
            max_zoom=18,
            radius=25
        ).add_to(m)
        
        return m

# =====================================
# PART 3: INTEGRATION STRATEGIES
# =====================================

class IntegratedVisualization:
    """
    How to combine Plotly and Folium effectively:
    
    Strategy 1: Sequential - Use both tools for different aspects
    Strategy 2: Embedded - Embed one in the other 
    Strategy 3: Dashboard - Side-by-side in web app (Streamlit/Dash)
    """
    
    def __init__(self):
        self.df = PlotlyExplainer.create_sample_ocean_data()
    
    def strategy_1_sequential(self):
        """Use Plotly for statistical analysis, Folium for geographic context."""
        print("📊 SEQUENTIAL STRATEGY")
        print("="*40)
        
        # Step 1: Plotly analysis
        fig = px.box(self.df, x='region', y='temperature', title='Temperature Distribution by Region')
        fig.show()
        
        # Step 2: Folium geographic context
        m = FoliumExplainer.demo_folium_markers()
        return m
    
    def create_dashboard_demo(self):
        """Create a comprehensive dashboard combining both tools."""
        print("🎯 GENERATING FULL DASHBOARD")
        
        # Generate key visualizations
        df = self.df
        
        # Time series
        fig1 = px.line(df, x='date', y='temperature', color='buoy_id', 
                      title='Temperature Trends')
        fig1.show()
        
        # Regional comparison
        fig2 = px.box(df, x='region', y='temperature', 
                     title='Temperature by Region')
        fig2.show()
        
        # Maps
        folium_map = FoliumExplainer.demo_folium_markers()
        folium_map.save('dashboard_map.html')
        
        heatmap = FoliumExplainer.demo_folium_heatmap()
        heatmap.save('dashboard_heatmap.html')
        
        return folium_map, heatmap

# =====================================
# QUERY PROCESSOR
# =====================================

class QueryProcessor:
    def __init__(self):
        self.viz = IntegratedVisualization()
    
    def process_query(self, query):
        """Process user query and generate appropriate visualization."""
        query = query.lower().strip()
        
        if 'temperature' in query and 'trend' in query:
            return self._temperature_trends()
        elif 'map' in query or 'location' in query:
            return self._create_map()
        elif 'heatmap' in query or 'heat map' in query:
            return self._create_heatmap()
        elif 'correlation' in query:
            return self._correlation_analysis()
        elif 'comparison' in query or 'compare' in query:
            return self._region_comparison()
        elif 'dashboard' in query or 'all' in query:
            return self._full_dashboard()
        else:
            return self._show_help()
    
    def _temperature_trends(self):
        df = self.viz.df
        fig = px.line(df, x='date', y='temperature', color='buoy_id', 
                     title='Temperature Trends by Buoy')
        fig.show()
        return "Temperature trends visualization generated."
    
    def _create_map(self):
        m = FoliumExplainer.demo_folium_markers()
        m.save('buoy_map.html')
        return "Interactive map saved as 'buoy_map.html'"
    
    def _create_heatmap(self):
        m = FoliumExplainer.demo_folium_heatmap()
        m.save('heatmap.html')
        return "Heatmap saved as 'heatmap.html'"
        
    def _correlation_analysis(self):
        df = self.viz.df
        fig = px.scatter(df, x='temperature', y='salinity', color='region',
                        title='Temperature vs Salinity Correlation')
        fig.show()
        return "Correlation analysis visualization generated."
    
    def _region_comparison(self):
        df = self.viz.df
        fig = px.box(df, x='region', y='temperature', 
                    title='Temperature Distribution by Region')
        fig.show()
        return "Region comparison visualization generated."
    
    def _full_dashboard(self):
        self.viz.create_dashboard_demo()
        return "Full dashboard generated with all visualizations."
    
    def _show_help(self):
        return """
Available queries:
- 'temperature trends' - Show temperature over time
- 'map' or 'location' - Create interactive map
- 'heatmap' - Create temperature heatmap
- 'correlation' - Show temperature vs salinity
- 'comparison' - Compare regions
- 'dashboard' - Generate all visualizations
"""

# =====================================
# MAIN EXECUTION
# =====================================

if __name__ == "__main__":
    processor = QueryProcessor()
    
    print("🌊 OCEAN DATA QUERY VISUALIZER")
    print("="*40)
    print("Enter your query (or 'help' for options, 'quit' to exit):")
    
    while True:
        query = input("\n> ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        elif query.lower() == 'help':
            print(processor._show_help())
        elif query:
            try:
                result = processor.process_query(query)
                print(f"✅ {result}")
            except Exception as e:
                print(f"❌ Error: {e}")
        else:
            print("Please enter a query or 'help' for options.")