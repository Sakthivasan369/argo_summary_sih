import re
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from enum import Enum
import json
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go
import folium
from folium.plugins import HeatMap

# Enhanced enums with more specific visualization types
class VizType(Enum):
    # Geographic visualizations
    HEATMAP_GEO = "geographic_heatmap"
    MARKER_MAP = "marker_map"
    CHOROPLETH = "choropleth"
    
    # Statistical visualizations  
    LINE_CHART = "line_chart"
    BAR_CHART = "bar_chart"
    HISTOGRAM = "histogram"
    BOX_PLOT = "box_plot"
    VIOLIN_PLOT = "violin_plot"
    
    # Relational visualizations
    SCATTER_PLOT = "scatter_plot"
    CORRELATION_MATRIX = "correlation_matrix"
    PAIR_PLOT = "pair_plot"
    
    # Temporal visualizations
    TIME_SERIES = "time_series"
    SEASONAL_DECOMPOSITION = "seasonal_decomposition"
    TREND_ANALYSIS = "trend_analysis"
    
    # Comparison visualizations
    COMPARISON_BAR = "comparison_bar"
    BEFORE_AFTER = "before_after"
    MULTI_REGION = "multi_region"

class Parameter(Enum):
    TEMPERATURE = "temperature"
    SALINITY = "salinity" 
    PRESSURE = "pressure"
    PH = "ph"
    DISSOLVED_OXYGEN = "dissolved_oxygen"
    TURBIDITY = "turbidity"
    CHLOROPHYLL = "chlorophyll"
    ALL_PARAMS = "all_parameters"

class SpatialScope(Enum):
    POINT = "point"           # Single buoy
    REGION = "region"         # Named region
    COORDINATES = "coordinates" # Lat/lon area
    GLOBAL = "global"         # All data
    COMPARISON = "comparison"  # Multiple locations

class TemporalScope(Enum):
    INSTANT = "instant"       # Single timestamp
    PERIOD = "period"         # Time range
    SEASONAL = "seasonal"     # Seasonal analysis
    ANNUAL = "annual"         # Yearly patterns
    COMPARISON = "comparison" # Time period comparison
    TREND = "trend"          # Long-term trends

@dataclass
class QueryIntent:
    # Core components
    parameter: Parameter
    viz_type: VizType
    spatial_scope: SpatialScope
    temporal_scope: TemporalScope
    
    # Specific details
    regions: List[str]
    time_periods: List[str]
    buoy_ids: List[str]
    coordinates: Optional[Tuple[float, float, float, float]]  # min_lat, min_lon, max_lat, max_lon
    
    # Analysis type
    analysis_type: str  # "distribution", "trend", "comparison", "correlation", "overview"
    
    # Confidence and alternatives
    confidence: float
    alternative_intents: List['QueryIntent']
    
    # Suggestions
    clarification_questions: List[str]
    visualization_suggestions: List[str]

class AdvancedOceanQueryModel:
    def __init__(self):
        self.patterns = self._initialize_enhanced_patterns()
        self.synonyms = self._initialize_synonyms()
        self.geographic_entities = self._initialize_geographic_entities()
        self.temporal_patterns = self._initialize_temporal_patterns()
        self.visualization_rules = self._initialize_visualization_rules()
        
    def _initialize_enhanced_patterns(self) -> Dict:
        """Enhanced pattern matching with more nuanced detection."""
        return {
            # Parameters with context-aware patterns
            'temperature': {
                'direct': [r'\btemp\w*\b', r'\bthermal\b', r'\bheat\b', r'\bsst\b'],
                'contextual': [r'\bwarm\w*\b', r'\bcool\w*\b', r'\bhot\b', r'\bcold\b'],
                'technical': [r'\bsea surface temperature\b', r'\bwater temperature\b', r'\bdegree\w*\s*c\b']
            },
            'salinity': {
                'direct': [r'\bsalin\w*\b', r'\bsalt\w*\b', r'\bpsu\b'],
                'contextual': [r'\bbrin\w*\b', r'\bsalty\b'],
                'technical': [r'\bpractical salinity\b', r'\bsalt content\b']
            },
            'pressure': {
                'direct': [r'\bpress\w*\b', r'\bbar\b', r'\bhpa\b', r'\bpascal\b'],
                'contextual': [r'\bdepth\b', r'\bdeep\w*\b', r'\bsurface\b'],
                'technical': [r'\batmospheric pressure\b', r'\bhydrostatic\b']
            },
            
            # Intent patterns
            'distribution': [
                r'\bdistribution\b', r'\bspread\b', r'\brange\b', r'\bvariation\b',
                r'\bhow\s+\w+\s+varies?\b', r'\bpattern\w*\b', r'\bhistogram\b'
            ],
            'trend': [
                r'\btrend\w*\b', r'\bover\s+time\b', r'\bchanges?\b', r'\bevolution\b',
                r'\bprogression\b', r'\bdevelopment\b', r'\btime\s+series\b',
                r'\bhow\s+\w+\s+chang\w+\b', r'\bincreas\w+\b', r'\bdecreas\w+\b'
            ],
            'comparison': [
                r'\bcompare\w*\b', r'\bvs?\b', r'\bversus\b', r'\bbetween\b',
                r'\bdifference\w*\b', r'\bcontrast\b', r'\bagainst\b'
            ],
            'correlation': [
                r'\bcorrelation\b', r'\brelationship\b', r'\bassociation\b',
                r'\bconnection\b', r'\blink\w*\b', r'\bvs\b', r'\bagainst\b'
            ],
            'geographic': [
                r'\bmap\b', r'\bspatial\b', r'\bgeographic\w*\b', r'\blocation\w*\b',
                r'\barea\b', r'\bregion\w*\b', r'\bwhere\b', r'\bheatmap\b'
            ]
        }
    
    def _initialize_synonyms(self) -> Dict:
        """Initialize synonym mappings for better query understanding."""
        return {
            'show': ['display', 'plot', 'visualize', 'chart', 'graph', 'draw'],
            'trend': ['evolution', 'progression', 'development', 'change', 'pattern'],
            'distribution': ['spread', 'range', 'variation', 'histogram', 'frequency'],
            'comparison': ['vs', 'versus', 'against', 'compared to', 'difference'],
            'correlation': ['relationship', 'association', 'connection', 'link'],
            'region': ['area', 'zone', 'location', 'place', 'waters'],
            'time': ['temporal', 'chronological', 'over time', 'through time']
        }
    
    def _initialize_geographic_entities(self) -> Dict:
        """Initialize geographic entity recognition."""
        return {
            'water_bodies': {
                'bay of bengal': {'lat_range': (8, 22), 'lon_range': (80, 95)},
                'arabian sea': {'lat_range': (8, 27), 'lon_range': (60, 78)},
                'indian ocean': {'lat_range': (-50, 30), 'lon_range': (20, 120)},
                'pacific ocean': {'lat_range': (-60, 60), 'lon_range': (120, -70)},
                'atlantic ocean': {'lat_range': (-70, 70), 'lon_range': (-80, 20)}
            },
            'buoy_patterns': [
                r'\bbuoy\s+([a-z]\d+|\w+\d+)\b',
                r'\bstation\s+([a-z]\d+|\w+\d+)\b',
                r'\b([a-z]\d+|\w+\d+)\s+buoy\b'
            ],
            'coordinate_patterns': [
                r'\b(\d+\.?\d*)[°]?\s*[ns]\s*,?\s*(\d+\.?\d*)[°]?\s*[ew]\b',
                r'\blat\w*\s*[:\s]\s*(\d+\.?\d*)\s*,?\s*lon\w*\s*[:\s]\s*(\d+\.?\d*)\b'
            ]
        }
    
    def _initialize_temporal_patterns(self) -> Dict:
        """Initialize temporal pattern recognition."""
        return {
            'absolute_dates': [
                r'\b(20\d{2})\b',  # Years
                r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+(20\d{2})\b',
                r'\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b'
            ],
            'relative_dates': [
                r'\blast\s+(week|month|year)\b',
                r'\bthis\s+(week|month|year)\b',
                r'\bpast\s+(\d+)\s+(days?|weeks?|months?|years?)\b'
            ],
            'periods': [
                r'\b(daily|weekly|monthly|yearly|annual)\b',
                r'\bfor\s+(\d+)\s+(days?|weeks?|months?|years?)\b',
                r'\bbetween\s+(\w+)\s+and\s+(\w+)\b'
            ],
            'seasons': [
                r'\b(spring|summer|autumn|fall|winter|monsoon)\b',
                r'\b(seasonal|season)\b'
            ]
        }
    
    def _initialize_visualization_rules(self) -> Dict:
        """Define rules for mapping queries to visualization types."""
        return {
            # Geographic visualizations
            VizType.HEATMAP_GEO: {
                'triggers': ['heatmap', 'heat map', 'spatial distribution', 'geographic pattern'],
                'requires': ['geographic_context'],
                'best_for': ['regional analysis', 'spatial patterns', 'density visualization']
            },
            VizType.MARKER_MAP: {
                'triggers': ['map', 'location', 'where', 'buoy', 'station'],
                'requires': ['coordinates_or_locations'],
                'best_for': ['point data', 'buoy networks', 'station data']
            },
            
            # Statistical visualizations
            VizType.HISTOGRAM: {
                'triggers': ['distribution', 'spread', 'range', 'frequency', 'histogram'],
                'requires': ['single_parameter'],
                'best_for': ['understanding data spread', 'identifying outliers']
            },
            VizType.BOX_PLOT: {
                'triggers': ['box plot', 'quartile', 'median', 'outlier', 'statistical'],
                'requires': ['categorical_grouping'],
                'best_for': ['comparing distributions', 'outlier detection']
            },
            
            # Temporal visualizations
            VizType.TIME_SERIES: {
                'triggers': ['trend', 'over time', 'time series', 'evolution', 'progression'],
                'requires': ['temporal_data'],
                'best_for': ['trend analysis', 'temporal patterns', 'forecasting']
            },
            
            # Comparison visualizations
            VizType.COMPARISON_BAR: {
                'triggers': ['compare', 'comparison', 'vs', 'versus', 'between'],
                'requires': ['multiple_groups'],
                'best_for': ['category comparison', 'before/after analysis']
            },
            
            # Relational visualizations
            VizType.SCATTER_PLOT: {
                'triggers': ['correlation', 'relationship', 'vs', 'against', 'scatter'],
                'requires': ['two_parameters'],
                'best_for': ['correlation analysis', 'relationship exploration']
            }
        }
    
    def preprocess_query(self, query: str) -> str:
        """Enhanced query preprocessing."""
        # Convert to lowercase
        query = query.lower().strip()
        
        # Expand contractions
        contractions = {
            "what's": "what is", "how's": "how is", "where's": "where is",
            "let's": "let us", "i'd": "i would", "we'd": "we would"
        }
        
        for contraction, expansion in contractions.items():
            query = query.replace(contraction, expansion)
        
        # Normalize synonyms
        for base_word, synonyms in self.synonyms.items():
            for synonym in synonyms:
                query = re.sub(rf'\b{synonym}\b', base_word, query)
        
        return query
    
    def extract_parameters(self, query: str) -> Tuple[List[Parameter], float]:
        """Extract ocean parameters with confidence scoring."""
        parameters = []
        scores = {}
        
        for param, patterns in self.patterns.items():
            if param in Parameter.__members__.lower():
                total_score = 0
                
                # Check different pattern types
                for pattern_type, pattern_list in patterns.items():
                    for pattern in pattern_list:
                        matches = len(re.findall(pattern, query))
                        # Weight patterns by type
                        weight = {'direct': 3, 'contextual': 2, 'technical': 4}.get(pattern_type, 1)
                        total_score += matches * weight
                
                if total_score > 0:
                    param_enum = Parameter[param.upper()]
                    parameters.append(param_enum)
                    scores[param_enum] = total_score
        
        # Handle "all parameters" requests
        if any(word in query for word in ['all', 'everything', 'complete', 'full']):
            parameters.append(Parameter.ALL_PARAMS)
            scores[Parameter.ALL_PARAMS] = 2
        
        # Calculate confidence
        if parameters:
            max_score = max(scores.values())
            confidence = min(max_score / 5.0, 1.0)  # Normalize to 0-1
            # Sort by score
            parameters.sort(key=lambda p: scores[p], reverse=True)
        else:
            # Default to temperature with low confidence
            parameters = [Parameter.TEMPERATURE]
            confidence = 0.1
        
        return parameters, confidence
    
    def extract_spatial_scope(self, query: str) -> Tuple[SpatialScope, List[str], List[str], Optional[Tuple]]:
        """Extract spatial information from query."""
        regions = []
        buoy_ids = []
        coordinates = None
        
        # Extract regions
        for region in self.geographic_entities['water_bodies']:
            if region in query:
                regions.append(region)
        
        # Extract buoy IDs
        for pattern in self.geographic_entities['buoy_patterns']:
            matches = re.findall(pattern, query)
            buoy_ids.extend(matches)
        
        # Extract coordinates
        for pattern in self.geographic_entities['coordinate_patterns']:
            match = re.search(pattern, query)
            if match:
                # This is simplified - in practice, you'd need more robust parsing
                coordinates = (float(match.group(1)), float(match.group(2)), 
                              float(match.group(1)), float(match.group(2)))
                break
        
        # Determine spatial scope
        if len(buoy_ids) == 1 and not regions:
            scope = SpatialScope.POINT
        elif len(buoy_ids) > 1 or len(regions) > 1:
            scope = SpatialScope.COMPARISON
        elif regions:
            scope = SpatialScope.REGION
        elif coordinates:
            scope = SpatialScope.COORDINATES
        else:
            scope = SpatialScope.GLOBAL
        
        return scope, regions, buoy_ids, coordinates
    
    def extract_temporal_scope(self, query: str) -> Tuple[TemporalScope, List[str]]:
        """Extract temporal information from query."""
        time_periods = []
        
        # Extract years
        years = re.findall(r'\b(20\d{2})\b', query)
        time_periods.extend([f"year_{year}" for year in years])
        
        # Extract months
        months = re.findall(r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\b', query)
        time_periods.extend([f"month_{month}" for month in months])
        
        # Extract relative periods
        relative_patterns = [
            (r'\blast\s+(week|month|year)\b', 'last_{}'),
            (r'\bthis\s+(week|month|year)\b', 'this_{}'),
            (r'\bpast\s+(\d+)\s+(days?|weeks?|months?|years?)\b', 'past_{}_{}')
        ]
        
        for pattern, template in relative_patterns:
            matches = re.findall(pattern, query)
            for match in matches:
                if isinstance(match, tuple):
                    period = template.format(*match)
                else:
                    period = template.format(match)
                time_periods.append(period)
        
        # Determine temporal scope
        if len(time_periods) > 1:
            scope = TemporalScope.COMPARISON
        elif any(word in query for word in ['trend', 'over time', 'evolution']):
            scope = TemporalScope.TREND
        elif any(word in query for word in ['season', 'seasonal', 'annual']):
            scope = TemporalScope.SEASONAL
        elif time_periods:
            scope = TemporalScope.PERIOD
        else:
            scope = TemporalScope.INSTANT
        
        return scope, time_periods
    
    def determine_visualization_type(self, query: str, parameters: List[Parameter], 
                                   spatial_scope: SpatialScope, temporal_scope: TemporalScope) -> Tuple[VizType, float]:
        """Determine the best visualization type using enhanced logic."""
        
        scores = Counter()
        
        # Check explicit visualization mentions
        for viz_type, rules in self.visualization_rules.items():
            for trigger in rules['triggers']:
                if trigger in query:
                    scores[viz_type] += 3
        
        # Apply context-based scoring
        
        # Geographic context
        if spatial_scope in [SpatialScope.REGION, SpatialScope.COORDINATES]:
            if any(word in query for word in ['heatmap', 'heat map', 'distribution']):
                scores[VizType.HEATMAP_GEO] += 4
            else:
                scores[VizType.MARKER_MAP] += 2
        
        # Temporal context
        if temporal_scope == TemporalScope.TREND:
            scores[VizType.TIME_SERIES] += 4
        elif temporal_scope == TemporalScope.COMPARISON:
            scores[VizType.COMPARISON_BAR] += 3
        
        # Parameter context
        if len(parameters) == 2 and Parameter.ALL_PARAMS not in parameters:
            scores[VizType.SCATTER_PLOT] += 3
        elif len(parameters) == 1:
            if any(word in query for word in ['distribution', 'spread', 'range']):
                scores[VizType.HISTOGRAM] += 3
        
        # Analysis type context
        if any(word in query for word in ['compare', 'comparison', 'vs', 'versus']):
            scores[VizType.COMPARISON_BAR] += 2
        
        if any(word in query for word in ['correlation', 'relationship', 'association']):
            scores[VizType.SCATTER_PLOT] += 3
        
        # Determine best visualization
        if scores:
            best_viz = scores.most_common(1)[0][0]
            confidence = min(scores[best_viz] / 5.0, 1.0)
        else:
            # Default based on context
            if spatial_scope != SpatialScope.GLOBAL:
                best_viz = VizType.MARKER_MAP
            elif temporal_scope == TemporalScope.TREND:
                best_viz = VizType.TIME_SERIES
            else:
                best_viz = VizType.HISTOGRAM
            confidence = 0.2