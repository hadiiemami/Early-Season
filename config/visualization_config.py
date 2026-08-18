"""
Visualization configuration and style settings.
"""


class VisualizationConfig:
    """Configuration for visualization settings."""
    
    DPI = 300
    FONT_SIZE = 10
    FONT_FAMILY = 'sans-serif'
    
    COLORS_PRIMARY = '#4A90E2'
    
    COLORS_CROP = {
        'Maize': '#5AB4AC',
        'Onion': '#D4A574',
        'Potato': '#C76D7E',
        'Sugar Beet': '#8E7CC3',
        'Winter Cereals': '#7FB069'
    }
    
    COLORS_SPLITS = ['#A8DADC', '#457B9D', '#1D3557']
    
    FIGURE_SIZES = {
        'single': (10, 5),
        'double': (12, 8),
        'wide': (14, 6),
        'comparison': (13, 5)
    }