"""
Data exporter for R visualization.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List
from datetime import datetime

from config.paths import DATA_EXPORTS, METADATA_EXPORTS
from config.model_config import DataConfig


class DataExporter:
    """
    Export processed data and results to CSV format for R visualization.
    
    This class handles all data exports needed for creating publication-quality
    figures in R. Each export method creates structured CSV files with proper
    metadata and documentation.
    """
    
    def __init__(self):
        self.exploration_dir = DATA_EXPORTS / "exploration"
        self.training_dir = DATA_EXPORTS / "training"
        self.evaluation_dir = DATA_EXPORTS / "evaluation"
        self.metadata_dir = METADATA_EXPORTS
        
        self._setup_directories()
        self.manifest = {
            "export_timestamp": datetime.now().isoformat(),
            "exports": {}
        }
    
    def _setup_directories(self):
        """Create export directory structure."""
        for directory in [self.exploration_dir, self.training_dir, 
                         self.evaluation_dir, self.metadata_dir]:
            directory.mkdir(parents=True, exist_ok=True)
    
    def _register_export(self, name: str, path: Path, description: str):
        """Register export in manifest."""
        self.manifest["exports"][name] = {
            "path": str(path),
            "description": description,
            "timestamp": datetime.now().isoformat()
        }
    
    def save_manifest(self):
        """Save export manifest to JSON."""
        manifest_path = self.metadata_dir / "export_manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(self.manifest, f, indent=2)
        print(f"Manifest saved: {manifest_path}")
    
    def export_class_distribution(self, datasets: Dict[int, pd.DataFrame]) -> Path:
        """
        Export yearly class distribution data.
        
        Parameters
        ----------
        datasets : dict
            Dictionary mapping years to dataframes
        
        Returns
        -------
        Path
            Path to exported file
        """
        records = []
        
        for year, df in datasets.items():
            distribution = df['crop'].value_counts()
            total = len(df)
            
            for crop_id in range(5):
                count = distribution.get(crop_id, 0)
                records.append({
                    'year': year,
                    'crop_id': crop_id,
                    'crop_name': DataConfig.CROP_MAPPING[crop_id],
                    'count': count,
                    'percentage': (count / total) * 100,
                    'total_samples': total
                })
        
        export_df = pd.DataFrame(records)
        output_path = self.exploration_dir / "class_distribution.csv"
        export_df.to_csv(output_path, index=False)
        
        self._register_export("class_distribution", output_path,
                            "Yearly distribution of crop classes")
        
        return output_path
    
    def export_ndvi_temporal(self, data: pd.DataFrame) -> Path:
        """
        Export NDVI temporal progression data.
        
        Parameters
        ----------
        data : pd.DataFrame
            Combined dataset with all years
        
        Returns
        -------
        Path
            Path to exported file
        """
        records = []
        
        for crop_id in range(5):
            crop_data = data[data['crop'] == crop_id]
            
            for week_num in range(1, 5):
                week_col = f'W{week_num}_NDVI'
                records.append({
                    'crop_id': crop_id,
                    'crop_name': DataConfig.CROP_MAPPING[crop_id],
                    'week': week_num,
                    'week_label': f'W{week_num}',
                    'ndvi_mean': crop_data[week_col].mean(),
                    'ndvi_std': crop_data[week_col].std(),
                    'ndvi_median': crop_data[week_col].median(),
                    'ndvi_q25': crop_data[week_col].quantile(0.25),
                    'ndvi_q75': crop_data[week_col].quantile(0.75),
                    'sample_count': len(crop_data)
                })
        
        export_df = pd.DataFrame(records)
        output_path = self.exploration_dir / "ndvi_temporal.csv"
        export_df.to_csv(output_path, index=False)
        
        self._register_export("ndvi_temporal", output_path,
                            "NDVI temporal progression by crop type")
        
        return output_path
    
    def export_vegetation_indices(self, data: pd.DataFrame) -> Path:
        """
        Export vegetation indices distribution for Week 4.
        
        Parameters
        ----------
        data : pd.DataFrame
            Combined dataset
        
        Returns
        -------
        Path
            Path to exported file
        """
        indices = ['NDVI', 'NDMI', 'NDWI', 'SAVI', 'BSI']
        records = []
        
        for crop_id in range(5):
            crop_data = data[data['crop'] == crop_id]
            
            for index in indices:
                col = f'W4_{index}'
                values = crop_data[col].dropna()
                
                records.append({
                    'crop_id': crop_id,
                    'crop_name': DataConfig.CROP_MAPPING[crop_id],
                    'index': index,
                    'mean': values.mean(),
                    'std': values.std(),
                    'median': values.median(),
                    'q25': values.quantile(0.25),
                    'q75': values.quantile(0.75),
                    'min': values.min(),
                    'max': values.max()
                })
        
        export_df = pd.DataFrame(records)
        output_path = self.exploration_dir / "vegetation_indices_w4.csv"
        export_df.to_csv(output_path, index=False)
        
        self._register_export("vegetation_indices", output_path,
                            "Vegetation indices distribution at Week 4")
        
        return output_path
    
    def export_spectral_signatures(self, data: pd.DataFrame) -> Path:
        """
        Export mean spectral signatures for each crop type.
        
        Parameters
        ----------
        data : pd.DataFrame
            Combined dataset
        
        Returns
        -------
        Path
            Path to exported file
        """
        records = []
        
        for week_num in range(1, 5):
            for crop_id in range(5):
                crop_data = data[data['crop'] == crop_id]
                
                for band in DataConfig.SPECTRAL_BANDS:
                    col = f'W{week_num}_{band}'
                    records.append({
                        'week': week_num,
                        'week_label': f'W{week_num}',
                        'crop_id': crop_id,
                        'crop_name': DataConfig.CROP_MAPPING[crop_id],
                        'band': band,
                        'reflectance_mean': crop_data[col].mean(),
                        'reflectance_std': crop_data[col].std()
                    })
        
        export_df = pd.DataFrame(records)
        output_path = self.exploration_dir / "spectral_signatures.csv"
        export_df.to_csv(output_path, index=False)
        
        self._register_export("spectral_signatures", output_path,
                            "Mean spectral signatures by crop type and week")
        
        return output_path
    
    def export_split_distribution(self, train_data: pd.DataFrame,
                                 val_data: pd.DataFrame,
                                 test_data: pd.DataFrame) -> Path:
        """
        Export class distribution across train/val/test splits.
        
        Parameters
        ----------
        train_data : pd.DataFrame
            Training split
        val_data : pd.DataFrame
            Validation split
        test_data : pd.DataFrame
            Test split
        
        Returns
        -------
        Path
            Path to exported file
        """
        records = []
        
        for crop_id in range(5):
            train_count = (train_data['crop'] == crop_id).sum()
            val_count = (val_data['crop'] == crop_id).sum()
            test_count = (test_data['crop'] == crop_id).sum()
            
            records.append({
                'crop_id': crop_id,
                'crop_name': DataConfig.CROP_MAPPING[crop_id],
                'train_count': train_count,
                'train_percentage': train_count / len(train_data) * 100,
                'val_count': val_count,
                'val_percentage': val_count / len(val_data) * 100,
                'test_count': test_count,
                'test_percentage': test_count / len(test_data) * 100
            })
        
        export_df = pd.DataFrame(records)
        output_path = self.exploration_dir / "split_distribution.csv"
        export_df.to_csv(output_path, index=False)
        
        self._register_export("split_distribution", output_path,
                            "Class distribution across data splits")
        
        return output_path
    
    def export_correlation_matrix(self, data: pd.DataFrame, week: str = 'W1') -> Path:
        """
        Export feature correlation matrix for a specific week.
        
        Parameters
        ----------
        data : pd.DataFrame
            Combined dataset
        week : str
            Which week to analyze
        
        Returns
        -------
        Path
            Path to exported file
        """
        week_features = [col for col in data.columns 
                        if col.startswith(f'{week}_') and col != f'{week}_BSI']
        
        correlation_matrix = data[week_features].corr()
        
        output_path = self.exploration_dir / f"correlation_matrix_{week}.csv"
        correlation_matrix.to_csv(output_path)
        
        self._register_export(f"correlation_matrix_{week}", output_path,
                            f"Feature correlation matrix for {week}")
        
        return output_path