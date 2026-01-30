#!/usr/bin/env python3
"""
Argo Float Oceanographic Data Processor

This script processes 2000+ Argo float CSV files and creates three separate
consolidated CSV files for temperature, salinity, and pressure data.

Author: Generated for Argo float data processing
Date: 2025
"""

import os
import csv
import glob
import sys
from pathlib import Path
import argparse
from typing import Dict, List, Optional, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ArgoDataProcessor:
    """Main class for processing Argo float CSV files."""
    
    def __init__(self, input_folder: str):
        """
        Initialize the processor with input folder path.
        
        Args:
            input_folder (str): Path to folder containing CSV files
        """
        self.input_folder = Path(input_folder)
        self.output_folder = self.input_folder
        
        # Define output file configurations
        self.output_configs = {
            'temperature': {
                'filename': 'temperature_data.csv',
                'measurement_col': 'temp',
                'qc_col': 'temp_qc'
                '',
                'output_col': 'temperature'
            },
            'salinity': {
                'filename': 'salinity_data.csv',
                'measurement_col': 'psal',
                'qc_col': 'psal_qc',
                'output_col': 'salinity'
            },
            'pressure': {
                'filename': 'pressure_data.csv',
                'measurement_col': 'pres',
                'qc_col': 'pres_qc',
                'output_col': 'pressure'
            }
        }
        
        # Common output columns
        self.common_columns = ['buoy_id', 'latitude', 'longitude', 'date_time', 'cycle_number']
        
        # Statistics tracking
        self.stats = {
            'temperature': {'processed': 0, 'extracted': 0, 'errors': 0},
            'salinity': {'processed': 0, 'extracted': 0, 'errors': 0},
            'pressure': {'processed': 0, 'extracted': 0, 'errors': 0}
        }
    
    def validate_coordinates(self, lat: str, lon: str) -> bool:
        """
        Validate latitude and longitude values.
        
        Args:
            lat (str): Latitude value
            lon (str): Longitude value
            
        Returns:
            bool: True if coordinates are valid, False otherwise
        """
        try:
            lat_val = float(lat)
            lon_val = float(lon)
            return (-90 <= lat_val <= 90) and (-180 <= lon_val <= 180)
        except (ValueError, TypeError):
            return False
    
    def validate_measurement(self, value: str) -> bool:
        """
        Validate measurement value (not empty, not NaN, is numeric).
        
        Args:
            value (str): Measurement value to validate
            
        Returns:
            bool: True if value is valid, False otherwise
        """
        if not value or value.strip() == '' or value.lower() in ['nan', 'null', 'none']:
            return False
        try:
            float(value)
            return True
        except (ValueError, TypeError):
            return False
    
    def validate_quality_control(self, qc_value: str) -> bool:
        """
        Check if quality control flag indicates good data (value = 1).
        
        Args:
            qc_value (str): Quality control flag value
            
        Returns:
            bool: True if QC flag = 1, False otherwise
        """
        try:
            return int(float(qc_value)) == 1
        except (ValueError, TypeError):
            return False
    
    def extract_surface_data(self, csv_file: Path, data_type: str) -> Optional[Dict]:
        """
        Extract surface level data (first row) from a single CSV file.
        
        Args:
            csv_file (Path): Path to CSV file
            data_type (str): Type of data ('temperature', 'salinity', 'pressure')
            
        Returns:
            Optional[Dict]: Extracted data dictionary or None if extraction fails
        """
        config = self.output_configs[data_type]
        
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                
                # Get the first row (surface level, depth ≈ 0)
                first_row = next(reader, None)
                if not first_row:
                    logger.warning(f"Empty file: {csv_file.name}")
                    return None
                
                # Extract required fields
                buoy_id = first_row.get('platform_number', '').strip()
                latitude = first_row.get('latitude', '').strip()
                longitude = first_row.get('longitude', '').strip()
                date_time = first_row.get('juld', '').strip()
                cycle_number = first_row.get('cycle_number', '').strip()
                measurement = first_row.get(config['measurement_col'], '').strip()
                qc_flag = first_row.get(config['qc_col'], '').strip()
                
                # Validate required fields
                if not buoy_id:
                    logger.warning(f"Missing buoy_id in {csv_file.name}")
                    return None
                
                if not self.validate_coordinates(latitude, longitude):
                    logger.warning(f"Invalid coordinates in {csv_file.name}")
                    return None
                
                if not self.validate_measurement(measurement):
                    logger.warning(f"Invalid {config['measurement_col']} value in {csv_file.name}")
                    return None
                
                if not self.validate_quality_control(qc_flag):
                    logger.warning(f"Poor quality data ({config['qc_col']}≠1) in {csv_file.name}")
                    return None
                
                # Return validated data
                return {
                    'buoy_id': buoy_id,
                    'latitude': latitude,
                    'longitude': longitude,
                    'date_time': date_time,
                    'cycle_number': cycle_number,
                    config['output_col']: measurement
                }
                
        except Exception as e:
            logger.error(f"Error processing {csv_file.name}: {str(e)}")
            return None
    
    def process_files_for_data_type(self, data_type: str) -> None:
        """
        Process all CSV files and create consolidated file for specific data type.
        
        Args:
            data_type (str): Type of data to process ('temperature', 'salinity', 'pressure')
        """
        config = self.output_configs[data_type]
        output_file = self.output_folder / config['filename']
        
        logger.info(f"Processing {data_type} data...")
        
        # Get all CSV files
        csv_files = list(self.input_folder.glob('*.csv'))
        total_files = len(csv_files)
        
        if total_files == 0:
            logger.warning(f"No CSV files found in {self.input_folder}")
            return
        
        logger.info(f"Found {total_files} CSV files to process")
        
        # Prepare output columns
        output_columns = self.common_columns + [config['output_col']]
        
        extracted_data = []
        processed_count = 0
        error_count = 0
        
        # Process each file
        for i, csv_file in enumerate(csv_files, 1):
            if i % 100 == 0 or i == total_files:
                logger.info(f"Processing {data_type}: {i}/{total_files} files ({i/total_files*100:.1f}%)")
            
            processed_count += 1
            
            # Extract surface data
            surface_data = self.extract_surface_data(csv_file, data_type)
            
            if surface_data:
                extracted_data.append(surface_data)
            else:
                error_count += 1
        
        # Write consolidated CSV file
        try:
            with open(output_file, 'w', newline='', encoding='utf-8') as f:
                if extracted_data:
                    writer = csv.DictWriter(f, fieldnames=output_columns)
                    writer.writeheader()
                    writer.writerows(extracted_data)
                else:
                    # Create empty file with headers
                    writer = csv.DictWriter(f, fieldnames=output_columns)
                    writer.writeheader()
            
            logger.info(f"Created {output_file.name} with {len(extracted_data)} records")
            
        except Exception as e:
            logger.error(f"Error writing {output_file.name}: {str(e)}")
            error_count += 1
        
        # Update statistics
        self.stats[data_type] = {
            'processed': processed_count,
            'extracted': len(extracted_data),
            'errors': error_count
        }
    
    def process_all_data_types(self) -> None:
        """Process all three data types and create consolidated CSV files."""
        
        logger.info(f"Starting processing of Argo float data in: {self.input_folder}")
        logger.info("="*60)
        
        # Process each data type
        for data_type in ['temperature', 'salinity', 'pressure']:
            self.process_files_for_data_type(data_type)
            logger.info("-"*40)
        
        # Display summary statistics
        self.display_summary()
    
    def display_summary(self) -> None:
        """Display comprehensive summary statistics."""
        
        logger.info("PROCESSING COMPLETE - SUMMARY STATISTICS")
        logger.info("="*60)
        
        for data_type in ['temperature', 'salinity', 'pressure']:
            config = self.output_configs[data_type]
            stats = self.stats[data_type]
            output_file = self.output_folder / config['filename']
            
            logger.info(f"\n{data_type.upper()} DATA:")
            logger.info(f"  Files processed: {stats['processed']}")
            logger.info(f"  Records extracted: {stats['extracted']}")
            logger.info(f"  Errors encountered: {stats['errors']}")
            logger.info(f"  Success rate: {(stats['extracted']/max(stats['processed'],1))*100:.1f}%")
            
            # File size information
            if output_file.exists():
                file_size = output_file.stat().st_size
                if file_size > 1024*1024:
                    size_str = f"{file_size/(1024*1024):.1f} MB"
                elif file_size > 1024:
                    size_str = f"{file_size/1024:.1f} KB"
                else:
                    size_str = f"{file_size} bytes"
                
                logger.info(f"  Output file: {output_file.name}")
                logger.info(f"  File size: {size_str}")
            else:
                logger.warning(f"  Output file {output_file.name} was not created")
        
        # Overall statistics
        total_processed = sum(stats['processed'] for stats in self.stats.values())
        total_extracted = sum(stats['extracted'] for stats in self.stats.values())
        total_errors = sum(stats['errors'] for stats in self.stats.values())
        
        logger.info(f"\nOVERALL STATISTICS:")
        logger.info(f"  Total file operations: {total_processed}")
        logger.info(f"  Total records extracted: {total_extracted}")
        logger.info(f"  Total errors: {total_errors}")
        logger.info(f"  Overall success rate: {(total_extracted/max(total_processed,1))*100:.1f}%")
        logger.info("="*60)


def main():
    """Main function with command line argument parsing."""
    
    parser = argparse.ArgumentParser(
        description="Process Argo float oceanographic CSV files and create consolidated datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python argo_processor.py /path/to/argo/data
  python argo_processor.py "C:\\Data\\Argo\\CSV_Files"
  python argo_processor.py ./argo_data

Output files created:
  - temperature_data.csv
  - salinity_data.csv  
  - pressure_data.csv
        """
    )
    
    parser.add_argument(
        'input_folder',
        help='Path to folder containing Argo float CSV files'
    )
    
    args = parser.parse_args()
    
    # Validate input folder
    input_path = Path(args.input_folder)
    if not input_path.exists():
        logger.error(f"Input folder does not exist: {input_path}")
        sys.exit(1)
    
    if not input_path.is_dir():
        logger.error(f"Input path is not a directory: {input_path}")
        sys.exit(1)
    
    # Create processor and run
    try:
        processor = ArgoDataProcessor(input_path)
        processor.process_all_data_types()
        
    except KeyboardInterrupt:
        logger.info("\nProcessing interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
