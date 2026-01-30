import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import json
from openai import OpenAI
import os
from dataclasses import dataclass
from datetime import datetime
import time

# Configuration
@dataclass
class Config:
    """Configuration for the summary generation process"""
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    model: str = "gpt-3.5-turbo"  # or "gpt-4" for better quality
    temperature: float = 0.7  # Adds creativity to summaries
    max_tokens: int = 200
    rate_limit_delay: float = 0.5  # Delay between API calls to avoid rate limits

class OceanographicSummaryGenerator:
    """Generate diverse summaries for oceanographic buoy data"""
    
    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(api_key=config.openai_api_key)
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load CSV data and clean it"""
        df = pd.read_csv(filepath)
        # Clean column names (remove asterisks if present)
        df.columns = df.columns.str.replace('*', '')
        return df
    
    def compute_profile_statistics(self, row_data: pd.Series) -> Dict:
        """Compute statistics for a single buoy's measurements"""
        stats = {
            'temp_range': (row_data['temperature'].min(), row_data['temperature'].max()),
            'temp_mean': row_data['temperature'].mean(),
            'temp_std': row_data['temperature'].std(),
            'salinity_range': (row_data['salinity'].min(), row_data['salinity'].max()),
            'salinity_mean': row_data['salinity'].mean(),
            'pressure_range': (row_data['pressure'].min(), row_data['pressure'].max()),
            'has_thermocline': False,
            'thermocline_depth': None
        }
        
        # Detect thermocline (simplified: looking for max temperature gradient)
        if len(row_data) > 3:
            temp_gradient = np.diff(row_data['temperature'].values)
            if len(temp_gradient) > 0:
                max_gradient_idx = np.argmax(np.abs(temp_gradient))
                if abs(temp_gradient[max_gradient_idx]) > 0.5:  # Threshold for significant change
                    stats['has_thermocline'] = True
                    stats['thermocline_depth'] = row_data['pressure'].iloc[max_gradient_idx]
        
        return stats
    
    def get_ocean_region(self, lat: float, lon: float) -> str:
        """Determine ocean region based on coordinates"""
        if lat < -60:
            return "Antarctic Ocean"
        elif lat < -40:
            return "Southern Ocean"
        elif lat > 60:
            return "Arctic Ocean"
        elif -30 <= lat <= 30 and 30 <= lon <= 100:
            return "Indian Ocean"
        elif -30 <= lat <= 30 and -70 <= lon <= -30:
            return "Atlantic Ocean"
        elif -30 <= lat <= 30 and 100 <= lon <= 180:
            return "Pacific Ocean"
        else:
            return "Open Ocean"
    
    def create_llm_prompt(self, buoy_data: pd.DataFrame, summary_type: str) -> str:
        """Create specific prompts for different summary types"""
        
        # Get basic information
        buoy_id = buoy_data['buoy_id'].iloc[0]
        lat = buoy_data['latitude'].iloc[0]
        lon = buoy_data['longitude'].iloc[0]
        region = self.get_ocean_region(lat, lon)
        
        # Compute statistics
        stats = self.compute_profile_statistics(buoy_data)
        
        base_context = f"""
        Buoy ID: {buoy_id}
        Location: {lat:.2f}°, {lon:.2f}° ({region})
        Temperature range: {stats['temp_range'][0]:.2f}°C to {stats['temp_range'][1]:.2f}°C
        Mean temperature: {stats['temp_mean']:.2f}°C
        Salinity range: {stats['salinity_range'][0]:.2f} to {stats['salinity_range'][1]:.2f} PSU
        Mean salinity: {stats['salinity_mean']:.2f} PSU
        Pressure range: {stats['pressure_range'][0]:.1f} to {stats['pressure_range'][1]:.1f} dbar
        Number of measurements: {len(buoy_data)}
        """
        
        prompts = {
            "basic": f"""
            {base_context}
            
            Generate a concise, factual summary (2-3 sentences) describing the basic measurements from this oceanographic buoy.
            Focus on: location, temperature range, salinity values, and depth coverage.
            Keep it straightforward and informative.
            """,
            
            "vertical_structure": f"""
            {base_context}
            Has thermocline: {stats['has_thermocline']}
            {f"Thermocline depth: ~{stats['thermocline_depth']:.1f} dbar" if stats['thermocline_depth'] else ""}
            
            Generate a summary (2-3 sentences) focusing on the vertical structure of the water column.
            Describe: temperature gradients, stratification, thermocline presence, and how properties change with depth.
            Use oceanographic terminology appropriately.
            """,
            
            "regional_comparison": f"""
            {base_context}
            
            Generate a comparative summary (2-3 sentences) that places these measurements in regional context.
            Compare the observed values to typical {region} conditions.
            Mention if values are typical, unusual, or indicative of specific water masses.
            Reference known oceanographic features of the {region}.
            """,
            
            "anomaly_detection": f"""
            {base_context}
            Temperature std dev: {stats['temp_std']:.2f}°C
            
            Generate a summary (2-3 sentences) highlighting any extreme or unusual values in this profile.
            Focus on: outliers, unusual patterns, notable features, or conditions that stand out.
            If no clear anomalies, describe what makes this profile interesting or unique.
            """,
            
            "seasonal_environmental": f"""
            {base_context}
            
            Generate a summary (2-3 sentences) discussing potential seasonal or environmental implications.
            Consider: water mass characteristics, possible seasonal signals, ecological relevance.
            Relate measurements to broader oceanographic or climate patterns.
            """
        }
        
        return prompts.get(summary_type, prompts["basic"])
    
    def generate_summary(self, prompt: str) -> str:
        """Call LLM to generate summary"""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": "You are an oceanographer creating concise, informative summaries of buoy data for a searchable database."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error generating summary: {e}")
            return "Summary generation failed."
    
    def process_buoy(self, buoy_data: pd.DataFrame) -> List[Dict]:
        """Generate all summary types for a single buoy"""
        buoy_id = buoy_data['buoy_id'].iloc[0]
        lat = buoy_data['latitude'].iloc[0]
        lon = buoy_data['longitude'].iloc[0]
        region = self.get_ocean_region(lat, lon)
        
        summary_types = ["basic", "vertical_structure", "regional_comparison", 
                        "anomaly_detection", "seasonal_environmental"]
        
        summaries = []
        
        for summary_type in summary_types:
            prompt = self.create_llm_prompt(buoy_data, summary_type)
            summary_text = self.generate_summary(prompt)
            
            summaries.append({
                'buoy_id': buoy_id,
                'latitude': lat,
                'longitude': lon,
                'region': region,
                'summary_type': summary_type,
                'summary_text': summary_text,
                'generated_at': datetime.now().isoformat(),
                'num_measurements': len(buoy_data)
            })
            
            # Rate limiting
            time.sleep(self.config.rate_limit_delay)
        
        return summaries
    
    def process_all_buoys(self, df: pd.DataFrame, output_csv: str = "buoy_summaries.csv"):
        """Process all buoys and save summaries to CSV"""
        all_summaries = []
        
        # Group by buoy_id to process each buoy's full profile
        buoy_groups = df.groupby('buoy_id')
        total_buoys = len(buoy_groups)
        
        print(f"Processing {total_buoys} buoys...")
        
        for i, (buoy_id, buoy_data) in enumerate(buoy_groups, 1):
            print(f"Processing buoy {i}/{total_buoys}: {buoy_id}")
            
            try:
                buoy_summaries = self.process_buoy(buoy_data)
                all_summaries.extend(buoy_summaries)
            except Exception as e:
                print(f"Error processing buoy {buoy_id}: {e}")
                continue
            
            # Save intermediate results every 10 buoys
            if i % 10 == 0:
                self.save_summaries(all_summaries, output_csv)
                print(f"Saved intermediate results ({i} buoys processed)")
        
        # Final save
        self.save_summaries(all_summaries, output_csv)
        print(f"Completed! Generated {len(all_summaries)} summaries for {total_buoys} buoys")
        print(f"Summaries saved to: {output_csv}")
        
        return pd.DataFrame(all_summaries)
    
    def save_summaries(self, summaries: List[Dict], output_csv: str):
        """Save summaries to CSV file"""
        df_summaries = pd.DataFrame(summaries)
        df_summaries.to_csv(output_csv, index=False)
    
    def create_vector_db_format(self, summaries_df: pd.DataFrame, output_json: str = "vector_db_entries.json"):
        """Convert summaries to vector database format"""
        vector_entries = []
        
        for _, row in summaries_df.iterrows():
            entry = {
                "id": f"{row['buoy_id']}_{row['summary_type']}",
                "document": row['summary_text'],
                "metadata": {
                    "buoy_id": row['buoy_id'],
                    "latitude": row['latitude'],
                    "longitude": row['longitude'],
                    "region": row['region'],
                    "summary_type": row['summary_type'],
                    "num_measurements": row['num_measurements'],
                    "generated_at": row['generated_at']
                }
            }
            vector_entries.append(entry)
        
        # Save to JSON for easy import to vector DB
        with open(output_json, 'w') as f:
            json.dump(vector_entries, f, indent=2)
        
        print(f"Vector DB entries saved to: {output_json}")
        return vector_entries


# Alternative: Local model implementation using Hugging Face
class LocalSummaryGenerator:
    """Alternative implementation using local models (no API key needed)"""
    
    def __init__(self):
        try:
            from transformers import pipeline
            self.summarizer = pipeline("text2text-generation", model="google/flan-t5-base")
        except ImportError:
            print("Please install transformers: pip install transformers torch")
            raise
    
    def generate_summary(self, prompt: str) -> str:
        """Generate summary using local model"""
        # Truncate prompt if too long
        max_length = 512
        if len(prompt) > max_length:
            prompt = prompt[:max_length]
        
        result = self.summarizer(
            f"Summarize this oceanographic data: {prompt}",
            max_length=150,
            min_length=30,
            do_sample=True
        )
        return result[0]['generated_text']


# Main execution function
def main(csv_filepath: str, use_local_model: bool = False):
    """
    Main function to process oceanographic data and generate summaries
    
    Args:
        csv_filepath: Path to the CSV file containing buoy data
        use_local_model: If True, use local model instead of OpenAI API
    """
    
    if use_local_model:
        # Use local model (no API key needed)
        print("Using local model for summary generation...")
        generator = LocalSummaryGenerator()
        # Note: You'd need to adapt the OceanographicSummaryGenerator to use local model
    else:
        # Use OpenAI API
        config = Config()
        
        # Check if API key is set
        if config.openai_api_key == "your-api-key-here":
            print("Please set your OpenAI API key in the environment variable OPENAI_API_KEY")
            print("Or update the Config class with your API key")
            return
        
        generator = OceanographicSummaryGenerator(config)
    
    # Load and process data
    df = generator.load_data(csv_filepath)
    print(f"Loaded {len(df)} rows from {csv_filepath}")
    print(f"Found {df['buoy_id'].nunique()} unique buoys")
    
    # Generate summaries
    summaries_df = generator.process_all_buoys(df, output_csv="buoy_summaries.csv")
    
    # Create vector DB format
    vector_entries = generator.create_vector_db_format(summaries_df, output_json="vector_db_entries.json")
    
    print("\n✅ Summary generation complete!")
    print(f"📊 Generated {len(summaries_df)} total summaries")
    print(f"📁 Files created:")
    print(f"   - buoy_summaries.csv (all summaries)")
    print(f"   - vector_db_entries.json (ready for vector DB import)")
    
    return summaries_df, vector_entries


# Example usage
if __name__ == "__main__":
    # Set your OpenAI API key as environment variable
    # export OPENAI_API_KEY="your-api-key-here"
    
    # Or set it directly in the code (not recommended for production)
    # os.environ["OPENAI_API_KEY"] = "your-api-key-here"
    
    # Process your CSV file
    csv_file_path = "oceanographic_data.csv"  # Replace with your actual file path
    
    # Run the main processing
    summaries, vector_db_entries = main(csv_file_path, use_local_model=False)
    
    # Display sample results
    if summaries is not None:
        print("\n📝 Sample summaries generated:")
        sample = summaries.head(5)
        for _, row in sample.iterrows():
            print(f"\nBuoy: {row['buoy_id']} - Type: {row['summary_type']}")
            print(f"Summary: {row['summary_text'][:200]}...")