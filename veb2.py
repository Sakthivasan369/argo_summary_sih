import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import json
import os
from dataclasses import dataclass
from datetime import datetime
import time
import sqlite3
from pathlib import Path

# For local LLM support
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("OpenAI not available. Install with: pip install openai")

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("Transformers not available. Install with: pip install transformers torch")

@dataclass
class Config:
    """Configuration for the Indian Ocean summary generation process"""
    # OpenAI Configuration
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: int = 250
    rate_limit_delay: float = 1.0
    
    # Local model configuration
    use_local_model: bool = True
    local_model_name: str = "microsoft/DialoGPT-medium"  # Lightweight alternative
    
    # Output configuration
    output_csv: str = "indian_ocean_summaries.csv"
    vector_db_json: str = "indian_ocean_vector_entries.json"

class IndianOceanRegionMapper:
    """Maps coordinates to specific Indian Ocean regions and characteristics"""
    
    @staticmethod
    def get_indian_ocean_region(lat: float, lon: float) -> Dict[str, any]:
        """Determine specific Indian Ocean region and characteristics"""
        
        # Define Indian Ocean boundaries and regions
        regions = {
            "Arabian Sea": {
                "bounds": (0, 30, 50, 80),
                "characteristics": "monsoon-driven, high salinity, upwelling zones"
            },
            "Bay of Bengal": {
                "bounds": (0, 30, 80, 100),
                "characteristics": "river discharge influence, lower salinity, cyclone activity"
            },
            "Equatorial Indian Ocean": {
                "bounds": (-10, 10, 50, 100),
                "characteristics": "warm pool, ENSO influence, equatorial currents"
            },
            "Western Indian Ocean": {
                "bounds": (-40, 0, 20, 60),
                "characteristics": "Agulhas Current, Madagascar influence, upwelling"
            },
            "Central Indian Ocean": {
                "bounds": (-40, 0, 60, 90),
                "characteristics": "deep ocean basin, minimal land influence"
            },
            "Eastern Indian Ocean": {
                "bounds": (-40, 0, 90, 120),
                "characteristics": "Australian influence, Leeuwin Current"
            },
            "Southern Indian Ocean": {
                "bounds": (-70, -40, 20, 120),
                "characteristics": "Antarctic influence, circumpolar current, seasonal ice"
            },
            "Subtropical Indian Ocean": {
                "bounds": (-40, -10, 60, 100),
                "characteristics": "subtropical gyre, high evaporation, warm saline waters"
            }
        }
        
        # Find matching region
        for region_name, region_info in regions.items():
            min_lat, max_lat, min_lon, max_lon = region_info["bounds"]
            if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
                return {
                    "region": region_name,
                    "characteristics": region_info["characteristics"],
                    "oceanic_context": IndianOceanRegionMapper._get_oceanic_context(region_name)
                }
        
        # Default fallback
        return {
            "region": "Indian Ocean",
            "characteristics": "diverse oceanic conditions",
            "oceanic_context": "monitoring station in the Indian Ocean basin"
        }
    
    @staticmethod
    def _get_oceanic_context(region: str) -> str:
        """Get broader oceanographic context for each region"""
        context_map = {
            "Arabian Sea": "influenced by monsoon winds and coastal upwelling systems",
            "Bay of Bengal": "characterized by freshwater input from major river systems",
            "Equatorial Indian Ocean": "part of the Indo-Pacific warm pool with strong ENSO connections",
            "Western Indian Ocean": "dominated by the Agulhas Current system and African coastal processes",
            "Central Indian Ocean": "representative of open ocean conditions with minimal coastal influence",
            "Eastern Indian Ocean": "influenced by Australian weather patterns and the Leeuwin Current",
            "Southern Indian Ocean": "part of the Antarctic Circumpolar Current system",
            "Subtropical Indian Ocean": "within the Indian Ocean subtropical gyre circulation"
        }
        return context_map.get(region, "part of the complex Indian Ocean circulation system")

class LocalLLMGenerator:
    """Local LLM implementation for summary generation"""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium"):
        if not HAS_TRANSFORMERS:
            raise ImportError("Transformers library required for local LLM")
        
        print(f"Loading local model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def generate_summary(self, prompt: str, max_length: int = 200) -> str:
        """Generate summary using local model"""
        try:
            # Prepare input
            inputs = self.tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=inputs.shape[1] + max_length,
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            
            # Decode response
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the generated part (remove original prompt)
            if len(response) > len(prompt):
                generated = response[len(prompt):].strip()
                return generated if generated else "Unable to generate summary"
            
            return "Summary generation incomplete"
            
        except Exception as e:
            print(f"Local LLM error: {e}")
            return "Local summary generation failed"

class IndianOceanSummaryGenerator:
    """Generate diverse summaries for Indian Ocean buoy data"""
    
    def __init__(self, config: Config):
        self.config = config
        self.region_mapper = IndianOceanRegionMapper()
        
        # Initialize LLM
        if config.use_local_model and HAS_TRANSFORMERS:
            print("Initializing local LLM...")
            self.llm = LocalLLMGenerator(config.local_model_name)
            self.use_openai = False
        elif HAS_OPENAI and config.openai_api_key:
            print("Initializing OpenAI client...")
            self.client = OpenAI(api_key=config.openai_api_key)
            self.use_openai = True
        else:
            raise ValueError("No valid LLM configuration available")
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load and validate Indian Ocean buoy data"""
        df = pd.read_csv(filepath)
        
        # Clean column names
        df.columns = df.columns.str.strip()
        
        # Validate required columns
        required_cols = ['buoy_id', 'latitude', 'longitude', 'salinity', 'pressure', 'temperature']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Filter for Indian Ocean coordinates (roughly 20°E to 120°E, 70°S to 30°N)
        indian_ocean_mask = (
            (df['longitude'] >= 20) & (df['longitude'] <= 120) &
            (df['latitude'] >= -70) & (df['latitude'] <= 30)
        )
        
        df_filtered = df[indian_ocean_mask].copy()
        print(f"Filtered to {len(df_filtered)} Indian Ocean records from {len(df)} total records")
        
        return df_filtered
    
    def analyze_measurement(self, row: pd.Series) -> Dict:
        """Analyze a single buoy measurement for summary generation"""
        region_info = self.region_mapper.get_indian_ocean_region(row['latitude'], row['longitude'])
        
        # Temperature analysis
        temp = row['temperature']
        temp_category = self._categorize_temperature(temp, region_info['region'])
        
        # Salinity analysis
        salinity = row['salinity']
        salinity_category = self._categorize_salinity(salinity, region_info['region'])
        
        # Depth analysis (using pressure as proxy)
        pressure = row['pressure']
        depth_category = self._categorize_depth(pressure)
        
        return {
            'region': region_info['region'],
            'characteristics': region_info['characteristics'],
            'oceanic_context': region_info['oceanic_context'],
            'temp_category': temp_category,
            'salinity_category': salinity_category,
            'depth_category': depth_category,
            'coordinates': f"{row['latitude']:.2f}°, {row['longitude']:.2f}°"
        }
    
    def _categorize_temperature(self, temp: float, region: str) -> str:
        """Categorize temperature based on Indian Ocean norms"""
        if temp < 5:
            return "very cold (polar influence)"
        elif temp < 15:
            return "cold (temperate waters)"
        elif temp < 25:
            return "moderate (subtropical)"
        elif temp < 30:
            return "warm (tropical)"
        else:
            return "very warm (equatorial/surface)"
    
    def _categorize_salinity(self, salinity: float, region: str) -> str:
        """Categorize salinity based on Indian Ocean regional norms"""
        if region == "Bay of Bengal":
            if salinity < 32:
                return "very fresh (heavy river influence)"
            elif salinity < 34:
                return "fresh (moderate river influence)"
            else:
                return "normal for region"
        elif region == "Arabian Sea":
            if salinity > 36.5:
                return "highly saline (evaporation/upwelling)"
            elif salinity > 35.5:
                return "saline (typical for region)"
            else:
                return "moderate salinity"
        else:
            if salinity < 34:
                return "relatively fresh"
            elif salinity > 35.5:
                return "saline"
            else:
                return "normal oceanic salinity"
    
    def _categorize_depth(self, pressure: float) -> str:
        """Categorize depth based on pressure"""
        if pressure < 10:
            return "surface waters"
        elif pressure < 100:
            return "upper ocean"
        elif pressure < 500:
            return "intermediate depth"
        else:
            return "deep waters"
    
    def create_summary_prompts(self, row: pd.Series, analysis: Dict) -> Dict[str, str]:
        """Create different types of summary prompts"""
        
        base_info = (
            f"Buoy {row['buoy_id']} at {analysis['coordinates']} in the {analysis['region']}, "
            f"recorded {row['temperature']:.1f}°C, {row['salinity']:.1f} PSU salinity, "
            f"at {row['pressure']:.1f} dbar depth."
        )
        
        prompts = {
            "descriptive": f"""
            Create a 2-sentence descriptive summary for this Indian Ocean buoy measurement:
            {base_info}
            
            Focus on: exact location, measured values, and basic oceanographic context.
            Keep it factual and informative.
            """,
            
            "regional": f"""
            Create a 2-sentence regional summary for this Indian Ocean measurement:
            {base_info}
            Region: {analysis['region']} - {analysis['characteristics']}
            
            Focus on: how these measurements relate to typical {analysis['region']} conditions,
            regional oceanographic features, and what makes this measurement typical or unusual for the area.
            """,
            
            "comparative": f"""
            Create a 2-sentence comparative summary:
            {base_info}
            Temperature: {analysis['temp_category']}
            Salinity: {analysis['salinity_category']}
            Depth: {analysis['depth_category']}
            
            Focus on: how these values compare to Indian Ocean norms, what they indicate about
            water mass characteristics, and their oceanographic significance.
            """,
            
            "environmental": f"""
            Create a 2-sentence environmental summary:
            {base_info}
            Context: {analysis['oceanic_context']}
            
            Focus on: environmental implications, seasonal patterns, climate connections,
            and broader oceanographic processes affecting this measurement.
            """,
            
            "technical": f"""
            Create a 2-sentence technical summary:
            {base_info}
            
            Focus on: data quality, measurement precision, monitoring significance,
            and contribution to Indian Ocean observation networks.
            """
        }
        
        return prompts
    
    def generate_summary_with_llm(self, prompt: str) -> str:
        """Generate summary using configured LLM"""
        if self.use_openai:
            return self._generate_with_openai(prompt)
        else:
            return self._generate_with_local(prompt)
    
    def _generate_with_openai(self, prompt: str) -> str:
        """Generate summary using OpenAI API"""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": "You are an expert oceanographer creating concise, accurate summaries of Indian Ocean buoy measurements for a scientific database."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"OpenAI API error: {e}")
            return "Summary generation failed (API error)"
    
    def _generate_with_local(self, prompt: str) -> str:
        """Generate summary using local LLM"""
        return self.llm.generate_summary(prompt, max_length=self.config.max_tokens)
    
    def process_single_measurement(self, row: pd.Series) -> List[Dict]:
        """Process a single buoy measurement and generate all summary types"""
        analysis = self.analyze_measurement(row)
        prompts = self.create_summary_prompts(row, analysis)
        
        summaries = []
        
        for summary_type, prompt in prompts.items():
            # Generate summary
            summary_text = self.generate_summary_with_llm(prompt)
            
            # Create summary record
            summary_record = {
                'buoy_id': row['buoy_id'],
                'latitude': row['latitude'],
                'longitude': row['longitude'],
                'temperature': row['temperature'],
                'salinity': row['salinity'],
                'pressure': row['pressure'],
                'region': analysis['region'],
                'summary_type': summary_type,
                'summary_text': summary_text,
                'generated_at': datetime.now().isoformat(),
                'coordinates': analysis['coordinates']
            }
            
            summaries.append(summary_record)
            
            # Rate limiting
            if self.use_openai:
                time.sleep(self.config.rate_limit_delay)
        
        return summaries
    
    def process_all_measurements(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process all measurements and generate summaries"""
        all_summaries = []
        total_rows = len(df)
        
        print(f"Processing {total_rows} measurements...")
        
        for idx, (_, row) in enumerate(df.iterrows(), 1):
            print(f"Processing measurement {idx}/{total_rows} - Buoy {row['buoy_id']}")
            
            try:
                measurement_summaries = self.process_single_measurement(row)
                all_summaries.extend(measurement_summaries)
                
                # Save intermediate results every 50 measurements
                if idx % 50 == 0:
                    self._save_intermediate_results(all_summaries)
                    
            except Exception as e:
                print(f"Error processing row {idx}: {e}")
                continue
        
        # Final save
        summaries_df = pd.DataFrame(all_summaries)
        summaries_df.to_csv(self.config.output_csv, index=False)
        
        print(f"Generated {len(all_summaries)} summaries for {total_rows} measurements")
        print(f"Summaries saved to: {self.config.output_csv}")
        
        return summaries_df
    
    def _save_intermediate_results(self, summaries: List[Dict]):
        """Save intermediate results to prevent data loss"""
        temp_df = pd.DataFrame(summaries)
        temp_file = self.config.output_csv.replace('.csv', '_temp.csv')
        temp_df.to_csv(temp_file, index=False)
    
    def create_vector_db_entries(self, summaries_df: pd.DataFrame) -> List[Dict]:
        """Create vector database entries from summaries"""
        vector_entries = []
        
        for _, row in summaries_df.iterrows():
            entry = {
                "id": f"{row['buoy_id']}_{row['summary_type']}_{int(row['latitude']*100)}_{int(row['longitude']*100)}",
                "document": row['summary_text'],
                "metadata": {
                    "buoy_id": str(row['buoy_id']),
                    "latitude": float(row['latitude']),
                    "longitude": float(row['longitude']),
                    "temperature": float(row['temperature']),
                    "salinity": float(row['salinity']),
                    "pressure": float(row['pressure']),
                    "region": row['region'],
                    "summary_type": row['summary_type'],
                    "coordinates": row['coordinates'],
                    "generated_at": row['generated_at']
                }
            }
            vector_entries.append(entry)
        
        # Save to JSON
        with open(self.config.vector_db_json, 'w') as f:
            json.dump(vector_entries, f, indent=2)
        
        print(f"Vector DB entries saved to: {self.config.vector_db_json}")
        return vector_entries
    
    def create_supabase_ready_format(self, summaries_df: pd.DataFrame, output_file: str = "supabase_ready.sql") -> str:
        """Create Supabase-ready SQL insert statements"""
        
        sql_statements = []
        sql_statements.append("""
-- Create table for Indian Ocean buoy summaries
CREATE TABLE IF NOT EXISTS indian_ocean_summaries (
    id SERIAL PRIMARY KEY,
    buoy_id VARCHAR(50) NOT NULL,
    latitude DECIMAL(10, 6) NOT NULL,
    longitude DECIMAL(10, 6) NOT NULL,
    temperature DECIMAL(8, 3),
    salinity DECIMAL(8, 3),
    pressure DECIMAL(10, 3),
    region VARCHAR(100),
    summary_type VARCHAR(50),
    summary_text TEXT NOT NULL,
    coordinates VARCHAR(100),
    generated_at TIMESTAMP DEFAULT NOW(),
    embedding VECTOR(1536)  -- For OpenAI embeddings, adjust size as needed
);

-- Create index for similarity search
CREATE INDEX ON indian_ocean_summaries USING ivfflat (embedding vector_cosine_ops);

-- Insert data
""")
        
        for _, row in summaries_df.iterrows():
            sql = f"""
INSERT INTO indian_ocean_summaries 
(buoy_id, latitude, longitude, temperature, salinity, pressure, region, summary_type, summary_text, coordinates)
VALUES (
    '{row['buoy_id']}',
    {row['latitude']},
    {row['longitude']},
    {row['temperature']},
    {row['salinity']},
    {row['pressure']},
    '{row['region']}',
    '{row['summary_type']}',
    '{row['summary_text'].replace("'", "''")}',
    '{row['coordinates']}'
);"""
            sql_statements.append(sql)
        
        full_sql = '\n'.join(sql_statements)
        
        with open(output_file, 'w') as f:
            f.write(full_sql)
        
        print(f"Supabase SQL file created: {output_file}")
        return full_sql

def main():
    """Main execution function"""
    
    # Configuration
    config = Config(
        use_local_model=True,  # Set to False to use OpenAI API
        output_csv="indian_ocean_buoy_summaries.csv",
        vector_db_json="indian_ocean_vector_entries.json"
    )
    
    # Initialize generator
    try:
        generator = IndianOceanSummaryGenerator(config)
    except ValueError as e:
        print(f"Configuration error: {e}")
        print("Please either:")
        print("1. Set use_local_model=True and install transformers: pip install transformers torch")
        print("2. Set use_local_model=False and provide OpenAI API key")
        return
    
    # Load your CSV file
    csv_file_path = "your_indian_ocean_buoy_data.csv"  # Replace with your actual file
    
    try:
        # Load and process data
        df = generator.load_data(csv_file_path)
        
        # Generate summaries
        summaries_df = generator.process_all_measurements(df)
        
        # Create vector DB entries
        vector_entries = generator.create_vector_db_entries(summaries_df)
        
        # Create Supabase-ready format
        generator.create_supabase_ready_format(summaries_df)
        
        # Display summary statistics
        print("\n🎉 Summary Generation Complete!")
        print(f"📊 Processed: {len(df)} measurements")
        print(f"📝 Generated: {len(summaries_df)} summaries")
        print(f"🗂️ Regions covered: {summaries_df['region'].nunique()}")
        print(f"📁 Files created:")
        print(f"   - {config.output_csv} (CSV summaries)")
        print(f"   - {config.vector_db_json} (Vector DB format)")
        print(f"   - supabase_ready.sql (Supabase schema & data)")
        
        # Show region breakdown
        print("\n🌍 Regional Distribution:")
        region_counts = summaries_df.groupby('region').size()
        for region, count in region_counts.items():
            print(f"   {region}: {count} summaries")
        
        return summaries_df, vector_entries
        
    except FileNotFoundError:
        print(f"Error: CSV file '{csv_file_path}' not found.")
        print("Please update the csv_file_path variable with your actual file location.")
    except Exception as e:
        print(f"Error during processing: {e}")
        return None, None

if __name__ == "__main__":
    # Example usage
    summaries, vector_db = main()
    
    if summaries is not None:
        # Display sample summaries
        print("\n📋 Sample Generated Summaries:")
        for summary_type in summaries['summary_type'].unique()[:3]:
            sample = summaries[summaries['summary_type'] == summary_type].iloc[0]
            print(f"\n🔹 {summary_type.title()} Summary:")
            print(f"   Buoy: {sample['buoy_id']} ({sample['region']})")
            print(f"   Summary: {sample['summary_text']}")