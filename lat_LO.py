#!/usr/bin/env python3
"""
Device Location Tracker - Python Script
Gets your current location and displays it as text
"""

import requests
import json
from datetime import datetime

def get_location_by_ip():
    """
    Get location using IP-based geolocation
    This method works without GPS and doesn't require special permissions
    """
    try:
        print("🔍 Getting your location...")
        
        # Using ipapi.co for IP-based geolocation (free service)
        response = requests.get('https://ipapi.co/json/', timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            return data
        else:
            print(f"❌ Error: HTTP {response.status_code}")
            return None
            
    except requests.RequestException as e:
        print(f"❌ Network error: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"❌ JSON parsing error: {e}")
        return None

def get_precise_location():
    """
    Alternative method using a different IP geolocation service
    """
    try:
        print("🔍 Trying alternative location service...")
        
        # Using ip-api.com as backup
        response = requests.get('http://ip-api.com/json/', timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if data.get('status') == 'success':
                # Convert to similar format as ipapi.co
                converted_data = {
                    'latitude': data.get('lat'),
                    'longitude': data.get('lon'),
                    'city': data.get('city'),
                    'region': data.get('regionName'),
                    'country_name': data.get('country'),
                    'country_code': data.get('countryCode'),
                    'postal': data.get('zip'),
                    'timezone': data.get('timezone'),
                    'isp': data.get('isp'),
                    'ip': data.get('query')
                }
                return converted_data
        return None
        
    except requests.RequestException as e:
        print(f"❌ Alternative service error: {e}")
        return None

def convert_to_dms(decimal_degrees, is_latitude=True):
    """
    Convert decimal degrees to Degrees, Minutes, Seconds format
    """
    abs_degrees = abs(decimal_degrees)
    degrees = int(abs_degrees)
    minutes = int((abs_degrees - degrees) * 60)
    seconds = round(((abs_degrees - degrees) * 60 - minutes) * 60, 2)
    
    if is_latitude:
        direction = 'N' if decimal_degrees >= 0 else 'S'
    else:
        direction = 'E' if decimal_degrees >= 0 else 'W'
    
    return f"{degrees}° {minutes}' {seconds}\" {direction}"

def display_location_info(location_data):
    """
    Display location information in a formatted way
    """
    if not location_data:
        print("❌ Could not retrieve location data")
        return
    
    print("\n" + "="*60)
    print("📍 YOUR CURRENT LOCATION INFORMATION")
    print("="*60)
    
    # Basic coordinates
    lat,lon=0.488,74.179

    
    if lat and lon:
        print(f"🌐 COORDINATES:")
        print(f"   Latitude:  {lat}")
        print(f"   Longitude: {lon}")
        print(f"   Format:    {lat}, {lon}")
        
        print(f"\n🧭 DMS FORMAT:")
        print(f"   Latitude:  {convert_to_dms(lat, True)}")
        print(f"   Longitude: {convert_to_dms(lon, False)}")
    
    # Location details
    print(f"\n📍 LOCATION DETAILS:")
    if location_data.get('city'):
        print(f"   City:      {location_data.get('city')}")
    if location_data.get('region'):
        print(f"   Region:    {location_data.get('region')}")
    if location_data.get('country_name'):
        print(f"   Country:   {location_data.get('country_name')} ({location_data.get('country_code', '')})")
    if location_data.get('postal'):
        print(f"   Postal:    {location_data.get('postal')}")
    if location_data.get('timezone'):
        print(f"   Timezone:  {location_data.get('timezone')}")
    
    # Network info
    print(f"\n🌐 NETWORK INFO:")
    if location_data.get('ip'):
        print(f"   IP Address: {location_data.get('ip')}")
    if location_data.get('isp'):
        print(f"   ISP:        {location_data.get('isp')}")
    
    # Timestamp
    print(f"\n⏰ RETRIEVED:")
    print(f"   Timestamp:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("="*60)
    
    # Google Maps link
    if lat and lon:
        print(f"\n🗺️  Google Maps: https://maps.google.com/?q={lat},{lon}")
    
    return lat, lon

def save_location_to_file(location_data, lat, lon):
    """
    Save location data to a text file
    """
    try:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"location_{timestamp}.txt"
        
        with open(filename, 'w') as f:
            f.write("DEVICE LOCATION INFORMATION\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Coordinates: {lat}, {lon}\n")
            f.write(f"City: {location_data.get('city', 'N/A')}\n")
            f.write(f"Region: {location_data.get('region', 'N/A')}\n")
            f.write(f"Country: {location_data.get('country_name', 'N/A')}\n")
            f.write(f"Postal Code: {location_data.get('postal', 'N/A')}\n")
            f.write(f"Timezone: {location_data.get('timezone', 'N/A')}\n")
            f.write(f"IP Address: {location_data.get('ip', 'N/A')}\n")
            f.write(f"ISP: {location_data.get('isp', 'N/A')}\n")
            f.write(f"Retrieved: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            if lat and lon:
                f.write(f"\nGoogle Maps: https://maps.google.com/?q={lat},{lon}\n")
        
        print(f"💾 Location data saved to: {filename}")
        
    except Exception as e:
        print(f"❌ Error saving file: {e}")

def main():
    """
    Main function to run the location tracker
    """
    print("🌍 Python Device Location Tracker")
    print("-" * 40)
    
    # Try primary location service
    location_data = get_location_by_ip()
    
    # If primary fails, try backup service
    if not location_data:
        print("\n🔄 Trying backup service...")
        location_data = get_precise_location()
    
    if location_data:
        lat, lon = display_location_info(location_data)
        
        # Ask if user wants to save to file
        try:
            save_choice = input("\n💾 Save location data to file? (y/n): ").lower().strip()
            if save_choice in ['y', 'yes']:
                save_location_to_file(location_data, lat, lon)
        except KeyboardInterrupt:
            print("\n\n👋 Exiting...")
    else:
        print("\n❌ Unable to retrieve location from any service.")
        print("Possible reasons:")
        print("  • No internet connection")
        print("  • Geolocation services are blocked")
        print("  • Network firewall restrictions")

if __name__ == "__main__":
    main()