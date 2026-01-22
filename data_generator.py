"""
Sample Data Generator for Safety Notification Classifier

This module generates synthetic safety notification data for demonstration purposes.
The generated data mimics real-world safety notifications from a manufacturing environment.

Usage:
    python data_generator.py --output data/sample_df.csv --num_records 1000
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import argparse
from typing import List, Tuple


class SafetyNotificationGenerator:
    """Generate synthetic safety notification data."""
    
    # Facility codes for different manufacturing plants
    FACILITY_CODES = ['FAC-001', 'FAC-002', 'FAC-003', 'FAC-004', 'FAC-005', 
                      'FAC-006', 'FAC-007', 'FAC-008', 'FAC-009', 'FAC-010']
    
    # Notification type codes and their descriptions
    NOTIFICATION_TYPES = {
        "SNT86": "constructive_observation",
        "SNT81": "product_food_safety",
        "SNT": "incident_types",
        "SNT80": "constructive_notification",
        "SNT85": "behavior_positive",
        "SNT87": "work_conditions_positive",
        "SNT94": "safety_idea",
        "SNT10": "near_miss",
        "SNT40": "near_miss",
        "SNT92": "safety_walk",
        "SNT90": "safety_discussion",
        "SNT83": "chemical_safety",
        "SNT98": "environmental_observation",
        "SNT20": "medical_treatment_injury",
        "SNT30": "lost_time_injury",
        "SNT25": "minor_injury",
        "SNT50": "accident_commuting_to_work",
        "SNT60": "work_related_disease",
        "SNT16": "small_smoldering_fire",
    }
    
    # Templates for safety notifications by category
    NOTIFICATION_TEMPLATES = {
        "near_miss": [
            "Employee {name} reported near miss incident in {location}. A pallet nearly fell from forklift due to improper stacking. No injuries occurred. Immediate corrective action taken to secure load properly.",
            "Near miss event at {location}. Worker almost slipped on wet floor near {equipment}. Warning signs were not placed. Supervisor notified and area cordoned off.",
            "Close call in {location} when {equipment} malfunctioned. Safety mechanism prevented potential injury. Equipment taken offline for inspection and repair.",
            "Employee observed falling objects from overhead conveyor in {location}. Area evacuated immediately. Maintenance team identified loose bolts and secured properly.",
        ],
        "constructive_observation": [
            "Positive observation: Crew in {location} properly using PPE including hard hats, safety glasses, and steel-toed boots. Excellent safety culture demonstrated.",
            "Safety walk revealed good housekeeping practices in {location}. All walkways clear, emergency exits accessible, and fire extinguishers properly maintained.",
            "Observed employee {name} properly following lockout-tagout procedures on {equipment}. Exemplary safety behavior that should be recognized.",
            "Team in {location} conducting proper pre-shift equipment inspection. All safety protocols followed correctly.",
        ],
        "medical_treatment_injury": [
            "Employee {name} sustained minor laceration on hand while operating {equipment} in {location}. First aid administered on site. Worker returned to duty after treatment.",
            "Minor burn injury reported in {location}. Employee {name} came in contact with hot surface near {equipment}. Medical treatment provided, incident investigated.",
            "Worker experienced minor back strain while lifting materials in {location}. Received medical evaluation and prescribed light duty for 3 days.",
        ],
        "chemical_safety": [
            "Chemical spill reported in {location}. Small quantity of cleaning solution leaked from container. Spill response team deployed, area cleaned and decontaminated per protocol.",
            "SDS review conducted for all chemicals in {location}. Found one chemical requiring updated labeling. Corrective action implemented immediately.",
            "Employee reported strong odor near {equipment} in {location}. Air quality testing conducted. Ventilation system adjusted to improve air flow.",
        ],
        "equipment_maintenance": [
            "Routine inspection of {equipment} in {location} revealed worn safety guard. Equipment tagged out of service pending replacement parts arrival.",
            "Emergency stop button on {equipment} found unresponsive during testing in {location}. Unit immediately taken offline for repair.",
            "Hydraulic leak detected on {equipment} during operation in {location}. Equipment shut down, leak contained, and repair scheduled.",
        ],
        "safety_idea": [
            "Employee {name} suggested installing additional lighting in {location} to improve visibility. Proposal under review by facilities team.",
            "Recommendation received to modify workflow in {location} to reduce repetitive motion injuries. Ergonomics assessment scheduled.",
            "Suggestion to implement additional safety signage near {equipment} in {location}. Safety committee reviewing proposal.",
        ],
        "work_conditions_positive": [
            "Recent improvements to ventilation system in {location} have significantly improved air quality. Employee feedback very positive.",
            "New anti-fatigue mats installed in {location} have reduced worker discomfort. Crew reports improved comfort during shifts.",
            "Updated lighting in {location} has enhanced visibility and reduced eye strain. Excellent improvement to working conditions.",
        ],
        "environmental_observation": [
            "Waste segregation practices in {location} are exemplary. All materials properly sorted for recycling or disposal.",
            "Energy efficiency improvements noted in {location}. New equipment reducing power consumption by estimated 15%.",
            "Water conservation measures in {location} working effectively. Usage monitoring shows 20% reduction this quarter.",
        ],
    }
    
    # Common locations in manufacturing facility
    LOCATIONS = [
        "Production Line A", "Production Line B", "Production Line C",
        "Warehouse Section 1", "Warehouse Section 2", "Loading Dock",
        "Maintenance Workshop", "Chemical Storage Area", "Quality Control Lab",
        "Packaging Area", "Raw Materials Receiving", "Finished Goods Storage",
        "Boiler Room", "Electrical Room", "Break Room Area", "Office Area"
    ]
    
    # Common equipment types
    EQUIPMENT = [
        "forklift", "conveyor belt", "packaging machine", "press machine",
        "cutting equipment", "welding station", "compressor", "pump system",
        "overhead crane", "industrial mixer", "heating unit", "cooling system",
        "automated assembly line", "quality inspection station", "labeling machine"
    ]
    
    # Sample employee names
    EMPLOYEE_NAMES = [
        "John Smith", "Maria Garcia", "Robert Johnson", "Sarah Williams",
        "Michael Brown", "Jennifer Davis", "David Miller", "Lisa Wilson",
        "James Anderson", "Patricia Martinez", "Thomas Taylor", "Linda Moore"
    ]
    
    def __init__(self, seed: int = 42):
        """Initialize the generator with a random seed for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
    
    def _generate_notification_text(self, category: str) -> Tuple[str, str]:
        """Generate a notification short description and detailed description."""
        templates = self.NOTIFICATION_TEMPLATES.get(category, 
                                                     self.NOTIFICATION_TEMPLATES["near_miss"])
        
        template = random.choice(templates)
        
        # Fill in placeholders
        text = template.format(
            name=random.choice(self.EMPLOYEE_NAMES),
            location=random.choice(self.LOCATIONS),
            equipment=random.choice(self.EQUIPMENT)
        )
        
        # Split into short and long description
        sentences = text.split('.')
        short_desc = sentences[0] + '.'
        long_desc = ' * '.join(['Header Info', 'Details:', text])
        
        return short_desc, long_desc
    
    def generate_dataset(self, num_records: int = 1000, 
                        start_date: str = '2023-10-01',
                        end_date: str = '2024-04-01') -> pd.DataFrame:
        """
        Generate a complete dataset of safety notifications.
        
        Args:
            num_records: Number of notification records to generate
            start_date: Start date for notification timestamps
            end_date: End date for notification timestamps
            
        Returns:
            pd.DataFrame with synthetic safety notification data
        """
        records = []
        
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        date_range = (end_dt - start_dt).days
        
        for i in range(num_records):
            # Select notification type
            notification_code = random.choice(list(self.NOTIFICATION_TYPES.keys()))
            category = self.NOTIFICATION_TYPES[notification_code]
            
            # Generate text
            short_desc, long_desc = self._generate_notification_text(category)
            
            # Generate random date within range
            random_days = random.randint(0, date_range)
            notification_date = start_dt + timedelta(days=random_days)
            
            record = {
                'incident_id': f'SN-2024-{str(i+1000).zfill(6)}',
                'creation_date': notification_date.strftime('%Y-%m-%d %H:%M:%S'),
                'category_code': notification_code,
                'category_description': category,
                'facility_code': random.choice(self.FACILITY_CODES),
                'short_description': short_desc,
                'detailed_description': long_desc,
                'notification_type': 'SN'
            }
            
            records.append(record)
        
        df = pd.DataFrame(records)
        
        # Sort by date
        df['creation_date'] = pd.to_datetime(df['creation_date'])
        df = df.sort_values('creation_date').reset_index(drop=True)
        
        return df


def main():
    """Main function to run data generation from command line."""
    parser = argparse.ArgumentParser(
        description='Generate synthetic safety notification data'
    )
    parser.add_argument(
        '--output', 
        type=str, 
        default='data/sample_df.csv',
        help='Output CSV file path'
    )
    parser.add_argument(
        '--num_records', 
        type=int, 
        default=1000,
        help='Number of records to generate'
    )
    parser.add_argument(
        '--start_date', 
        type=str, 
        default='2023-10-01',
        help='Start date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end_date', 
        type=str, 
        default='2024-04-01',
        help='End date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--seed', 
        type=int, 
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Generate data
    print(f"Generating {args.num_records} safety notification records...")
    generator = SafetyNotificationGenerator(seed=args.seed)
    df = generator.generate_dataset(
        num_records=args.num_records,
        start_date=args.start_date,
        end_date=args.end_date
    )
    
    # Save to CSV
    print(f"Saving to {args.output}...")
    df.to_csv(args.output, index=False)
    
    print(f"✓ Successfully generated {len(df)} records")
    print(f"\nDataset summary:")
    print(f"  - Date range: {df['creation_date'].min()} to {df['creation_date'].max()}")
    print(f"  - Unique facilities: {df['facility_code'].nunique()}")
    print(f"  - Notification types: {df['category_description'].nunique()}")
    print(f"\nCategory distribution:")
    print(df['category_description'].value_counts().head(10))


if __name__ == '__main__':
    main()
