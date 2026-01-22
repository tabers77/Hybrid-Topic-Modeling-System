from dataclasses import dataclass

notification_type_map = {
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


@dataclass(frozen=True)
class ConfigConstants:
    notification_type_map = notification_type_map
    HIVE_LOCATION = 'safety_classifier'
