"""Product taxonomy for the synthetic retail marketplace (single source of truth).

The classifier prompts render this tree into the prompt, the Pydantic validators check
model output against it, and the golden-set builder uses it. Change it here only.
"""
from __future__ import annotations

TAXONOMY: dict[str, dict[str, list[str]]] = {
    "APPAREL": {
        "Men's Wear": ["T-Shirts", "Shirts", "Jeans", "Jackets"],
        "Women's Wear": ["Kurtas", "Dresses", "Tops", "Leggings"],
        "Kids' Wear": ["T-Shirts", "Frocks", "Sets"],
    },
    "FOOTWEAR": {
        "Sports Shoes": ["Running Shoes", "Training Shoes"],
        "Casual Footwear": ["Sneakers", "Sandals", "Slippers"],
        "Formal Footwear": ["Oxfords", "Loafers"],
    },
    "GROCERY": {
        "Staples": ["Rice", "Flour", "Pulses", "Edible Oil"],
        "Beverages": ["Tea", "Coffee", "Juices"],
        "Snacks": ["Chips", "Biscuits", "Namkeen"],
        "Packaged Foods": ["Noodles", "Spreads"],
    },
    "ELECTRONICS": {
        "Mobiles": ["Smartphones", "Feature Phones"],
        "Mobile Accessories": ["Cases & Covers", "Chargers", "Power Banks", "Cables"],
        "Audio": ["Earphones", "Headphones", "Speakers"],
    },
    "HOME_KITCHEN": {
        "Cookware": ["Pans", "Pressure Cookers", "Kadhai"],
        "Storage": ["Containers", "Bottles"],
        "Home Decor": ["Cushion Covers", "Wall Art"],
    },
    "BEAUTY_PERSONAL_CARE": {
        "Skin Care": ["Moisturisers", "Sunscreen", "Face Wash"],
        "Hair Care": ["Shampoo", "Hair Oil"],
        "Fragrances": ["Deodorants", "Perfumes"],
        "Nail Care": ["Nail Polish", "Nail Polish Remover"],
    },
    "TOYS_GAMES": {
        "Toys": ["Building Blocks", "Soft Toys", "Puzzles"],
    },
}

UNCLASSIFIABLE = "UNCLASSIFIABLE"
NOT_APPLICABLE = "N/A"
