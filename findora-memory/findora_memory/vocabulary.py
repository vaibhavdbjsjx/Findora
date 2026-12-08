"""Item names, icons and the words people use for them (for natural-language questions)."""

from __future__ import annotations

ITEMS: dict[str, dict] = {
    "keys": {"display": "Keys", "icon": "🔑", "aliases": ["key", "keys", "keychain", "key chain", "keyring", "key ring", "car key", "car keys", "house key", "house keys", "bike key", "bike keys", "door key", "door keys"]},
    "wallet": {"display": "Wallet", "icon": "👛", "aliases": ["wallet", "purse", "billfold", "card holder", "cardholder", "money purse"]},
    "phone": {"display": "Phone", "icon": "📱", "aliases": ["phone", "fone", "mobile", "mobile phone", "cell", "cellphone", "cell phone", "smartphone", "iphone", "android phone"]},
    "glasses": {"display": "Glasses", "icon": "👓", "aliases": ["glasses", "spectacles", "specs", "eyeglasses", "sunglasses", "shades", "goggles"]},
    "remote": {"display": "TV Remote", "icon": "📺", "aliases": ["remote", "tv remote", "remote control", "controller"]},
    "earbuds": {"display": "Earbuds", "icon": "🎧", "aliases": ["earbuds", "earbud", "earphones", "airpods", "buds", "headphones", "earbuds case"]},
    "watch": {"display": "Watch", "icon": "⌚", "aliases": ["watch", "wristwatch", "smartwatch", "smart watch"]},
    "bag": {"display": "Bag", "icon": "🎒", "aliases": ["bag", "backpack", "handbag", "school bag", "laptop bag", "rucksack"]},
    "bottle": {"display": "Bottle", "icon": "🧴", "aliases": ["bottle", "water bottle", "plastic bottle", "drinking bottle", "flask", "thermos", "sipper"]},
}

ANCHORS: dict[str, list[str]] = {
    "table": ["table", "dining table", "coffee table"],
    "desk": ["desk", "study table", "office desk"],
    "sofa": ["sofa", "couch"],
    "bed": ["bed"],
    "chair": ["chair"],
    "shelf": ["shelf", "bookshelf", "rack"],
    "cabinet": ["cabinet", "cupboard", "drawer", "wardrobe"],
    "counter": ["counter", "kitchen counter", "countertop"],
    "nightstand": ["nightstand", "bedside table", "side table"],
}

EVENT_WORDS = {
    "picked_up": "picked up",
    "put_down": "put down",
    "carried_away": "carried away",
    "seen": "seen",
}


def display_for(label: str, fallback: str | None = None) -> str:
    return ITEMS.get(label, {}).get("display") or fallback or label.replace("_", " ").title()


def icon_for(label: str) -> str:
    return ITEMS.get(label, {}).get("icon", "📦")


def plural(label: str) -> bool:
    """'keys', 'glasses', 'earbuds' are plural nouns -> 'they were' instead of 'it was'."""
    return label in ("keys", "glasses", "earbuds") or label.endswith("s")
