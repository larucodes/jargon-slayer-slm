"""Generate synthetic textile B2B WhatsApp Hinglish datasets.

Creates:
- data/train_180.jsonl (180 examples across template families 1-8)
- data/test_20.jsonl  (20 unseen examples across template families 9-10)

Schema keys for each target record:
- item:   string | null
- quantity: int | null
- unit:   'm' | 'kg' | 'rolls' | 'than' | 'pcs' | null
- color:  string | null
- intent: 'price_check' | 'order' | 'availability' | 'other'
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

SEED = 42

SYSTEM_PROMPT = (
    "You are an information extraction assistant for a textile B2B distributor.\n"
    "Extract structured order/enquiry details from the noisy Hinglish WhatsApp message.\n"
    "Return ONLY a valid JSON object with exactly these 5 keys:\n"
    '- "item": fabric/product name in normalized lowercase English (string or null)\n'
    '- "quantity": numeric quantity (integer or null)\n'
    '- "unit": one of "m", "kg", "rolls", "than", "pcs", or null\n'
    '- "color": color in normalized lowercase English (string or null)\n'
    '- "intent": one of "price_check", "order", "availability", "other"\n'
    "Do not include markdown fences, explanations, or extra keys."
)

ALLOWED_UNITS = ("m", "kg", "rolls", "than", "pcs")
ALLOWED_INTENTS = ("price_check", "order", "availability", "other")
SCHEMA_KEYS = ("item", "quantity", "unit", "color", "intent")

ITEMS: dict[str, list[str]] = {
    "cotton poplin": ["cotton poplin", "coton poplin", "poplin cotton", "ct poplin", "poplin"],
    "rayon 14kg": ["rayon 14kg", "14kg rayon", "rayon 14 kg", "14 kg reyon"],
    "poly viscose": ["poly viscose", "pv suiting", "polyviscose", "pv fabric"],
    "denim lycra": ["denim lycra", "lycra denim", "stretch denim", "denim lycra 11oz"],
    "silk georgette": ["silk georgette", "georgette silk", "jorjet silk", "pure georgette"],
    "cambric cotton": ["cambric cotton", "cotton cambric", "kambric", "cambric 60x60"],
    "linen slub": ["linen slub", "slub linen", "linen slub fabric"],
    "polyester crepe": ["polyester crepe", "poly crepe", "crepe poly", "crepe"],
    "muslin cotton": ["muslin cotton", "cotton muslin", "malmal", "muslin"],
    "modal satin": ["modal satin", "satin modal", "modal satin silk"],
    "chanderi silk": ["chanderi silk", "chanderi", "silk chanderi"],
    "twill cotton": ["twill cotton", "cotton twill", "twill"],
    "jersey knit": ["jersey knit", "single jersey", "cotton jersey", "knit jersey"],
    "terry cotton": ["terry cotton", "french terry", "terry fabric"],
    "organza": ["organza", "silk organza", "organza net"],
    "khadi cotton": ["khadi cotton", "cotton khadi", "khadi"],
}

COLORS: dict[str, list[str]] = {
    "white": ["white", "wht", "safed", "safaed"],
    "black": ["black", "blk", "kala", "kaala"],
    "navy blue": ["navy blue", "navy", "dark blue", "navy blu"],
    "royal blue": ["royal blue", "r blue", "neela", "royal neela"],
    "red": ["red", "laal", "lal"],
    "maroon": ["maroon", "mehroon", "mahroon"],
    "yellow": ["yellow", "peela", "pila", "ylw"],
    "olive green": ["olive green", "olive", "mehendi green"],
    "emerald green": ["emerald green", "hara", "dark green", "green"],
    "pink": ["pink", "gulabi", "baby pink"],
    "grey": ["grey", "gray", "slaty"],
    "beige": ["beige", "fawn", "biscuit"],
    "off white": ["off white", "off-white", "creamish white", "kora white"],
    "mustard": ["mustard", "haldi yellow", "sarson"],
    "sky blue": ["sky blue", "aasmaani", "firozi"],
    "peach": ["peach", "gajari", "light peach"],
}

HINGLISH_COLORS: dict[str, list[str]] = {
    "white": ["safed", "safaed", "wht"],
    "black": ["kala", "kaala", "blk"],
    "red": ["laal", "lal"],
    "maroon": ["mehroon", "mahroon"],
    "yellow": ["peela", "pila"],
    "emerald green": ["hara", "dark green"],
    "pink": ["gulabi"],
    "royal blue": ["neela", "r blue"],
    "sky blue": ["aasmaani", "firozi"],
    "mustard": ["haldi yellow", "sarson"],
}

UNITS: dict[str, list[str]] = {
    "m": ["m", "mtr", "mtrs", "meter", "meters"],
    "kg": ["kg", "kgs", "kilo", "kilos"],
    "rolls": ["rolls", "roll", "rl", "rls"],
    "than": ["than", "thaan", "thans", "thn"],
    "pcs": ["pcs", "pc", "piece", "pieces"],
}

UNIT_QUANTITIES: dict[str, list[int]] = {
    "m": [100, 150, 200, 250, 300, 400, 500, 600, 750, 800, 1000, 1200, 1500, 2000],
    "kg": [25, 30, 40, 50, 60, 75, 100, 120, 150, 200, 250, 300],
    "rolls": [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25],
    "than": [5, 8, 10, 12, 15, 20, 25, 30, 40, 50],
    "pcs": [10, 20, 25, 30, 50, 60, 80, 100, 150, 200],
}

HONORIFICS = ["bhaiya", "bhai", "sir", "ji", "seth ji", "boss"]
URGENCY_TAGS = ["urgent", "aaj hi", "pls fast", "ASAP", "jaldi bhejna", "kal subah tak"]
CITIES = ["Surat", "Bhiwandi", "Ahmedabad", "Delhi", "Tiruppur", "Jaipur", "Ludhiana"]


def _sample_entity(rng: random.Random) -> tuple[str, str, str, str, int, str, str]:
    item = rng.choice(list(ITEMS.keys()))
    item_surf = rng.choice(ITEMS[item])
    color = rng.choice(list(COLORS.keys()))
    color_surf = rng.choice(COLORS[color])
    unit = rng.choice(ALLOWED_UNITS)
    unit_surf = rng.choice(UNITS[unit])
    qty = rng.choice(UNIT_QUANTITIES[unit])
    return item, item_surf, color, color_surf, qty, unit, unit_surf


def _make_record(
    record_id: str,
    family: int,
    family_name: str,
    text: str,
    item: str | None,
    quantity: int | None,
    unit: str | None,
    color: str | None,
    intent: str,
) -> dict[str, Any]:
    target = {
        "item": item,
        "quantity": quantity,
        "unit": unit,
        "color": color,
        "intent": intent,
    }
    return {
        "id": record_id,
        "family": family,
        "family_name": family_name,
        "input": text,
        "target": target,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
    }


def _gen_family_1(rng: random.Random) -> tuple[str, dict[str, Any]]:
    """Family 1: Direct B2B Hinglish orders."""
    item, item_s, color, color_s, qty, unit, unit_s = _sample_entity(rng)
    h = rng.choice(HONORIFICS)
    urg = rng.choice(URGENCY_TAGS)
    templates = [
        f"{h} {qty} {unit_s} {color_s} {item_s} bhej do {urg}",
        f"{h} pls {qty}{unit_s} {item_s} ({color_s}) pack karwa dena",
        f"Order confirm: {qty} {unit_s} {item_s} {color_s} shade me dispatch krna {urg}",
        f"Aaj ke transport me {qty} {unit_s} {color_s} {item_s} dalwa do {h}",
        f"Bhai mere liye {item_s} {color_s} ka {qty} {unit_s} nikal do",
    ]
    return rng.choice(templates), {
        "item": item,
        "quantity": qty,
        "unit": unit,
        "color": color,
        "intent": "order",
    }


def _gen_family_2(rng: random.Random) -> tuple[str, dict[str, Any]]:
    """Family 2: Price / rate enquiries."""
    item, item_s, color, color_s, qty, unit, unit_s = _sample_entity(rng)
    h = rng.choice(HONORIFICS)
    include_qty = rng.random() < 0.65
    if include_qty:
        templates = [
            f"{h} {qty} {unit_s} {color_s} {item_s} ka best rate kya lagega?",
            f"{item_s} {color_s} me {qty} {unit_s} lena h, final bhav batao",
            f"Plz share rate for {qty} {unit_s} {item_s} ({color_s})",
            f"Rate check: {qty}{unit_s} {color_s} {item_s} kitne me padega {h}?",
        ]
        target_qty, target_unit = qty, unit
    else:
        templates = [
            f"{h} {color_s} {item_s} ka rate kya chal rha hai abhi?",
            f"Aaj ka bhav bhejna {item_s} {color_s} shade ka",
            f"{item_s} ({color_s}) per {unit_s} kya rate doge?",
        ]
        target_qty, target_unit = None, None
    return rng.choice(templates), {
        "item": item,
        "quantity": target_qty,
        "unit": target_unit,
        "color": color,
        "intent": "price_check",
    }


def _gen_family_3(rng: random.Random) -> tuple[str, dict[str, Any]]:
    """Family 3: Ready stock / availability enquiries."""
    item, item_s, color, color_s, qty, unit, unit_s = _sample_entity(rng)
    h = rng.choice(HONORIFICS)
    include_qty = rng.random() < 0.7
    if include_qty:
        templates = [
            f"{h} {color_s} {item_s} {qty} {unit_s} ready stock hai kya?",
            f"Stock check: {qty} {unit_s} {item_s} {color_s} available milega?",
            f"Kya {qty}{unit_s} {color_s} {item_s} godown me pada hai abhi?",
            f"{item_s} {color_s} {qty} {unit_s} turant mil jayega kya {h}?",
        ]
        target_qty, target_unit = qty, unit
    else:
        templates = [
            f"{h} {item_s} {color_s} shade me ready hai kya?",
            f"Aapke paas {color_s} {item_s} stock me milega?",
            f"{item_s} ({color_s}) abhi available h kya?",
        ]
        target_qty, target_unit = None, None
    return rng.choice(templates), {
        "item": item,
        "quantity": target_qty,
        "unit": target_unit,
        "color": color,
        "intent": "availability",
    }


def _gen_family_4(rng: random.Random, intent: str) -> tuple[str, dict[str, Any]]:
    """Family 4: Multi-line / structured SMS shorthand."""
    item, item_s, color, color_s, qty, unit, unit_s = _sample_entity(rng)
    if intent == "order":
        templates = [
            f"Item: {item_s}\nClr: {color_s}\nQty: {qty} {unit_s}\nBhej dena aaj",
            f"need {qty}{unit_s} {item_s} - {color_s} - confirm order",
            f"PO:\nFabric - {item_s}\nShade - {color_s}\nQty - {qty} {unit_s}\nDispatch ASAP",
        ]
    elif intent == "price_check":
        templates = [
            f"Item: {item_s}\nClr: {color_s}\nQty: {qty} {unit_s}\nRate bhejo pls",
            f"quote req - {item_s} - {color_s} - {qty}{unit_s}",
            f"Rate chahiye:\n{item_s} / {color_s} / {qty} {unit_s}",
        ]
    else:
        templates = [
            f"Item: {item_s}\nClr: {color_s}\nQty: {qty} {unit_s}\nStock chk krke batao",
            f"avail? {item_s} - {color_s} - {qty} {unit_s}",
            f"Check stock:\nFabric: {item_s}\nColor: {color_s}\nQty: {qty}{unit_s}",
        ]
    return rng.choice(templates), {
        "item": item,
        "quantity": qty,
        "unit": unit,
        "color": color,
        "intent": intent,
    }


def _gen_family_5(rng: random.Random, intent: str) -> tuple[str, dict[str, Any]]:
    """Family 5: Heavy Hinglish color words + unit slang/typos."""
    item = rng.choice(list(ITEMS.keys()))
    item_s = rng.choice(ITEMS[item])
    color = rng.choice(list(HINGLISH_COLORS.keys()))
    color_s = rng.choice(HINGLISH_COLORS[color])
    unit = rng.choice(ALLOWED_UNITS)
    unit_s = rng.choice(UNITS[unit][1:])  # always non-canonical surface unit
    qty = rng.choice(UNIT_QUANTITIES[unit])
    h = rng.choice(HONORIFICS)

    if intent == "order":
        templates = [
            f"{h} {color_s} colour ka {item_s} {qty} {unit_s} lagwa do",
            f"Mujhe {qty} {unit_s} {item_s} {color_s} rang me chahiye, bhej dena",
            f"{item_s} {color_s} wala {qty} {unit_s} parcel krdo {h}",
        ]
    elif intent == "price_check":
        templates = [
            f"{h} {color_s} {item_s} {qty} {unit_s} ka daam kya lagayega?",
            f"{item_s} {color_s} me {qty} {unit_s} chahiye, bhav kya padega?",
            f"Batao {qty} {unit_s} {color_s} {item_s} kitne rs {unit_s} doge",
        ]
    else:
        templates = [
            f"{h} {color_s} {item_s} {qty} {unit_s} maal ready milega kya?",
            f"{qty} {unit_s} {color_s} rang ka {item_s} stock me h na?",
            f"Kya {item_s} {color_s} shade {qty} {unit_s} turant mil skta h?",
        ]
    return rng.choice(templates), {
        "item": item,
        "quantity": qty,
        "unit": unit,
        "color": color,
        "intent": intent,
    }


def _gen_family_6(rng: random.Random, intent: str) -> tuple[str, dict[str, Any]]:
    """Family 6: Conditional / repeat / follow-up messages."""
    item, item_s, color, color_s, qty, unit, unit_s = _sample_entity(rng)
    h = rng.choice(HONORIFICS)
    city = rng.choice(CITIES)
    rate_hint = rng.choice([75, 90, 110, 135, 160, 210])

    if intent == "order":
        templates = [
            f"{h} pichli baar wala {color_s} {item_s} {qty} {unit_s} repeat krdo",
            f"Agar {color_s} {item_s} ready h to {qty} {unit_s} {city} bhej do",
            f"Rate {rate_hint} ke aaspaas ho to {qty} {unit_s} {item_s} {color_s} book kr lena",
        ]
    else:
        templates = [
            f"Pichle lot jaisa {qty} {unit_s} {color_s} {item_s} abhi kis rate me doge?",
            f"{city} delivery ke saath {qty} {unit_s} {item_s} ({color_s}) ka rate kya padega?",
            f"Bulk {qty} {unit_s} {color_s} {item_s} lene par kuch discount rate milega {h}?",
        ]
    return rng.choice(templates), {
        "item": item,
        "quantity": qty,
        "unit": unit,
        "color": color,
        "intent": intent,
    }


def _gen_family_7(rng: random.Random, intent: str) -> tuple[str, dict[str, Any]]:
    """Family 7: Partial / missing-field messages (intentional nulls)."""
    item, item_s, color, color_s, qty, unit, unit_s = _sample_entity(rng)
    h = rng.choice(HONORIFICS)
    mode = rng.choice(["no_color", "no_qty", "no_color_no_qty"])

    if intent == "order":
        # Orders usually have qty/unit, so drop color
        templates = [
            f"{h} {qty} {unit_s} {item_s} bhej do, mixed shades chalenge",
            f"{qty} {unit_s} {item_s} pack krna RFD / grey lot me",
            f"Urgent {qty}{unit_s} {item_s} dispatch krwana h {h}",
        ]
        return rng.choice(templates), {
            "item": item,
            "quantity": qty,
            "unit": unit,
            "color": None,
            "intent": "order",
        }

    if mode == "no_color":
        if intent == "price_check":
            txt = rng.choice([
                f"{h} {qty} {unit_s} {item_s} ka kya rate doge?",
                f"{item_s} {qty} {unit_s} lena hai, rate batao",
            ])
        else:
            txt = rng.choice([
                f"{qty} {unit_s} {item_s} ready stock h kya {h}?",
                f"{item_s} {qty}{unit_s} mil jayega aaj?",
            ])
        return txt, {
            "item": item,
            "quantity": qty,
            "unit": unit,
            "color": None,
            "intent": intent,
        }

    if mode == "no_qty":
        if intent == "price_check":
            txt = rng.choice([
                f"{h} {color_s} {item_s} ka rate kya chal rha?",
                f"Rate pls: {item_s} ({color_s})",
            ])
        else:
            txt = rng.choice([
                f"{color_s} {item_s} stock me h kya {h}?",
                f"Kya {item_s} {color_s} mil jayega?",
            ])
        return txt, {
            "item": item,
            "quantity": None,
            "unit": None,
            "color": color,
            "intent": intent,
        }

    # no_color_no_qty
    if intent == "price_check":
        txt = rng.choice([
            f"{h} {item_s} ka latest rate bhejna",
            f"Bhai {item_s} kis bhav me chal rha hai aajkal?",
        ])
    else:
        txt = rng.choice([
            f"{h} {item_s} ka fresh stock aaya hai kya?",
            f"{item_s} available hai aapke paas?",
        ])
    return txt, {
        "item": item,
        "quantity": None,
        "unit": None,
        "color": None,
        "intent": intent,
    }


def _gen_family_8(rng: random.Random) -> tuple[str, dict[str, Any]]:
    """Family 8: Non-order general B2B chatter (intent = 'other')."""
    item, item_s, color, color_s, _, _, _ = _sample_entity(rng)
    h = rng.choice(HONORIFICS)
    city = rng.choice(CITIES)
    variant = rng.choice(["pure_chatter", "pure_chatter", "with_item", "with_item_color"])

    if variant == "pure_chatter":
        templates = [
            f"{h} kal wale dispatch ka bilty / LR number bhej do",
            f"Payment NEFT kr diya hai {h}, account check kr lena",
            f"Naye season ka digital catalogue PDF whatsapp krna pls",
            f"{h} free hoke call back krna ek zaruri baat krni hai",
            f"GST invoice aur e-way bill bhej do pichle maal ka",
            f"Shop kab khulegi kal? {city} se party aa rahi hai",
            f"Account ledger statement bhej do March closing ke liye",
            f"Aapka godown address aur location pin share krna {h}",
        ]
        return rng.choice(templates), {
            "item": None,
            "quantity": None,
            "unit": None,
            "color": None,
            "intent": "other",
        }
    if variant == "with_item":
        templates = [
            f"{h} {item_s} ka shade card courier kr dena",
            f"{item_s} ka sample swatch bhej do quality dekhni hai",
            f"Pichle {item_s} lot me thoda shrinkage issue aaya tha",
        ]
        return rng.choice(templates), {
            "item": item,
            "quantity": None,
            "unit": None,
            "color": None,
            "intent": "other",
        }
    templates = [
        f"{h} {color_s} {item_s} ka cutting sample whatsapp photo bhejo",
        f"Jo {color_s} {item_s} bheja tha usme shade difference lag rha hai",
    ]
    return rng.choice(templates), {
        "item": item,
        "quantity": None,
        "unit": None,
        "color": color,
        "intent": "other",
    }


def _gen_family_9(rng: random.Random, intent: str) -> tuple[str, dict[str, Any]]:
    """Family 9 (UNSEEN TEST): Conversational voice-note style Hinglish."""
    item, item_s, color, color_s, qty, unit, unit_s = _sample_entity(rng)
    city = rng.choice(CITIES)
    if intent == "order":
        templates = [
            f"Suno ji, {city} party ke liye {qty} {unit_s} {item_s} {color_s} nikalwana tha",
            f"Haanji {color_s} wala {item_s} {qty} {unit_s} final samjho, gaadi me rakhwa dena",
            f"Dekho {qty} {unit_s} {color_s} {item_s} chahiye hoga humko Monday delivery ke liye",
        ]
        return rng.choice(templates), {
            "item": item,
            "quantity": qty,
            "unit": unit,
            "color": color,
            "intent": "order",
        }
    if intent == "price_check":
        templates = [
            f"Arre {item_s} me {color_s} shade {qty} {unit_s} ka kya lagayenge bhai",
            f"Ek baat batao {color_s} {item_s} {qty} {unit_s} lene pe rate kahan tak aayega",
            f"Bhaiya {item_s} {color_s} wala aaj kis rate par khul rha hai market me",
        ]
        chosen = rng.choice(templates)
        include_q = str(qty) in chosen
        return chosen, {
            "item": item,
            "quantity": qty if include_q else None,
            "unit": unit if include_q else None,
            "color": color,
            "intent": "price_check",
        }
    if intent == "availability":
        templates = [
            f"Transport me dalwane se pehle batao {color_s} {item_s} {qty} {unit_s} hai na",
            f"Abhi godown check krke batana {item_s} {color_s} ready mil payega kya",
        ]
        chosen = rng.choice(templates)
        include_q = str(qty) in chosen
        return chosen, {
            "item": item,
            "quantity": qty if include_q else None,
            "unit": unit if include_q else None,
            "color": color,
            "intent": "availability",
        }
    templates = [
        f"Suno {city} transport wale ne abhi tak bilty upload nahi ki hai zara dekhna",
        f"Kal jo {color_s} {item_s} ka swatch dikhaya tha uska photo firse bhejna",
    ]
    chosen = rng.choice(templates)
    if "swatch" in chosen:
        return chosen, {
            "item": item,
            "quantity": None,
            "unit": None,
            "color": color,
            "intent": "other",
        }
    return chosen, {
        "item": None,
        "quantity": None,
        "unit": None,
        "color": None,
        "intent": "other",
    }


def _gen_family_10(rng: random.Random, intent: str) -> tuple[str, dict[str, Any]]:
    """Family 10 (UNSEEN TEST): Compact bracketed / piped shorthand pings."""
    item, item_s, color, color_s, qty, unit, unit_s = _sample_entity(rng)
    if intent == "order":
        templates = [
            f"[{item_s} / {color_s}] -> {qty} {unit_s} confirm krna",
            f"BOOK >> {qty}{unit_s} | {color_s} | {item_s}",
            f"Dispatch ping: ({item_s}) {color_s} x {qty} {unit_s}",
        ]
        return rng.choice(templates), {
            "item": item,
            "quantity": qty,
            "unit": unit,
            "color": color,
            "intent": "order",
        }
    if intent == "price_check":
        templates = [
            f"Plz quote >> {item_s} ({color_s}) approx {qty} {unit_s}",
            f"RATE? [{item_s} | {color_s} | {qty}{unit_s}]",
        ]
        return rng.choice(templates), {
            "item": item,
            "quantity": qty,
            "unit": unit,
            "color": color,
            "intent": "price_check",
        }
    if intent == "availability":
        templates = [
            f"Chk stock: {item_s} | {color_s} | {qty}{unit_s}",
            f"AVAIL? [{color_s} {item_s}] qty ~ {qty} {unit_s}",
            f"Ready? ({item_s}) -> {qty} {unit_s} [any shade]",
        ]
        chosen = rng.choice(templates)
        return chosen, {
            "item": item,
            "quantity": qty,
            "unit": unit,
            "color": None if "any shade" in chosen else color,
            "intent": "availability",
        }
    templates = [
        f"[Sample req] {item_s} ({color_s}) shade card courier krna",
        f"PING >> Aaj ka pending ledger balance bhejna bhai",
    ]
    chosen = rng.choice(templates)
    if "Sample req" in chosen:
        return chosen, {
            "item": item,
            "quantity": None,
            "unit": None,
            "color": color,
            "intent": "other",
        }
    return chosen, {
        "item": None,
        "quantity": None,
        "unit": None,
        "color": None,
        "intent": "other",
    }


def _validate_target(target: dict[str, Any]) -> None:
    assert tuple(target.keys()) == SCHEMA_KEYS, f"Bad keys: {target.keys()}"
    item = target["item"]
    qty = target["quantity"]
    unit = target["unit"]
    color = target["color"]
    intent = target["intent"]

    assert item is None or (isinstance(item, str) and item == item.strip().lower() and item != "")
    assert qty is None or (isinstance(qty, int) and not isinstance(qty, bool) and qty > 0)
    assert unit is None or unit in ALLOWED_UNITS
    assert color is None or (isinstance(color, str) and color == color.strip().lower() and color != "")
    assert intent in ALLOWED_INTENTS
    if qty is None:
        assert unit is None, "unit must be null when quantity is null"
    if unit is None:
        assert qty is None, "quantity must be null when unit is null"


def _sample_unique(
    rng: random.Random,
    seen_inputs: set[str],
    generator_fn,
    family: int,
    family_name: str,
    prefix: str,
    start_idx: int,
    count: int,
    intents: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    idx = start_idx
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 50:
            raise RuntimeError(f"Could not generate {count} unique rows for family {family}")
        if intents is not None:
            intent = intents[len(rows)]
            text, tgt = generator_fn(rng, intent)
        else:
            text, tgt = generator_fn(rng)
        if text in seen_inputs:
            continue
        _validate_target(tgt)
        seen_inputs.add(text)
        rows.append(
            _make_record(
                record_id=f"{prefix}_{idx:03d}",
                family=family,
                family_name=family_name,
                text=text,
                **tgt,
            )
        )
        idx += 1
    return rows


def generate_datasets(output_dir: Path, seed: int = SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    seen_inputs: set[str] = set()

    train_plan: list[tuple[int, str, Any, int, list[str] | None]] = [
        (1, "direct_order_hinglish", _gen_family_1, 23, None),
        (2, "price_enquiry_hinglish", _gen_family_2, 23, None),
        (3, "stock_availability_hinglish", _gen_family_3, 23, None),
        (
            4,
            "multiline_sms_shorthand",
            _gen_family_4,
            22,
            ["order"] * 8 + ["price_check"] * 7 + ["availability"] * 7,
        ),
        (
            5,
            "hinglish_color_unit_slang",
            _gen_family_5,
            23,
            ["order"] * 9 + ["price_check"] * 7 + ["availability"] * 7,
        ),
        (
            6,
            "conditional_followup",
            _gen_family_6,
            22,
            ["order"] * 14 + ["price_check"] * 8,
        ),
        (
            7,
            "partial_null_fields",
            _gen_family_7,
            22,
            ["order"] * 6 + ["price_check"] * 8 + ["availability"] * 8,
        ),
        (8, "general_b2b_other", _gen_family_8, 22, None),
    ]

    train_rows: list[dict[str, Any]] = []
    for fam, fam_name, fn, count, intents in train_plan:
        if intents is not None:
            rng.shuffle(intents)
        batch = _sample_unique(
            rng=rng,
            seen_inputs=seen_inputs,
            generator_fn=fn,
            family=fam,
            family_name=fam_name,
            prefix="train",
            start_idx=len(train_rows) + 1,
            count=count,
            intents=intents,
        )
        train_rows.extend(batch)

    rng.shuffle(train_rows)
    for i, row in enumerate(train_rows, start=1):
        row["id"] = f"train_{i:03d}"

    test_plan: list[tuple[int, str, Any, int, list[str]]] = [
        (
            9,
            "unseen_voicenote_hinglish",
            _gen_family_9,
            10,
            ["order"] * 3 + ["price_check"] * 3 + ["availability"] * 2 + ["other"] * 2,
        ),
        (
            10,
            "unseen_compact_bracketed",
            _gen_family_10,
            10,
            ["order"] * 3 + ["price_check"] * 2 + ["availability"] * 3 + ["other"] * 2,
        ),
    ]

    test_rows: list[dict[str, Any]] = []
    for fam, fam_name, fn, count, intents in test_plan:
        rng.shuffle(intents)
        batch = _sample_unique(
            rng=rng,
            seen_inputs=seen_inputs,
            generator_fn=fn,
            family=fam,
            family_name=fam_name,
            prefix="test",
            start_idx=len(test_rows) + 1,
            count=count,
            intents=intents,
        )
        test_rows.extend(batch)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_180.jsonl"
    test_path = output_dir / "test_20.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with test_path.open("w", encoding="utf-8") as f:
        for row in test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return train_rows, test_rows


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    train_rows, test_rows = generate_datasets(data_dir)
    print(f"Generated {len(train_rows)} train rows -> {data_dir / 'train_180.jsonl'}")
    print(f"Generated {len(test_rows)} test rows  -> {data_dir / 'test_20.jsonl'}")


if __name__ == "__main__":
    main()
