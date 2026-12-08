# Jargon Slayer SLM Evaluation Report

| Metric | Base | LoRA | Delta |
| --- | ---: | ---: | ---: |
| **Exact Match** | 0.00% (0/20) | 75.00% (15/20) | +75.00% |
| Valid JSON | 15.00% | 100.00% | +85.00% |
| Exact Keys | 15.00% | 100.00% | +85.00% |
| Field: `item` | 5.00% | 95.00% | +90.00% |
| Field: `quantity` | 15.00% | 100.00% | +85.00% |
| Field: `unit` | 10.00% | 100.00% | +90.00% |
| Field: `color` | 15.00% | 85.00% | +70.00% |
| Field: `intent` | 5.00% | 90.00% | +85.00% |

## Error Diff Summary
- Both Passed: **0**
- LoRA Wins: **15**
- Regressions: **0**
- Both Failed: **5**

### LoRA Wins (15)
- **test_002**: `Arre rayon 14kg me blk shade 15 rls ka kya lagayenge bhai`
  - Gold: `{"item": "rayon 14kg", "quantity": 15, "unit": "rolls", "color": "black", "intent": "price_check"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "rayon",
  "quantity": 14,
  "unit": "kg",
  "color": "blk",
  "intent": "order"
}
````
  - LoRA (`ok`): `{"item": "rayon 14kg", "quantity": 15, "unit": "rolls", "color": "black", "intent": "price_check"}`
- **test_003**: `Bhaiya jorjet silk grey wala aaj kis rate par khul rha hai market me`
  - Gold: `{"item": "silk georgette", "quantity": null, "unit": null, "color": "grey", "intent": "price_check"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "jorjet",
  "quantity": null,
  "unit": "pcs",
  "color": "grey",
  "intent": "price_check"
}
````
  - LoRA (`ok`): `{"item": "silk georgette", "quantity": null, "unit": null, "color": "grey", "intent": "price_check"}`
- **test_004**: `Suno ji, Jaipur party ke liye 400 mtrs khadi gulabi nikalwana tha`
  - Gold: `{"item": "khadi cotton", "quantity": 400, "unit": "m", "color": "pink", "intent": "order"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "khadi gulabi",
  "quantity": 400,
  "unit": "m",
  "color": null,
  "intent": "order"
}
````
  - LoRA (`ok`): `{"item": "khadi cotton", "quantity": 400, "unit": "m", "color": "pink", "intent": "order"}`
- **test_005**: `Dekho 600 meters baby pink terry fabric chahiye hoga humko Monday delivery ke liye`
  - Gold: `{"item": "terry cotton", "quantity": 600, "unit": "m", "color": "pink", "intent": "order"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "baby pink terry fabric",
  "quantity": 600,
  "unit": "m",
  "color": "pink",
  "intent": "order"
}
````
  - LoRA (`ok`): `{"item": "terry cotton", "quantity": 600, "unit": "m", "color": "pink", "intent": "order"}`
- **test_006**: `Bhaiya polyester crepe peach wala aaj kis rate par khul rha hai market me`
  - Gold: `{"item": "polyester crepe", "quantity": null, "unit": null, "color": "peach", "intent": "price_check"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "polyester crepe peach",
  "quantity": null,
  "unit": null,
  "color": "peach",
  "intent": "price_check"
}
````
  - LoRA (`ok`): `{"item": "polyester crepe", "quantity": null, "unit": null, "color": "peach", "intent": "price_check"}`
- **test_008**: `Transport me dalwane se pehle batao ylw terry fabric 10 pieces hai na`
  - Gold: `{"item": "terry cotton", "quantity": 10, "unit": "pcs", "color": "yellow", "intent": "availability"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "terry fabric",
  "quantity": 10,
  "unit": "pcs",
  "color": null,
  "intent": "order"
}
````
  - LoRA (`ok`): `{"item": "terry cotton", "quantity": 10, "unit": "pcs", "color": "yellow", "intent": "availability"}`
- **test_010**: `Haanji biscuit wala silk chanderi 5 rls final samjho, gaadi me rakhwa dena`
  - Gold: `{"item": "chanderi silk", "quantity": 5, "unit": "rolls", "color": "beige", "intent": "order"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "silk chanderi",
  "quantity": 5,
  "unit": "rls",
  "color": null,
  "intent": "order"
}
````
  - LoRA (`ok`): `{"item": "chanderi silk", "quantity": 5, "unit": "rolls", "color": "beige", "intent": "order"}`
- **test_011**: `Dispatch ping: (twill) dark green x 1000 meters`
  - Gold: `{"item": "twill cotton", "quantity": 1000, "unit": "m", "color": "emerald green", "intent": "order"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "twill",
  "quantity": 1000,
  "unit": "m",
  "color": "dark green",
  "intent": "order"
}
````
  - LoRA (`ok`): `{"item": "twill cotton", "quantity": 1000, "unit": "m", "color": "emerald green", "intent": "order"}`
- **test_013**: `[Sample req] polyviscose (firozi) shade card courier krna`
  - Gold: `{"item": "poly viscose", "quantity": null, "unit": null, "color": "sky blue", "intent": "other"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "polyviscose",
  "quantity": null,
  "unit": null,
  "color": "shade card",
  "intent": "other"
}
````
  - LoRA (`ok`): `{"item": "poly viscose", "quantity": null, "unit": null, "color": "sky blue", "intent": "other"}`
- **test_014**: `Chk stock: malmal | red | 30pc`
  - Gold: `{"item": "muslin cotton", "quantity": 30, "unit": "pcs", "color": "red", "intent": "availability"}`
  - Base (`item: expected 'muslin cotton', got 'malmal'`): `{
  "item": "malmal",
  "quantity": 30,
  "unit": "pcs",
  "color": "red",
  "intent": "availability"
}`
  - LoRA (`ok`): `{"item": "muslin cotton", "quantity": 30, "unit": "pcs", "color": "red", "intent": "availability"}`
- **test_016**: `AVAIL? [mehroon silk georgette] qty ~ 12 thn`
  - Gold: `{"item": "silk georgette", "quantity": 12, "unit": "than", "color": "maroon", "intent": "availability"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "mehroon silk georgette",
  "quantity": 12,
  "unit": "thn",
  "color": null,
  "intent": "availability"
}
````
  - LoRA (`ok`): `{"item": "silk georgette", "quantity": 12, "unit": "than", "color": "maroon", "intent": "availability"}`
- **test_017**: `Dispatch ping: (chanderi) black x 150 pc`
  - Gold: `{"item": "chanderi silk", "quantity": 150, "unit": "pcs", "color": "black", "intent": "order"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "black",
  "quantity": 150,
  "unit": "pcs",
  "color": null,
  "intent": "order"
}
````
  - LoRA (`ok`): `{"item": "chanderi silk", "quantity": 150, "unit": "pcs", "color": "black", "intent": "order"}`
- **test_018**: `RATE? [14kg rayon | mustard | 1500meter]`
  - Gold: `{"item": "rayon 14kg", "quantity": 1500, "unit": "m", "color": "mustard", "intent": "price_check"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "rayon",
  "quantity": 14,
  "unit": "kg",
  "color": "mustard",
  "intent": "price_check"
}
````
  - LoRA (`ok`): `{"item": "rayon 14kg", "quantity": 1500, "unit": "m", "color": "mustard", "intent": "price_check"}`
- **test_019**: `RATE? [kambric | black | 8rolls]`
  - Gold: `{"item": "cambric cotton", "quantity": 8, "unit": "rolls", "color": "black", "intent": "price_check"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "kambric",
  "quantity": 8,
  "unit": "rolls",
  "color": "black",
  "intent": "price_check"
}
````
  - LoRA (`ok`): `{"item": "cambric cotton", "quantity": 8, "unit": "rolls", "color": "black", "intent": "price_check"}`
- **test_020**: `[Sample req] organza net (peach) shade card courier krna`
  - Gold: `{"item": "organza", "quantity": null, "unit": null, "color": "peach", "intent": "other"}`
  - Base (`unit: expected null, got 'card', intent: expected 'other', got 'order'`): `{
  "item": "organza",
  "quantity": null,
  "unit": "card",
  "color": "peach",
  "intent": "order"
}`
  - LoRA (`ok`): `{"item": "organza", "quantity": null, "unit": null, "color": "peach", "intent": "other"}`

### Regressions (0)

### Both Failed (5)
- **test_001**: `Kal jo slaty cotton jersey ka swatch dikhaya tha uska photo firse bhejna`
  - Gold: `{"item": "jersey knit", "quantity": null, "unit": null, "color": "grey", "intent": "other"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "slaty cotton jersey",
  "quantity": null,
  "unit": null,
  "color": null,
  "intent": "other"
}
````
  - LoRA (`color: expected 'grey', got 'sky blue'`): `{"item": "jersey knit", "quantity": null, "unit": null, "color": "sky blue", "intent": "other"}`
- **test_007**: `Suno Delhi transport wale ne abhi tak bilty upload nahi ki hai zara dekhna`
  - Gold: `{"item": null, "quantity": null, "unit": null, "color": null, "intent": "other"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": null,
  "quantity": null,
  "unit": null,
  "color": null,
  "intent": "other"
}
````
  - LoRA (`item: expected null, got 'polyester georgette', color: expected null, got 'yellow'`): `{"item": "polyester georgette", "quantity": null, "unit": null, "color": "yellow", "intent": "other"}`
- **test_009**: `Abhi godown check krke batana linen slub fabric slaty ready mil payega kya`
  - Gold: `{"item": "linen slub", "quantity": null, "unit": null, "color": "grey", "intent": "availability"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "linen slub fabric",
  "quantity": null,
  "unit": null,
  "color": null,
  "intent": "availability"
}
````
  - LoRA (`color: expected 'grey', got 'slate blue'`): `{"item": "linen slub", "quantity": null, "unit": null, "color": "slate blue", "intent": "availability"}`
- **test_012**: `Ready? (knit jersey) -> 6 rolls [any shade]`
  - Gold: `{"item": "jersey knit", "quantity": 6, "unit": "rolls", "color": null, "intent": "availability"}`
  - Base (`item: expected 'jersey knit', got 'knit jersey', intent: expected 'availability', got 'order'`): `{
  "item": "knit jersey",
  "quantity": 6,
  "unit": "rolls",
  "color": null,
  "intent": "order"
}`
  - LoRA (`intent: expected 'availability', got 'order'`): `{"item": "jersey knit", "quantity": 6, "unit": "rolls", "color": null, "intent": "order"}`
- **test_015**: `[poly crepe / black] -> 30 thans confirm krna`
  - Gold: `{"item": "polyester crepe", "quantity": 30, "unit": "than", "color": "black", "intent": "order"}`
  - Base (`invalid_json: Expecting value: line 1 column 1 (char 0)`): ````json
{
  "item": "poly crepe",
  "quantity": 30,
  "unit": "thans",
  "color": null,
  "intent": "order"
}
````
  - LoRA (`intent: expected 'order', got 'availability'`): `{"item": "polyester crepe", "quantity": 30, "unit": "than", "color": "black", "intent": "availability"}`
