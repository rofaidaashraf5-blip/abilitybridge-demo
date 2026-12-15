"""Arabic names for the COCO classes and the Arabic narration sentence.

Ported from the dashboard script of the AbilityBridge-AI project
(`frontend/app.js`: `arabicObjectNames` and `describeObjects`) so the demo
describes detected objects in the same words as the original app.
"""
from __future__ import annotations

ARABIC_OBJECT_NAMES = {
    "person": "شخص",
    "bicycle": "دراجة",
    "car": "سيارة",
    "motorcycle": "دراجة نارية",
    "sports ball": "كرة رياضية",
    "frisbee": "قرص طائر",
    "skis": "زلاجات",
    "snowboard": "لوح تزلج على الثلج",
    "kite": "طائرة ورقية",
    "baseball bat": "مضرب بيسبول",
    "baseball glove": "قفاز بيسبول",
    "skateboard": "لوح تزلج",
    "surfboard": "لوح ركوب الأمواج",
    "tennis racket": "مضرب تنس",
    "parking meter": "عداد انتظار السيارات",
    "airplane": "طائرة",
    "bus": "أتوبيس",
    "train": "قطار",
    "truck": "شاحنة",
    "boat": "قارب",
    "traffic light": "إشارة مرور",
    "fire hydrant": "صنبور إطفاء",
    "stop sign": "علامة توقف",
    "bench": "مقعد",
    "bird": "طائر",
    "cat": "قطة",
    "dog": "كلب",
    "horse": "حصان",
    "sheep": "خروف",
    "cow": "بقرة",
    "elephant": "فيل",
    "bear": "دب",
    "zebra": "حمار وحشي",
    "giraffe": "زرافة",
    "backpack": "حقيبة ظهر",
    "umbrella": "مظلة",
    "handbag": "حقيبة يد",
    "tie": "رابطة عنق",
    "suitcase": "حقيبة سفر",
    "bottle": "زجاجة",
    "wine glass": "كأس",
    "cup": "كوب",
    "fork": "شوكة",
    "knife": "سكين",
    "spoon": "ملعقة",
    "bowl": "وعاء",
    "banana": "موزة",
    "apple": "تفاحة",
    "sandwich": "شطيرة",
    "orange": "برتقالة",
    "broccoli": "بروكلي",
    "carrot": "جزرة",
    "hot dog": "هوت دوج",
    "pizza": "بيتزا",
    "donut": "دونات",
    "cake": "كعكة",
    "chair": "كرسي",
    "couch": "أريكة",
    "potted plant": "نبات في أصيص",
    "bed": "سرير",
    "dining table": "طاولة طعام",
    "toilet": "مرحاض",
    "tv": "تلفاز",
    "laptop": "حاسوب محمول",
    "mouse": "فأرة",
    "remote": "جهاز تحكم",
    "keyboard": "لوحة مفاتيح",
    "cell phone": "هاتف محمول",
    "microwave": "ميكروويف",
    "oven": "فرن",
    "toaster": "محمصة",
    "sink": "حوض",
    "refrigerator": "ثلاجة",
    "book": "كتاب",
    "clock": "ساعة",
    "vase": "مزهرية",
    "scissors": "مقص",
    "teddy bear": "دبدوب",
    "hair drier": "مجفف شعر",
    "toothbrush": "فرشاة أسنان",
    "wallet": "محفظة",
    "eyeglasses": "نظارة",
    "glasses": "نظارة",
    "medicine box": "علبة دواء",
    "remote control": "ريموت كنترول",
    "keys": "مفاتيح",
    "key": "مفتاح",
    "watch": "ساعة يد",
    "tablet": "جهاز لوحي",
    "charger": "شاحن",
    "headphones": "سماعة رأس",
    "earbuds": "سماعات أذن",
    "power bank": "بطارية متنقلة",
    "computer monitor": "شاشة كمبيوتر",
    "monitor": "شاشة",
}

NO_OBJECTS = "لم أتمكن من التعرّف على أشياء واضحة في المشهد."


def describe_objects(detections) -> str:
    """Build the Arabic sentence for a list of detections (same wording as the original app)."""
    counts: dict[str, dict] = {}
    for item in detections:
        label = str(item.get("label", "")).strip()
        key = label.lower()
        if not key:
            continue
        entry = counts.get(key)
        if entry is None:
            entry = {"name": ARABIC_OBJECT_NAMES.get(key, label), "count": 0}
            counts[key] = entry
        entry["count"] += 1

    if not counts:
        return NO_OBJECTS

    phrases = []
    for key in sorted(counts)[:12]:
        entry = counts[key]
        count = entry["count"]
        name = entry["name"]
        if key == "person":
            if count == 1:
                phrases.append("شخصًا واحدًا")
            elif count == 2:
                phrases.append("شخصين")
            else:
                phrases.append(f"{count} أشخاص" if count <= 10 else f"{count} شخصًا")
        else:
            phrases.append(name if count == 1 else f"{count} من {name}")
    return "أرى أمامك " + "، ".join(phrases) + "."
