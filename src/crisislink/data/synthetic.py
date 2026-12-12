"""Synthetic Indian-language training messages (D52). TRAINING ONLY, never a test set.

The public training data is almost all English, so the urgency model rarely sees a help
request written in Kannada, Tamil or Hindi. This module fills slot templates (place,
number of people, need) to make labelled examples in:

- ``kn``: Kannada script; ``kn-Latn``: Kannada typed in English letters;
- ``ta``: Tamil script; ``hi``: Hindi (Devanagari).

About half are requests (actionable) and half are look-alike non-requests that mention the
same places, water and numbers: road and power reports, rescue-done reports, relief offers,
warnings, deaths reported, "we are safe", prayers and complaints. Without them the model
would learn "Kannada text = request".

Place names are real OpenStreetMap names of Bengaluru (Kannada, English) and Chennai (Tamil,
English). The templates were written by an AI assistant from general knowledge, without
reading the gold messages or their scenario cards, so the 61 human-written Kannada messages
stay an independent test. Phone numbers are random and fake.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from crisislink.common.config import Config

OUT = Path("synthetic") / "train_messages.csv"

# --------------------------------------------------------------------- Kannada script
KN = {
    "open": ["", "", "ದಯವಿಟ್ಟು ಸಹಾಯ ಮಾಡಿ. ", "ತುರ್ತು! ", "ಸಹಾಯ ಬೇಕು. ", "SOS: ", "ಯಾರಾದರೂ ಬೇಗ ಬನ್ನಿ. "],
    "loc": ["{place} ಏರಿಯಾದಲ್ಲಿ", "{place} ಹತ್ತಿರ", "{place} ಬಳಿ", "{place} ಮುಖ್ಯ ರಸ್ತೆ ಹತ್ತಿರ"],
    "who": ["{n} ಜನ", "ನಾವು {n} ಜನ", "ನಮ್ಮ ಕುಟುಂಬದ {n} ಜನ", "ನಾವು ಮೂವರು", "ನಾಲ್ಕು ಜನ", "ಐದು ಜನ"],
    "close": ["", "", " ದಯವಿಟ್ಟು ಬೇಗ", " 🙏", " ಪ್ಲೀಸ್", " ಫೋನ್: {phone}"],
    "request": {
        "rescue": [
            "{loc} ಮನೆಗೆ ನೀರು ನುಗ್ಗಿದೆ, {who} ಮಹಡಿ ಮೇಲೆ ಸಿಲುಕಿದ್ದೇವೆ. ದೋಣಿ ಕಳುಹಿಸಿ",
            "{loc} ನೀರು ಸೊಂಟದವರೆಗೆ ಬಂದಿದೆ, {who} ಹೊರಗೆ ಬರಲು ಆಗುತ್ತಿಲ್ಲ, ರಕ್ಷಿಸಿ",
            "{loc} ಅಪಾರ್ಟ್‌ಮೆಂಟ್ ನೆಲಮಹಡಿ ಮುಳುಗಿದೆ, {who} ಒಳಗೆ ಸಿಕ್ಕಿಕೊಂಡಿದ್ದೇವೆ",
            "{loc} ವೃದ್ಧರು ಮತ್ತು ಮಕ್ಕಳು ಸೇರಿ {who} ಟೆರೇಸ್ ಮೇಲೆ ಕಾಯುತ್ತಿದ್ದೇವೆ, ಬೇಗ ಬನ್ನಿ",
        ],
        "medical": [
            "{loc} ನನ್ನ ತಂದೆಗೆ ಉಸಿರಾಟದ ತೊಂದರೆ, ಆಂಬ್ಯುಲೆನ್ಸ್ ಬರಲು ರಸ್ತೆ ಇಲ್ಲ, ಸಹಾಯ ಮಾಡಿ",
            "{loc} ಗರ್ಭಿಣಿ ಮಹಿಳೆಗೆ ಹೆರಿಗೆ ನೋವು, ಆಸ್ಪತ್ರೆಗೆ ಕರೆದುಕೊಂಡು ಹೋಗಬೇಕು",
            "{loc} ಡಯಾಲಿಸಿಸ್ ರೋಗಿ ಇದ್ದಾರೆ, ಇಂದು ಆಸ್ಪತ್ರೆಗೆ ಹೋಗಲೇಬೇಕು, ದಾರಿ ಮುಳುಗಿದೆ",
            "{loc} ಅಜ್ಜಿಗೆ ಇನ್ಸುಲಿನ್ ಮುಗಿದಿದೆ, ಯಾರಾದರೂ ಔಷಧಿ ತಂದುಕೊಡಿ",
        ],
        "food_water": [
            "{loc} ಎರಡು ದಿನದಿಂದ ಊಟ ಇಲ್ಲ, {who} ಇದ್ದೇವೆ, ಆಹಾರ ಮತ್ತು ಕುಡಿಯುವ ನೀರು ಬೇಕು",
            "{loc} ಮಗುವಿಗೆ ಹಾಲು ಇಲ್ಲ, ಕುಡಿಯುವ ನೀರು ಕೂಡ ಮುಗಿದಿದೆ",
        ],
        "shelter": [
            "{loc} ಮನೆ ಪೂರ್ತಿ ಮುಳುಗಿದೆ, {who} ಇದ್ದೇವೆ, ಉಳಿಯಲು ಜಾಗ ಬೇಕು",
            "{loc} ಗೋಡೆ ಕುಸಿದಿದೆ, ರಾತ್ರಿ ಇರಲು ಸುರಕ್ಷಿತ ಜಾಗ ಎಲ್ಲಿದೆ? ಸಹಾಯ ಮಾಡಿ",
        ],
        "missing_person": [
            "ನನ್ನ ಅಣ್ಣ ನಿನ್ನೆಯಿಂದ {place} ಕಡೆ ಹೋಗಿದ್ದ, ಫೋನ್ ಸಿಗುತ್ತಿಲ್ಲ, ದಯವಿಟ್ಟು ಹುಡುಕಿ",
        ],
    },
    # (template, informative, category)
    "other": [
        ("{place} ರಸ್ತೆ ಜಲಾವೃತ, ವಾಹನ ಸಂಚಾರ ಸ್ಥಗಿತ", True, "infrastructure_damage"),
        ("{loc} ನಿನ್ನೆ ರಾತ್ರಿಯಿಂದ ಕರೆಂಟ್ ಇಲ್ಲ, ಬೆಸ್ಕಾಂ ಕೆಲಸ ನಡೆಯುತ್ತಿದೆ", True, "infrastructure_damage"),
        ("{place} ಕೆರೆ ಕೋಡಿ ಬಿದ್ದು ಹತ್ತಿರದ ರಸ್ತೆಗಳಿಗೆ ನೀರು ನುಗ್ಗಿದೆ", True, "infrastructure_damage"),
        ("{loc} ಎನ್‌ಡಿಆರ್‌ಎಫ್ ತಂಡ {n2} ಜನರನ್ನು ದೋಣಿಯಲ್ಲಿ ರಕ್ಷಿಸಿದೆ", True, "other"),
        ("{loc} ಸಿಲುಕಿದ್ದ ಎಲ್ಲರನ್ನೂ ಸುರಕ್ಷಿತವಾಗಿ ಸ್ಥಳಾಂತರಿಸಲಾಗಿದೆ", True, "other"),
        ("{place} ಸಮುದಾಯ ಭವನದಲ್ಲಿ ಉಚಿತ ಊಟ ಮತ್ತು ನೀರು ವಿತರಣೆ ನಡೆಯುತ್ತಿದೆ, ಅಗತ್ಯ ಇರುವವರು ಬನ್ನಿ", True, "other"),
        ("ನೆರೆ ಸಂತ್ರಸ್ತರಿಗೆ ಬಟ್ಟೆ ಮತ್ತು ಹೊದಿಕೆ ಸಂಗ್ರಹಿಸುತ್ತಿದ್ದೇವೆ, ದೇಣಿಗೆ ನೀಡಿ", True, "other"),
        ("ಮುಂದಿನ ಎರಡು ದಿನ ಭಾರಿ ಮಳೆ ಮುನ್ಸೂಚನೆ, ಅನಗತ್ಯವಾಗಿ ಹೊರಗೆ ಬರಬೇಡಿ", True, "other"),
        ("ಕೆರೆ ಹತ್ತಿರ ವಾಸಿಸುವವರು ಎಚ್ಚರದಿಂದಿರಿ, ನೀರಿನ ಮಟ್ಟ ಏರುತ್ತಿದೆ", True, "other"),
        ("ಮಳೆಗೆ ಗೋಡೆ ಕುಸಿದು {place} ಬಳಿ ಇಬ್ಬರು ಸಾವು", True, "medical"),
        ("ನಾವು {place} ಮನೆಯಿಂದ ಸುರಕ್ಷಿತವಾಗಿ ಹೊರಬಂದಿದ್ದೇವೆ, ಈಗ ಸಂಬಂಧಿಕರ ಮನೆಯಲ್ಲಿದ್ದೇವೆ, ಧನ್ಯವಾದಗಳು", True, "other"),
        ("ಎಲ್ಲರೂ ಸುರಕ್ಷಿತವಾಗಿರಿ, ದೇವರು ಕಾಪಾಡಲಿ 🙏", False, "other"),
        ("ನೆರೆ ಪೀಡಿತರಿಗಾಗಿ ಪ್ರಾರ್ಥಿಸುತ್ತೇನೆ", False, "other"),
        ("ಪ್ರತಿ ವರ್ಷ ಇದೇ ಕತೆ, ಬಿಬಿಎಂಪಿ ಏನು ಮಾಡುತ್ತಿದೆ?", False, "other"),
        ("{place} ಟ್ರಾಫಿಕ್ ನೋಡಿ ಸಾಕಾಯ್ತು, ಇವತ್ತು ಆಫೀಸ್‌ಗೆ ರಜೆ ಕೊಡಬೇಕಿತ್ತು", False, "other"),
    ],
}

# ------------------------------------------------------- Kannada in English letters
KN_LATN = {
    "open": ["", "", "pls help ", "urgent!! ", "SOS ", "help maadi "],
    "loc": ["{place} alli", "{place} hatra", "{place} main road hatra"],
    "who": ["{n} jana", "naavu {n} jana", "nam family {n} jana", "moovaru", "naalku jana"],
    "close": ["", "", " pls", " bega banni", " 🙏", " ph {phone}"],
    "request": {
        "rescue": [
            "{loc} manege neeru bandide, {who} first floor alli stuck agidivi, boat kalsi",
            "{loc} neeru tumba jasti, {who} horage barakke agta illa, rescue maadi",
            "{loc} apartment ground floor mulugide, {who} olage idivi, help maadi",
        ],
        "medical": [
            "{loc} nam appange usiru kashta, ambulance barakke road illa, help maadi",
            "{loc} pregnant lady ge delivery pain, hospital ge hogbeku urgent",
            "{loc} ajji ge insulin mugidide, yaradru medicine tandkodi",
        ],
        "food_water": [
            "{loc} 2 dina inda oota illa, {who} idivi, food and kudiyo neeru beku",
            "{loc} maguvige haalu illa, neeru kooda illa",
        ],
        "shelter": ["{loc} mane poorti mulugide, {who} idivi, irakke jaaga beku"],
        "missing_person": ["nam anna ninne inda {place} kade hogidda, phone sigtilla, hudki pls"],
    },
    "other": [
        ("{place} road full flood, traffic jam, aa kade hogbedi", True, "infrastructure_damage"),
        ("{loc} ninne rathri inda current illa", True, "infrastructure_damage"),
        ("{loc} NDRF team {n2} jana na boat alli rescue maadidaare", True, "other"),
        ("{place} community hall alli free oota neeru kodtidaare, beku andre banni", True, "other"),
        ("next 2 days heavy rain ante, manege iri, safe agiri", True, "other"),
        ("naavu {place} inda safe aagi horage bandidivi, thanks ellarigu", True, "other"),
        ("flood relief ge donation kodi, link bio alli", True, "other"),
        ("ella safe agiri, devru kaapadli 🙏", False, "other"),
        ("prati varsha ide kathe, BBMP enu maadtide?", False, "other"),
    ],
}

# ---------------------------------------------------------------------------- Tamil
TA = {
    "open": ["", "", "தயவுசெய்து உதவுங்கள். ", "அவசரம்! ", "உதவி தேவை. ", "SOS: "],
    "loc": ["{place} பகுதியில்", "{place} அருகில்", "{place} மெயின் ரோடு அருகே"],
    "who": ["{n} பேர்", "நாங்கள் {n} பேர்", "எங்கள் குடும்பத்தில் {n} பேர்", "மூன்று பேர்", "நான்கு பேர்"],
    "close": ["", "", " சீக்கிரம்", " 🙏", " ப்ளீஸ்", " போன்: {phone}"],
    "request": {
        "rescue": [
            "{loc} வீட்டுக்குள் தண்ணீர் புகுந்துவிட்டது, {who} மாடியில் மாட்டிக்கொண்டுள்ளோம். படகு அனுப்புங்கள்",
            "{loc} இடுப்பளவு தண்ணீர், {who} வெளியே வர முடியவில்லை, காப்பாற்றுங்கள்",
            "{loc} அபார்ட்மெண்ட் தரைத்தளம் மூழ்கிவிட்டது, {who} உள்ளே சிக்கியுள்ளோம்",
            "{loc} முதியவர்கள், குழந்தைகள் உட்பட {who} மொட்டை மாடியில் காத்திருக்கிறோம், சீக்கிரம் வாருங்கள்",
        ],
        "medical": [
            "{loc} என் அப்பாவுக்கு மூச்சுத் திணறல், ஆம்புலன்ஸ் வர வழியில்லை, உதவுங்கள்",
            "{loc} கர்ப்பிணி பெண்ணுக்கு பிரசவ வலி, மருத்துவமனைக்கு கொண்டு செல்ல வேண்டும்",
            "{loc} பாட்டிக்கு இன்சுலின் தீர்ந்துவிட்டது, யாராவது மருந்து கொண்டு வாருங்கள்",
        ],
        "food_water": [
            "{loc} இரண்டு நாட்களாக சாப்பாடு இல்லை, {who} இருக்கிறோம், உணவும் குடிநீரும் தேவை",
            "{loc} குழந்தைக்கு பால் இல்லை, குடிநீரும் தீர்ந்துவிட்டது",
        ],
        "shelter": ["{loc} வீடு முழுவதும் மூழ்கிவிட்டது, {who} இருக்கிறோம், தங்க இடம் வேண்டும்"],
        "missing_person": [
            "என் அண்ணன் நேற்று முதல் {place} பக்கம் போனார், போன் கிடைக்கவில்லை, தயவுசெய்து தேடுங்கள்",
        ],
    },
    "other": [
        ("{place} சாலையில் வெள்ளம், போக்குவரத்து நிறுத்தம்", True, "infrastructure_damage"),
        ("{loc} நேற்று இரவு முதல் மின்சாரம் இல்லை", True, "infrastructure_damage"),
        ("{loc} தேசிய பேரிடர் மீட்புப் படை {n2} பேரை படகில் மீட்டது", True, "other"),
        ("{loc} சிக்கியிருந்த அனைவரும் பாதுகாப்பாக வெளியேற்றப்பட்டனர்", True, "other"),
        (
            "{place} சமூக நலக்கூடத்தில் இலவச உணவு, குடிநீர் வழங்கப்படுகிறது, தேவைப்படுபவர்கள் வாருங்கள்",
            True,
            "other",
        ),
        ("அடுத்த இரண்டு நாட்கள் கனமழை எச்சரிக்கை, தேவையில்லாமல் வெளியே வர வேண்டாம்", True, "other"),
        ("ஏரி அருகே வசிப்பவர்கள் கவனமாக இருங்கள், நீர்மட்டம் உயர்கிறது", True, "other"),
        ("மழையில் சுவர் இடிந்து {place} அருகே இருவர் உயிரிழப்பு", True, "medical"),
        ("நாங்கள் {place} வீட்டிலிருந்து பாதுகாப்பாக வெளியே வந்துவிட்டோம், நன்றி", True, "other"),
        ("வெள்ள நிவாரணத்துக்கு நன்கொடை அளியுங்கள்", True, "other"),
        ("எல்லோரும் பாதுகாப்பாக இருங்கள், கடவுள் காப்பாற்றட்டும் 🙏", False, "other"),
        ("ஒவ்வொரு வருடமும் இதே கதை, மாநகராட்சி என்ன செய்கிறது?", False, "other"),
    ],
}

# ---------------------------------------------------------------------------- Hindi
HI = {
    "open": ["", "", "कृपया मदद करें। ", "अर्जेंट! ", "मदद चाहिए। ", "SOS: "],
    "loc": ["{place} इलाके में", "{place} के पास", "{place} मेन रोड के पास"],
    "who": ["{n} लोग", "हम {n} लोग", "हमारे परिवार के {n} लोग", "हम तीन लोग", "चार लोग"],
    "close": ["", "", " जल्दी", " 🙏", " प्लीज़", " फोन: {phone}"],
    "request": {
        "rescue": [
            "{loc} घर में पानी घुस गया है, {who} छत पर फंसे हैं। नाव भेजिए",
            "{loc} कमर तक पानी है, {who} बाहर नहीं निकल पा रहे, बचाइए",
            "{loc} अपार्टमेंट का ग्राउंड फ्लोर डूब गया है, {who} अंदर फंसे हैं",
            "{loc} बुजुर्ग और बच्चे मिलाकर {who} छत पर इंतज़ार कर रहे हैं, जल्दी आइए",
        ],
        "medical": [
            "{loc} मेरे पिताजी को सांस लेने में दिक्कत है, एम्बुलेंस आने का रास्ता नहीं है, मदद करें",
            "{loc} गर्भवती महिला को प्रसव पीड़ा है, अस्पताल ले जाना है",
            "{loc} दादी की इंसुलिन खत्म हो गई है, कोई दवा पहुंचा दे",
        ],
        "food_water": [
            "{loc} दो दिन से खाना नहीं मिला, {who} हैं, खाना और पीने का पानी चाहिए",
            "{loc} बच्चे के लिए दूध नहीं है, पीने का पानी भी खत्म",
        ],
        "shelter": ["{loc} पूरा घर डूब गया है, {who} हैं, रहने के लिए जगह चाहिए"],
        "missing_person": ["मेरा भाई कल से {place} की तरफ गया था, फोन नहीं लग रहा, कृपया ढूंढिए"],
    },
    "other": [
        ("{place} रोड पर जलभराव, ट्रैफिक बंद", True, "infrastructure_damage"),
        ("{loc} कल रात से बिजली नहीं है", True, "infrastructure_damage"),
        ("{loc} एनडीआरएफ टीम ने {n2} लोगों को नाव से बचाया", True, "other"),
        ("{loc} फंसे सभी लोगों को सुरक्षित निकाल लिया गया", True, "other"),
        ("{place} सामुदायिक भवन में मुफ्त खाना और पानी बांटा जा रहा है, ज़रूरतमंद आएं", True, "other"),
        ("अगले दो दिन भारी बारिश की चेतावनी, बिना ज़रूरत बाहर न निकलें", True, "other"),
        ("झील के पास रहने वाले सावधान रहें, पानी का स्तर बढ़ रहा है", True, "other"),
        ("बारिश में दीवार गिरने से {place} के पास दो लोगों की मौत", True, "medical"),
        ("हम {place} वाले घर से सुरक्षित निकल आए हैं, सबका धन्यवाद", True, "other"),
        ("बाढ़ राहत के लिए दान करें", True, "other"),
        ("सब लोग सुरक्षित रहें, भगवान सबकी रक्षा करें 🙏", False, "other"),
        ("हर साल यही हाल, नगर निगम क्या कर रहा है?", False, "other"),
    ],
}

LANGS = {"kn": KN, "kn-Latn": KN_LATN, "ta": TA, "hi": HI}
PER_LANG = 900  # messages per language, about half requests


def place_names(cfg: Config) -> dict[str, list[str]]:
    """Area names by script, from the OSM gazetteers of Bengaluru and Chennai."""
    from crisislink.geocoding.gazetteer import build_gazetteer, places_file

    data = cfg.path("data")
    out: dict[str, list[str]] = {}
    for city, native in (("bengaluru", "kannada"), ("chennai", "tamil")):
        path = places_file(data, city)
        if not path.is_file():
            continue
        gz = build_gazetteer([path])
        areas = gz[gz["level"] >= 2]
        for script in (native, "latin", "devanagari"):
            names = sorted(set(areas.loc[areas["script"] == script, "name"]))
            out.setdefault(f"{city}:{script}", []).extend(names)
    return out


def _places_for(lang: str, names: dict[str, list[str]]) -> list[tuple[list[str], float]]:
    """(name pool, share) per language: native script mostly, English names too."""
    pick = {
        "kn": [("bengaluru:kannada", 0.6), ("bengaluru:latin", 0.4)],
        "kn-Latn": [("bengaluru:latin", 1.0)],
        "ta": [("chennai:tamil", 0.6), ("chennai:latin", 0.4)],
        "hi": [("bengaluru:devanagari", 0.2), ("chennai:devanagari", 0.2),
               ("bengaluru:latin", 0.3), ("chennai:latin", 0.3)],
    }[lang]  # fmt: skip
    pools = [(names.get(k, []), w) for k, w in pick]
    return [(p, w) for p, w in pools if p]


def generate(cfg: Config, seed: int = 52, per_lang: int = PER_LANG) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = place_names(cfg)
    rows = []
    for lang, t in LANGS.items():
        pools = _places_for(lang, names)
        weights = np.array([w for _, w in pools]) / sum(w for _, w in pools)
        cats = list(t["request"])
        for i in range(per_lang):
            pool = pools[rng.choice(len(pools), p=weights)][0]
            place = str(rng.choice(pool))
            n = int(rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15]))
            slots = {"place": place, "n": n, "n2": int(rng.integers(10, 90)),
                     "phone": "9" + "".join(str(d) for d in rng.integers(0, 10, 9))}  # fmt: skip
            slots["loc"] = str(rng.choice(t["loc"])).format(**slots)
            slots["who"] = str(rng.choice(t["who"])).format(**slots)
            if i % 2 == 0:  # a request
                # rescue twice as often: the most common need in a flood
                cat = str(rng.choice(cats + ["rescue"]))
                body = str(rng.choice(t["request"][cat])).format(**slots)
                text = (
                    str(rng.choice(t["open"])) + body + str(rng.choice(t["close"])).format(**slots)
                )
                act, inf = True, True
            else:  # a look-alike that is not a request
                tpl, inf, cat = t["other"][int(rng.integers(len(t["other"])))]
                text = tpl.format(**slots)
                act = False
            rows.append({"text": text, "lang": lang, "actionable": act,
                         "informative": inf, "category": cat})  # fmt: skip
    df = pd.DataFrame(rows).drop_duplicates("text").reset_index(drop=True)
    df.insert(0, "id", [f"syn-{i:05d}" for i in range(len(df))])
    df["source"] = "synthetic"
    return df


def write(cfg: Config) -> Path:
    df = generate(cfg)
    out = cfg.path("data") / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    return out


def load(cfg: Config) -> pd.DataFrame:
    path = cfg.path("data") / OUT
    if not path.is_file():
        write(cfg)
    df = pd.read_csv(path, dtype={"id": str, "text": str}, keep_default_na=False)
    for col in ("actionable", "informative"):
        df[col] = df[col].astype(str).eq("True")
    return df
