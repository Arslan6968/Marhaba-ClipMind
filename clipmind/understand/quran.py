"""Quranic Respect Guard & Offline Verified Corpus Matcher for Marhaba ClipMind.
Ensures sacred Arabic Quranic recitation is treated with absolute reverence:
1. Matches transcribed speech against verified offline Quranic corpus.
2. Snaps clip boundaries to complete Ayat (never severing divine words mid-verse).
3. Enforces dignified presentation: suppresses raw Whisper ASR hallucinations from being burned
   as captions (or replaces them with verified Uthmani script with Surah:Ayah citation).
4. Strictly forbids background music, sound effects, meme cuts, and aggressive zooms.
"""
import re
from typing import List, Dict, Optional, Tuple, Any

from ..schemas import AyahMatch, EditingPlan, MultimodalDetectionReport, ClipCandidate, Transcript
from .arabic import ARABIC_TASHKEEL_RE, is_arabic_ayat_text

# Quranic Orthography Normalization
ALIF_VARIANTS_RE = re.compile(r"[\u0622\u0623\u0625\u0671\u0672\u0673]")  # آ أ إ ٱ ٲ ٳ -> ا
TATWEEL_RE = re.compile(r"\u0640")  # ـ

# Catalog of 114 Surahs
SURAH_CATALOG: Dict[int, Dict[str, Any]] = {
    1: {"name_en": "Al-Fatihah", "name_ar": "الفاتحة", "ayah_count": 7},
    2: {"name_en": "Al-Baqarah", "name_ar": "البقرة", "ayah_count": 286},
    3: {"name_en": "Ali 'Imran", "name_ar": "آل عمران", "ayah_count": 200},
    4: {"name_en": "An-Nisa", "name_ar": "النساء", "ayah_count": 176},
    5: {"name_en": "Al-Ma'idah", "name_ar": "المائدة", "ayah_count": 120},
    6: {"name_en": "Al-An'am", "name_ar": "الأنعام", "ayah_count": 165},
    7: {"name_en": "Al-A'raf", "name_ar": "الأعراف", "ayah_count": 206},
    8: {"name_en": "Al-Anfal", "name_ar": "الأنفال", "ayah_count": 75},
    9: {"name_en": "At-Tawbah", "name_ar": "التوبة", "ayah_count": 129},
    10: {"name_en": "Yunus", "name_ar": "يونس", "ayah_count": 109},
    11: {"name_en": "Hud", "name_ar": "هود", "ayah_count": 123},
    12: {"name_en": "Yusuf", "name_ar": "يوسف", "ayah_count": 111},
    13: {"name_en": "Ar-Ra'd", "name_ar": "الرعد", "ayah_count": 43},
    14: {"name_en": "Ibrahim", "name_ar": "إبراهيم", "ayah_count": 52},
    15: {"name_en": "Al-Hijr", "name_ar": "الحجر", "ayah_count": 99},
    16: {"name_en": "An-Nahl", "name_ar": "النحل", "ayah_count": 128},
    17: {"name_en": "Al-Isra", "name_ar": "الإسراء", "ayah_count": 111},
    18: {"name_en": "Al-Kahf", "name_ar": "الكهف", "ayah_count": 110},
    19: {"name_en": "Maryam", "name_ar": "مريم", "ayah_count": 98},
    20: {"name_en": "Taha", "name_ar": "طه", "ayah_count": 135},
    21: {"name_en": "Al-Anbiya", "name_ar": "الأنبياء", "ayah_count": 112},
    22: {"name_en": "Al-Hajj", "name_ar": "الحج", "ayah_count": 78},
    23: {"name_en": "Al-Mu'minun", "name_ar": "المؤمنون", "ayah_count": 118},
    24: {"name_en": "An-Nur", "name_ar": "النور", "ayah_count": 64},
    25: {"name_en": "Al-Furqan", "name_ar": "الفرقان", "ayah_count": 77},
    26: {"name_en": "Ash-Shu'ara", "name_ar": "الشعراء", "ayah_count": 227},
    27: {"name_en": "An-Naml", "name_ar": "النمل", "ayah_count": 93},
    28: {"name_en": "Al-Qasas", "name_ar": "القصص", "ayah_count": 88},
    29: {"name_en": "Al-Ankabut", "name_ar": "العنكبوت", "ayah_count": 69},
    30: {"name_en": "Ar-Rum", "name_ar": "الروم", "ayah_count": 60},
    31: {"name_en": "Luqman", "name_ar": "لقمان", "ayah_count": 34},
    32: {"name_en": "As-Sajdah", "name_ar": "السجدة", "ayah_count": 30},
    33: {"name_en": "Al-Ahzab", "name_ar": "الأحزاب", "ayah_count": 73},
    34: {"name_en": "Saba", "name_ar": "سبأ", "ayah_count": 54},
    35: {"name_en": "Fatir", "name_ar": "فاطر", "ayah_count": 45},
    36: {"name_en": "Yasin", "name_ar": "يس", "ayah_count": 83},
    37: {"name_en": "As-Saffat", "name_ar": "الصافات", "ayah_count": 182},
    38: {"name_en": "Sad", "name_ar": "ص", "ayah_count": 88},
    39: {"name_en": "Az-Zumar", "name_ar": "الزمر", "ayah_count": 75},
    40: {"name_en": "Ghafir", "name_ar": "غافر", "ayah_count": 85},
    41: {"name_en": "Fussilat", "name_ar": "فصلت", "ayah_count": 54},
    42: {"name_en": "Ash-Shura", "name_ar": "الشورى", "ayah_count": 53},
    43: {"name_en": "Az-Zukhruf", "name_ar": "الزخرف", "ayah_count": 89},
    44: {"name_en": "Ad-Dukhan", "name_ar": "الدخان", "ayah_count": 59},
    45: {"name_en": "Al-Jathiyah", "name_ar": "الجاثية", "ayah_count": 37},
    46: {"name_en": "Al-Ahqaf", "name_ar": "الأحقاف", "ayah_count": 35},
    47: {"name_en": "Muhammad", "name_ar": "محمد", "ayah_count": 38},
    48: {"name_en": "Al-Fath", "name_ar": "الفتح", "ayah_count": 29},
    49: {"name_en": "Al-Hujurat", "name_ar": "الحجرات", "ayah_count": 18},
    50: {"name_en": "Qaf", "name_ar": "ق", "ayah_count": 45},
    51: {"name_en": "Adh-Dhariyat", "name_ar": "الذاريات", "ayah_count": 60},
    52: {"name_en": "At-Tur", "name_ar": "الطور", "ayah_count": 49},
    53: {"name_en": "An-Najm", "name_ar": "النجم", "ayah_count": 62},
    54: {"name_en": "Al-Qamar", "name_ar": "القمر", "ayah_count": 55},
    55: {"name_en": "Ar-Rahman", "name_ar": "الرحمن", "ayah_count": 78},
    56: {"name_en": "Al-Waqi'ah", "name_ar": "الواقعة", "ayah_count": 96},
    57: {"name_en": "Al-Hadid", "name_ar": "الحديد", "ayah_count": 29},
    58: {"name_en": "Al-Mujadila", "name_ar": "المجادلة", "ayah_count": 22},
    59: {"name_en": "Al-Hashr", "name_ar": "الحشر", "ayah_count": 24},
    60: {"name_en": "Al-Mumtahanah", "name_ar": "الممتحنة", "ayah_count": 13},
    61: {"name_en": "As-Saff", "name_ar": "الصف", "ayah_count": 14},
    62: {"name_en": "Al-Jumu'ah", "name_ar": "الجمعة", "ayah_count": 11},
    63: {"name_en": "Al-Munafiqun", "name_ar": "المنافقون", "ayah_count": 11},
    64: {"name_en": "At-Taghabun", "name_ar": "التغابن", "ayah_count": 18},
    65: {"name_en": "At-Talaq", "name_ar": "الطلاق", "ayah_count": 12},
    66: {"name_en": "At-Tahrim", "name_ar": "التحريم", "ayah_count": 12},
    67: {"name_en": "Al-Mulk", "name_ar": "الملك", "ayah_count": 30},
    68: {"name_en": "Al-Qalam", "name_ar": "القلم", "ayah_count": 52},
    69: {"name_en": "Al-Haqqah", "name_ar": "الحاقة", "ayah_count": 52},
    70: {"name_en": "Al-Ma'arij", "name_ar": "المعارج", "ayah_count": 44},
    71: {"name_en": "Nuh", "name_ar": "نوح", "ayah_count": 28},
    72: {"name_en": "Al-Jinn", "name_ar": "الجن", "ayah_count": 28},
    73: {"name_en": "Al-Muzzammil", "name_ar": "المزمل", "ayah_count": 20},
    74: {"name_en": "Al-Muddaththir", "name_ar": "المدثر", "ayah_count": 56},
    75: {"name_en": "Al-Qiyamah", "name_ar": "القيامة", "ayah_count": 40},
    76: {"name_en": "Al-Insan", "name_ar": "الإنسان", "ayah_count": 31},
    77: {"name_en": "Al-Mursalat", "name_ar": "المرسلات", "ayah_count": 50},
    78: {"name_en": "An-Naba", "name_ar": "النبأ", "ayah_count": 40},
    79: {"name_en": "An-Nazi'at", "name_ar": "النازعات", "ayah_count": 46},
    80: {"name_en": "Abasa", "name_ar": "عبس", "ayah_count": 42},
    81: {"name_en": "At-Takwir", "name_ar": "التکویر", "ayah_count": 29},
    82: {"name_en": "Al-Infitar", "name_ar": "الانفطار", "ayah_count": 19},
    83: {"name_en": "Al-Mutaffifin", "name_ar": "المطففين", "ayah_count": 36},
    84: {"name_en": "Al-Inshiqaq", "name_ar": "الانشقاق", "ayah_count": 25},
    85: {"name_en": "Al-Buruj", "name_ar": "البروج", "ayah_count": 22},
    86: {"name_en": "At-Tariq", "name_ar": "الطارق", "ayah_count": 17},
    87: {"name_en": "Al-A'la", "name_ar": "الأعلى", "ayah_count": 19},
    88: {"name_en": "Al-Ghashiyah", "name_ar": "الغاشية", "ayah_count": 26},
    89: {"name_en": "Al-Fajr", "name_ar": "الفجر", "ayah_count": 30},
    90: {"name_en": "Al-Balad", "name_ar": "البلد", "ayah_count": 20},
    91: {"name_en": "Ash-Shams", "name_ar": "الشمس", "ayah_count": 15},
    92: {"name_en": "Al-Layl", "name_ar": "الليل", "ayah_count": 21},
    93: {"name_en": "Ad-Duha", "name_ar": "الضحى", "ayah_count": 11},
    94: {"name_en": "Ash-Sharh", "name_ar": "الشرح", "ayah_count": 8},
    95: {"name_en": "At-Tin", "name_ar": "التين", "ayah_count": 8},
    96: {"name_en": "Al-Alaq", "name_ar": "العلق", "ayah_count": 19},
    97: {"name_en": "Al-Qadr", "name_ar": "القدر", "ayah_count": 5},
    98: {"name_en": "Al-Bayyinah", "name_ar": "البينة", "ayah_count": 8},
    99: {"name_en": "Az-Zalzalah", "name_ar": "الزلزلة", "ayah_count": 8},
    100: {"name_en": "Al-Adiyat", "name_ar": "العاديات", "ayah_count": 11},
    101: {"name_en": "Al-Qari'ah", "name_ar": "القارعة", "ayah_count": 11},
    102: {"name_en": "At-Takathur", "name_ar": "التكاثر", "ayah_count": 8},
    103: {"name_en": "Al-Asr", "name_ar": "العصر", "ayah_count": 3},
    104: {"name_en": "Al-Humazah", "name_ar": "الهمزة", "ayah_count": 9},
    105: {"name_en": "Al-Fil", "name_ar": "الفيل", "ayah_count": 5},
    106: {"name_en": "Quraysh", "name_ar": "قريش", "ayah_count": 4},
    107: {"name_en": "Al-Ma'un", "name_ar": "الماعون", "ayah_count": 7},
    108: {"name_en": "Al-Kawthar", "name_ar": "الكوثر", "ayah_count": 3},
    109: {"name_en": "Al-Kafirun", "name_ar": "الكافرون", "ayah_count": 6},
    110: {"name_en": "An-Nasr", "name_ar": "النصر", "ayah_count": 3},
    111: {"name_en": "Al-Masad", "name_ar": "المسد", "ayah_count": 5},
    112: {"name_en": "Al-Ikhlas", "name_ar": "الإخلاص", "ayah_count": 4},
    113: {"name_en": "Al-Falaq", "name_ar": "الفلق", "ayah_count": 5},
    114: {"name_en": "An-Nas", "name_ar": "الناس", "ayah_count": 6},
}

# Offline Verified Recitation Corpus (Authentic Uthmani Text + Normalized Index)
VERIFIED_AYAT_CORPUS: List[Dict[str, Any]] = [
    # Al-Fatihah
    {"surah": 1, "ayah": 1, "text": "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"},
    {"surah": 1, "ayah": 2, "text": "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ"},
    {"surah": 1, "ayah": 3, "text": "الرَّحْمَٰنِ الرَّحِيمِ"},
    {"surah": 1, "ayah": 4, "text": "مَالِكِ يَوْمِ الدِّينِ"},
    {"surah": 1, "ayah": 5, "text": "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ"},
    {"surah": 1, "ayah": 6, "text": "اهْدِنَا الصِّرَاطَ الْمُسْتَقِيمَ"},
    {"surah": 1, "ayah": 7, "text": "صِرَاطَ الَّذِينَ أَنْعَمْتَ عَلَيْهِمْ غَيْرِ الْمَغْضُوبِ عَلَيْهِمْ وَلَا الضَّالِّينَ"},
    # Ayat-ul-Kursi (2:255)
    {"surah": 2, "ayah": 255, "text": "اللَّهُ لَا إِلَٰهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ لَّهُ مَا فِي السَّمَاوَاتِ وَمَا فِي الْأَرْضِ"},
    # Amanar-Rasulu (2:285-286)
    {"surah": 2, "ayah": 285, "text": "آمَنَ الرَّسُولُ بِمَا أُنزِلَ إِلَيْهِ مِن رَّبِّهِ وَالْمُؤْمِنُونَ كُلٌّ آمَنَ بِاللَّهِ وَمَلَائِكَتِهِ وَكُتُبِهِ وَرُسُلِهِ"},
    {"surah": 2, "ayah": 286, "text": "لَا يُكَلِّفُ اللَّهُ نَفْسًا إِلَّا وُسْعَهَا لَهَا مَا كَسَبَتْ وَعَلَيْهَا مَا اكْتَسَبَتْ"},
    # Surah Ali 'Imran (3:190)
    {"surah": 3, "ayah": 190, "text": "إِنَّ فِي خَلْقِ السَّمَاوَاتِ وَالْأَرْضِ وَاخْتِلَافِ اللَّيْلِ وَالنَّهَارِ لَآيَاتٍ لِّأُولِي الْأَلْبَابِ"},
    # Surah Al-Kahf (18:1, 18:10)
    {"surah": 18, "ayah": 1, "text": "الْحَمْدُ لِلَّهِ الَّذِي أَنزَلَ عَلَىٰ عَبْدِهِ الْكِتَابَ وَلَمْ يَجْعَل لَّهُ عِوَجًا"},
    {"surah": 18, "ayah": 10, "text": "إِذْ أَوَى الْفِتْيَةُ إِلَى الْكَهْفِ فَقَالُوا رَبَّنَا آتِنَا مِن لَّدُنكَ رَحْمَةً وَهَيِّئْ لَنَا مِنْ أَمْرِنَا رَشَدًا"},
    # Surah Yasin (36:82)
    {"surah": 36, "ayah": 82, "text": "إِنَّمَا أَمْرُهُ إِذَا أَرَادَ شَيْئًا أَن يَقُولَ لَهُ كُن فَيَكُونُ"},
    # Surah Ar-Rahman (55:1-4)
    {"surah": 55, "ayah": 1, "text": "الرَّحْمَٰنُ"},
    {"surah": 55, "ayah": 2, "text": "عَلَّمَ الْقُرْآنَ"},
    {"surah": 55, "ayah": 3, "text": "خَلَقَ الْإِنسَانَ"},
    {"surah": 55, "ayah": 4, "text": "عَلَّمَهُ الْبَيَانَ"},
    # Surah Al-Hashr (59:22-24)
    {"surah": 59, "ayah": 22, "text": "هُوَ اللَّهُ الَّذِي لَا إِلَٰهَ إِلَّا هُوَ عَالِمُ الْغَيْبِ وَالشَّهَادَةِ هُوَ الرَّحْمَٰنُ الرَّحِيمُ"},
    {"surah": 59, "ayah": 23, "text": "هُوَ اللَّهُ الَّذِي لَا إِلَٰهَ إِلَّا هُوَ الْمَلِكُ الْقُدُّوسُ السَّلَامُ الْمُؤْمِنُ الْمُهَيْمِنُ الْعَزِيزُ الْجَبَّارُ الْمُتَكَبِّرُ"},
    {"surah": 59, "ayah": 24, "text": "هُوَ اللَّهُ الْخَالِقُ الْبَارِئُ الْمُصَوِّرُ لَهُ الْأَسْمَاءُ الْحُسْنَىٰ يُسَبِّحُ لَهُ مَا فِي السَّمَاوَاتِ وَالْأَرْضِ"},
    # Surah Al-Mulk (67:1-2)
    {"surah": 67, "ayah": 1, "text": "تَبَارَكَ الَّذِي بِيَدِهِ الْمُلْكُ وَهُوَ عَلَىٰ كُلِّ شَيْءٍ قَدِيرٌ"},
    {"surah": 67, "ayah": 2, "text": "الَّذِي خَلَقَ الْمَوْتَ وَالْحَيَاةَ لِيَبْلُوَكُمْ أَيُّكُمْ أَحْسَنُ عَمَلًا"},
    # Surah Al-Asr (103:1-3)
    {"surah": 103, "ayah": 1, "text": "وَالْعَصْرِ"},
    {"surah": 103, "ayah": 2, "text": "إِنَّ الْإِنسَانَ لَفِي خُسْرٍ"},
    {"surah": 103, "ayah": 3, "text": "إِلَّا الَّذِينَ آمَنُوا وَعَمِلُوا الصَّالِحَاتِ وَتَوَاصَوْا بِالْحَقِّ وَتَوَاصَوْا بِالصَّبْرِ"},
    # Surah Al-Kawthar (108:1-3)
    {"surah": 108, "ayah": 1, "text": "إِنَّا أَعْطَيْنَاكَ الْكَوْثَرَ"},
    {"surah": 108, "ayah": 2, "text": "فَصَلِّ لِرَبِّكَ وَانْحَرْ"},
    {"surah": 108, "ayah": 3, "text": "إِنَّ شَانِئَكَ هُوَ الْأَبْتَرُ"},
    # Surah Al-Kafirun (109:1-6)
    {"surah": 109, "ayah": 1, "text": "قُلْ يَا أَيُّهَا الْكَافِرُونَ"},
    {"surah": 109, "ayah": 2, "text": "لَا أَعْبُدُ مَا تَعْبُدُونَ"},
    {"surah": 109, "ayah": 6, "text": "لَكُمْ دِينُكُمْ وَلِيَ دِينِ"},
    # Surah An-Nasr (110:1-3)
    {"surah": 110, "ayah": 1, "text": "إِذَا جَاءَ نَصْرُ اللَّهِ وَالْفَتْحُ"},
    {"surah": 110, "ayah": 2, "text": "وَرَأَيْتَ النَّاسَ يَدْخُلُونَ فِي دِينِ اللَّهِ أَفْوَاجًا"},
    {"surah": 110, "ayah": 3, "text": "فَسَبِّحْ بِحَمْدِ رَبِّكَ وَاسْتَغْفِرْهُ إِنَّهُ كَانَ تَوَّابًا"},
    # Surah Al-Ikhlas (112:1-4)
    {"surah": 112, "ayah": 1, "text": "قُلْ هُوَ اللَّهُ أَحَدٌ"},
    {"surah": 112, "ayah": 2, "text": "اللَّهُ الصَّمَدُ"},
    {"surah": 112, "ayah": 3, "text": "لَمْ يَلِدْ وَلَمْ يُولَدْ"},
    {"surah": 112, "ayah": 4, "text": "وَلَمْ يَكُن لَّهُ كُفُوًا أَحَدٌ"},
    # Surah Al-Falaq (113:1-5)
    {"surah": 113, "ayah": 1, "text": "قُلْ أَعُوذُ بِرَبِّ الْفَلَقِ"},
    {"surah": 113, "ayah": 2, "text": "مِن شَرِّ مَا خَلَقَ"},
    {"surah": 113, "ayah": 3, "text": "وَمِن شَرِّ غَاسِقٍ إِذَا وَقَبَ"},
    {"surah": 113, "ayah": 4, "text": "وَمِن شَرِّ النَّفَّاثَاتِ فِي الْعُقَدِ"},
    {"surah": 113, "ayah": 5, "text": "وَمِن شَرِّ حَاسِدٍ إِذَا حَسَدَ"},
    # Surah An-Nas (114:1-6)
    {"surah": 114, "ayah": 1, "text": "قُلْ أَعُوذُ بِرَبِّ النَّاسِ"},
    {"surah": 114, "ayah": 2, "text": "مَلِكِ النَّاسِ"},
    {"surah": 114, "ayah": 3, "text": "إِلَٰهِ النَّاسِ"},
    {"surah": 114, "ayah": 4, "text": "مِن شَرِّ الْوَسْوَاسِ الْخَنَّاسِ"},
    {"surah": 114, "ayah": 5, "text": "الَّذِي يُوَسْوِسُ فِي صُدُورِ النَّاسِ"},
    {"surah": 114, "ayah": 6, "text": "مِنَ الْجِنَّةِ وَالنَّاسِ"},
]


def normalize_quranic_text(text: str) -> str:
    """Normalizes Arabic text for robust search matching:
    removes tashkeel, standardizes alif forms, tatweel, and normalizes final letters.
    """
    if not text:
        return ""
    # Strip tashkeel / harakat
    t = ARABIC_TASHKEEL_RE.sub("", text)
    # Strip tatweel
    t = TATWEEL_RE.sub("", t)
    # Normalize alif variants
    t = ALIF_VARIANTS_RE.sub("ا", t)
    # Normalize ya / alif maqsura
    t = re.sub(r"[\u0649\u064A\u06CC]", "ي", t)
    # Normalize ta marbuta to ha
    t = re.sub(r"\u0629", "ه", t)
    # Strip non-alphanumeric except spaces
    t = re.sub(r"[^\w\s]", "", t, flags=re.U)
    # Normalize whitespace
    return re.sub(r"\s+", " ", t).strip()


# Pre-build normalized search index for rapid in-memory matching
NORMALIZED_INDEX: List[Dict[str, Any]] = []
for entry in VERIFIED_AYAT_CORPUS:
    norm_txt = normalize_quranic_text(entry["text"])
    tokens = set(norm_txt.split())
    NORMALIZED_INDEX.append({
        "surah": entry["surah"],
        "ayah": entry["ayah"],
        "uthmani_text": entry["text"],
        "normalized_text": norm_txt,
        "tokens": tokens,
    })


def match_quranic_text(transcribed_text: str, min_confidence: float = 0.60) -> Optional[AyahMatch]:
    """Matches a spoken/transcribed segment against the verified Quran corpus.
    Returns an AyahMatch if a high-confidence alignment is found.
    """
    if not transcribed_text or not is_arabic_ayat_text(transcribed_text):
        return None

    norm_query = normalize_quranic_text(transcribed_text)
    q_tokens = set(norm_query.split())
    if not q_tokens:
        return None

    best_match: Optional[Dict[str, Any]] = None
    best_score = 0.0

    for item in NORMALIZED_INDEX:
        target_tokens = item["tokens"]
        if not target_tokens:
            continue

        overlap = q_tokens.intersection(target_tokens)
        if not overlap:
            continue

        # Jaccard + containment score
        jaccard = len(overlap) / float(len(q_tokens.union(target_tokens)))
        containment = len(overlap) / float(min(len(q_tokens), len(target_tokens)))
        score = 0.4 * jaccard + 0.6 * containment

        # Substring bonus
        if norm_query in item["normalized_text"] or item["normalized_text"] in norm_query:
            score = max(score, 0.90)

        if score > best_score:
            best_score = score
            best_match = item

    if best_match and best_score >= min_confidence:
        surah_meta = SURAH_CATALOG.get(best_match["surah"], {"name_en": "Unknown", "name_ar": "غير معروف"})
        return AyahMatch(
            surah_number=best_match["surah"],
            ayah_number=best_match["ayah"],
            surah_name_en=surah_meta["name_en"],
            surah_name_ar=surah_meta["name_ar"],
            uthmani_text=best_match["uthmani_text"],
            confidence=round(best_score, 2),
            verified=best_score >= 0.85,
        )

    return None


def protect_quranic_boundaries(
    start: float,
    end: float,
    transcript: Transcript,
    slack_seconds: float = 2.5,
) -> Tuple[float, float, List[str]]:
    """Snaps clip start and end timestamps so Quranic recitation is never cut mid-verse.
    If a clip boundary falls inside or immediately adjacent to an Arabic/Quranic segment,
    it expands the boundary to cover the full Ayah thought.
    """
    adjusted_start = start
    adjusted_end = end
    notes: List[str] = []

    for seg in transcript.segments:
        text = getattr(seg, "text", "") or ""
        if not is_arabic_ayat_text(text):
            continue

        s_start = float(getattr(seg, "start", 0.0))
        s_end = float(getattr(seg, "end", 0.0))

        # Check start boundary: if start falls inside an Ayah, or just after it started
        if (s_start <= start <= s_end) or (0 < (start - s_start) <= slack_seconds):
            if s_start < adjusted_start:
                notes.append(f"Expanded clip start from {adjusted_start:.1f}s to {s_start:.1f}s to protect Ayah start")
                adjusted_start = max(0.0, s_start - 0.3)

        # Check end boundary: if end falls inside an Ayah, or just before it completes
        if (s_start <= end <= s_end) or (0 < (s_end - end) <= slack_seconds):
            if s_end > adjusted_end:
                notes.append(f"Expanded clip end from {adjusted_end:.1f}s to {s_end:.1f}s to protect complete Ayah recitation")
                adjusted_end = s_end + 0.3

    return adjusted_start, adjusted_end, notes


def enforce_quranic_respect_policy(
    plan: EditingPlan,
    detection_report: MultimodalDetectionReport,
) -> EditingPlan:
    """Strictly overrides any conflicting template properties for Islamic & Quranic content:
    - Never burns raw Whisper ASR text for Quranic recitation.
    - Suppresses background music (BGM) and audio effects.
    - Suppresses punch-in zooms, meme cuts, and aggressive transitions.
    - Enforces dignified emerald/gold palette and respectful typography.
    """
    is_quranic = detection_report.quranic_presence.detected or plan.family == "islamic"
    if not is_quranic:
        return plan

    # 1. Audio sanctification
    plan.audio_spec["allow_bgm"] = False
    plan.audio_spec["sfx"] = False
    plan.audio_spec["normalize_audio"] = True

    # 2. Visual restraint
    plan.motion_spec["punch_ins"] = False
    plan.motion_spec["zoom_scale"] = 1.0
    plan.transition_spec["style"] = "fade"
    plan.transition_spec["fade_duration"] = 0.5

    # 3. Caption management
    # For Quranic presence, raw ASR burning is suppressed to prevent divine word distortion
    if detection_report.quranic_presence.confidence >= 0.5:
        plan.safety_overrides["quran_respect"] = True
        plan.safety_overrides["suppress_captions"] = True
        plan.caption_spec["silent_on_ayat"] = True
        plan.caption_spec["active_color"] = "&H0010B981"   # Emerald
        plan.caption_spec["accent_color"] = "&H000BB9F5"   # Warm Gold
        plan.director_reasoning.append(
            "Quranic Respect Guard: Suppressed raw ASR caption burning and background music to preserve sacred recitation."
        )

    return plan
