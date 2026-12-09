"""Paths and constants for the vscreen package."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "1.1.0"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results" / "vscreen"

PHENO = DATA / "phenotype"
HQA_TSV = PHENO / "pediatric_questionnaire" / "pediatric_hqa.tsv"
HQA_JSON = PHENO / "pediatric_questionnaire" / "pediatric_hqa.json"
MEDICAL_TSV = PHENO / "pediatric" / "pediatric_medical_conditions.tsv"
DEMOGRAPHICS_TSV = PHENO / "pediatric" / "pediatric_demographics.tsv"
STATIC_TSV = DATA / "features" / "static_features.tsv"

PHQ_SCORE = {"Not at all": 0, "Several days": 1, "More than half the days": 2, "Nearly every day": 3}
N_PHQ_ITEMS = 9
PHQ_CUTOFF = 5

LABELS = ("combined", "depression", "anxiety")

TASK_FAMILIES = {
    "picture": "picture",
    "repeat-words": "repeat",
    "passage": "reading",
    "sentence": "reading",
    "silly-sounds": "sounds",
    "noisy-sounds": "sounds",
    "long-sounds": "sounds",
    "outside-of-school": "free_speech",
    "favorite-show-movie-game": "free_speech",
    "favorite-food": "free_speech",
    "ready-for-school": "free_speech",
    "picture-description": "free_speech",
    "role-namings": "naming",
    "naming-food": "naming",
    "naming-animals": "naming",
}
FAMILIES = ("picture", "repeat", "reading", "sounds", "free_speech", "naming")

NON_VOICE = ("participant_id", "session_id", "task_name", "transcription", "stoi", "pesq", "si_sdr")

OUTER_FOLDS = 5
OUTER_REPEATS = 3
INNER_FOLDS = 4
INNER_SEED_OFFSET = 100
TARGET_SENSITIVITY = 0.8
N_BOOT = 2000
