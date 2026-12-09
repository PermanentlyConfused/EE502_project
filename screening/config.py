from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "1.1.0"

# --------------------------------------------------------------------- inputs
HQA_TSV = DATA / "phenotype" / "pediatric_questionnaire" / "pediatric_hqa.tsv"
HQA_JSON = DATA / "phenotype" / "pediatric_questionnaire" / "pediatric_hqa.json"
MEDICAL_TSV = DATA / "phenotype" / "pediatric" / "pediatric_medical_conditions.tsv"
DEMOGRAPHICS_TSV = DATA / "phenotype" / "pediatric" / "pediatric_demographics.tsv"
STATIC_TSV = DATA / "features" / "static_features.tsv"
SPARC = {
    "pitch": DATA / "features" / "sparc_pitch.parquet",
    "loudness": DATA / "features" / "sparc_loudness.parquet",
    "periodicity": DATA / "features" / "sparc_periodicity.parquet",
}

# -------------------------------------------------------------------- outputs
MODELS = ROOT / "models" / "recording_level"
SPLIT_FILE = MODELS / "split.json"
#! The 60 test children of the original Random Forest study (train_rf.py, main.tex Table I).
#! Rebuilt by data.legacy_split() and frozen here so every model is compared on the same children.
LEGACY_SPLIT_FILE = ROOT / "models" / "legacy_split.json"
RESULTS = ROOT / "results" / "recording_level"
TEST_RESULTS = RESULTS

# --------------------------------------------------------------------- labels
LABELS = ("combined", "depression", "anxiety")
PHQ_SCORE = {"Not at all": 0, "Several days": 1, "More than half the days": 2, "Nearly every day": 3}
PHQ_CUTOFF = 5          # PHQ-A total >= 5 is the conventional "mild or worse" cutoff
N_PHQ_ITEMS = 9

# ------------------------------------------------------------------- features
ID_COLUMNS = ("participant_id", "session_id", "task_name", "transcription")
# Speech-enhancement quality scores describe the recording, not the speaker.
QUALITY_COLUMNS = ("stoi", "pesq", "si_sdr")
NON_VOICE_COLUMNS = ID_COLUMNS + QUALITY_COLUMNS

# Frame-level prosody for the HMM (SPARC tracks, 50 frames per second).
FRAME_FEATURES = ("f0_semitone", "log_loudness", "periodicity",
                  "d_f0_semitone", "d_log_loudness", "d_periodicity")
SEMITONE_REF_HZ = 27.5   # same reference as openSMILE's F0semitoneFrom27.5Hz
LOUDNESS_FLOOR = 1e-5   
MAX_FRAMES = 3000         
MIN_FRAMES = 10           
# ----------------------------------------------------------------- protocol
SEED = 0
TEST_FRACTION = 0.2
N_FOLDS = 5
TARGET_SENSITIVITY = 0.8   #! screening: missing an at-risk child costs more than a false alarm
N_BOOT = 2000
