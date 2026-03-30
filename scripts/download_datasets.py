"""
scripts/download_datasets.py

Downloads and prepares all datasets used by MedEase.
Run once before training:
    python scripts/download_datasets.py
"""

import os
import sys
import json
import random
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Synthetic report generation
# ---------------------------------------------------------------------------

NAMES = [
    "Arjun Sharma", "Priya Patel", "Ramesh Kumar", "Sunita Reddy",
    "Mohammed Ali", "Lakshmi Iyer", "Venkatesh Rao", "Meena Krishnan",
    "Deepak Nair", "Ananya Bose", "Suresh Pillai", "Kavitha Menon",
]
DOCTORS = [
    "R. Krishnaswamy", "S. Bhattacharya", "M. Raghunathan",
    "A. Subramanian", "P. Venkataraman", "K. Deshpande",
]


def _rand_date(days_back: int = 30) -> str:
    return (datetime.now() - timedelta(days=random.randint(0, days_back))).strftime("%d-%b-%Y")


def generate_blood_test(age: int, sex: str) -> tuple[str, str]:
    hgb = round(random.uniform(8.5, 17.5), 1)
    normal_low = 13.5 if sex == "M" else 12.0
    wbc = round(random.uniform(3.5, 15.0), 2)
    plt = random.randint(60, 480)
    fbg = random.randint(65, 270)
    hba1c = round(random.uniform(4.5, 12.5), 1)
    ldl = random.randint(55, 220)
    tsh = round(random.uniform(0.1, 12.0), 2)
    creat = round(random.uniform(0.5, 4.0), 2)
    egfr = random.randint(15, 120)
    alt = random.randint(7, 180)

    report = f"""COMPLETE BLOOD COUNT AND METABOLIC PANEL
Patient: {random.choice(NAMES)}   Age/Sex: {age}/{sex}   Date: {_rand_date()}

Haemoglobin       {hgb}    g/dL    {'LOW' if hgb < normal_low else 'Normal'}
WBC Count         {wbc}    x10^9/L {'HIGH' if wbc > 11.0 else 'Normal'}
Platelets         {plt}    x10^9/L {'LOW' if plt < 150 else 'Normal'}
Fasting Glucose   {fbg}   mg/dL   {'HIGH' if fbg >= 126 else 'Normal'}
HbA1c             {hba1c}  %       {'HIGH' if hba1c >= 6.5 else 'Normal'}
LDL Cholesterol   {ldl}   mg/dL   {'HIGH' if ldl > 130 else 'Normal'}
TSH               {tsh}   mIU/L   {'HIGH' if tsh > 4.5 else 'Normal'}
Serum Creatinine  {creat} mg/dL   {'HIGH' if creat > 1.3 else 'Normal'}
eGFR              {egfr}   mL/min  {'LOW' if egfr < 60 else 'Normal'}
ALT               {alt}    U/L     {'HIGH' if alt > 56 else 'Normal'}

Reporting Pathologist: Dr. {random.choice(DOCTORS)}"""

    flags = []
    if hgb < normal_low:
        flags.append("anaemia")
    if wbc > 11.0:
        flags.append("leucocytosis")
    if fbg >= 126 or hba1c >= 6.5:
        flags.append("diabetes mellitus")
    if ldl > 130:
        flags.append("high LDL")
    if tsh > 4.5:
        flags.append("hypothyroidism")
    if egfr < 60:
        flags.append("chronic kidney disease")

    if flags:
        summary = f"Blood test reveals {', '.join(flags)}. Clinical review and follow-up recommended."
    else:
        summary = "Blood test results are within normal limits. Routine follow-up advised."

    return report, summary


def generate_radiology() -> tuple[str, str]:
    modality = random.choice(["Chest X-Ray PA View", "MRI Brain with Contrast", "USG Abdomen and Pelvis"])
    findings_options = [
        {
            "findings": (
                "The lung fields show right lower lobe consolidation with air bronchograms. "
                "No pleural effusion or pneumothorax identified. Heart size is within normal limits. "
                "Mediastinal contours are normal."
            ),
            "impression": "Right lower lobe pneumonia. Clinical correlation with fever and cough advised.",
            "summary": "Chest X-ray shows right lower lobe consolidation consistent with community-acquired pneumonia."
        },
        {
            "findings": (
                "MRI brain reveals a well-defined T2 hyperintense lesion in the right frontal lobe "
                "measuring 2.3 x 1.8 cm with surrounding perilesional oedema. No midline shift. "
                "No haemorrhage or diffusion restriction."
            ),
            "impression": "Space-occupying lesion right frontal lobe. Urgent neurosurgical consultation recommended.",
            "summary": "MRI brain shows right frontal lobe space-occupying lesion with perilesional oedema. Urgent neurosurgical referral indicated."
        },
        {
            "findings": (
                "Ultrasound abdomen reveals an enlarged liver with span of 18.5 cm and diffusely "
                "increased echogenicity consistent with hepatic steatosis. Mild splenomegaly at 14.2 cm. "
                "CBD measures 5 mm. Both kidneys normal in size and echogenicity."
            ),
            "impression": "Moderate hepatic steatosis. Mild splenomegaly. Liver function tests and hepatology review advised.",
            "summary": "USG abdomen demonstrates moderate hepatic steatosis and mild splenomegaly. Hepatology follow-up recommended."
        },
    ]
    data = random.choice(findings_options)
    report = f"""RADIOLOGY REPORT
Modality: {modality}
Date: {_rand_date()}   Radiologist: Dr. {random.choice(DOCTORS)}

CLINICAL INDICATION:
{random.choice(['Cough and fever for 5 days', 'Headache with vomiting', 'Abdominal pain and elevated liver enzymes'])}

TECHNIQUE:
Standard protocol images acquired.

FINDINGS:
{data['findings']}

IMPRESSION:
{data['impression']}

RECOMMENDATIONS:
Clinical correlation advised. Follow-up imaging in 6 weeks if symptoms persist."""
    return report, data["summary"]


def generate_discharge() -> tuple[str, str]:
    doa = _rand_date(20)
    dod = _rand_date(5)
    age = random.randint(25, 80)
    sex = random.choice(["M", "F"])
    diagnoses = [
        {
            "diagnosis": "Community Acquired Pneumonia (CAP), right lower lobe",
            "treatment": "IV Ceftriaxone 2g OD x 7 days, IV Azithromycin 500mg OD x 3 days, Nebulisation BD, O2 therapy.",
            "meds": "Tab Augmentin 625mg BD x 7 days, Tab Azithromycin 500mg OD x 2 days, Syp Mucolite 10ml BD.",
            "summary": "Patient discharged after treatment for community-acquired pneumonia. Continue oral antibiotics, follow-up in 2 weeks."
        },
        {
            "diagnosis": "Acute Exacerbation of Chronic Obstructive Pulmonary Disease (AECOPD)",
            "treatment": "IV Methylprednisolone 40mg OD x 3 days, IV Piperacillin-tazobactam 4.5g TID, Salbutamol nebulisation 4 hourly.",
            "meds": "Tab Prednisolone 30mg OD x 5 days, Tab Doxycycline 100mg BD x 5 days, Inhalational Salbutamol + Ipratropium BD.",
            "summary": "Patient with AECOPD stabilised after inpatient management. Discharged on reducing steroids and bronchodilators with pulmonology follow-up."
        },
        {
            "diagnosis": "Acute Coronary Syndrome — NSTEMI",
            "treatment": "IV Heparin infusion, Tab Aspirin 300mg stat, Tab Clopidogrel 300mg stat, IV GTN, Coronary angiography performed.",
            "meds": "Tab Aspirin 75mg OD, Tab Clopidogrel 75mg OD, Tab Atorvastatin 40mg OD, Tab Metoprolol 25mg BD.",
            "summary": "NSTEMI managed with anticoagulation and antiplatelet therapy. Coronary angiography showed 70% LAD stenosis. Discharged on dual antiplatelet therapy with cardiology follow-up."
        },
    ]
    data = random.choice(diagnoses)
    report = f"""DISCHARGE SUMMARY
Patient: {random.choice(NAMES)}   Age/Sex: {age}/{sex}
DOA: {doa}   DOD: {dod}   Consultant: Dr. {random.choice(DOCTORS)}

FINAL DIAGNOSIS:
{data['diagnosis']}

HISTORY:
Patient presented with progressive breathlessness and fever for 5 days. 
Past history of hypertension on Amlodipine 5mg. No prior hospitalisation.

TREATMENT GIVEN:
{data['treatment']}

CONDITION ON DISCHARGE:
Stable. Afebrile for 48 hours. Tolerating oral intake. SpO2 97 percent on room air.

DISCHARGE MEDICATIONS:
{data['meds']}

FOLLOW-UP:
Review in 2 weeks. Repeat investigations as advised."""
    return report, data["summary"]


def generate_synthetic_dataset(n: int = 1000) -> list[dict]:
    generators = [generate_blood_test, generate_radiology, generate_discharge]
    dataset = []
    for i in range(n):
        gen = random.choice(generators)
        age = random.randint(18, 80)
        sex = random.choice(["M", "F"])
        try:
            if gen == generate_blood_test:
                report, summary = gen(age, sex)
                rtype = "blood_test"
            elif gen == generate_radiology:
                report, summary = gen()
                rtype = "radiology"
            else:
                report, summary = gen()
                rtype = "discharge"
            dataset.append({"id": f"syn_{i:05d}", "type": rtype, "text": report, "summary": summary})
        except Exception as exc:
            logger.warning(f"Synthetic generation error at {i}: {exc}")
    return dataset


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_data = []

    # 1. Synthetic dataset
    logger.info(f"Generating {args.synthetic_count} synthetic medical reports...")
    synthetic = generate_synthetic_dataset(args.synthetic_count)
    synthetic_path = raw_dir / "synthetic_reports.json"
    with open(synthetic_path, "w") as f:
        json.dump(synthetic, f, indent=2)
    logger.info(f"Saved: {synthetic_path}")
    all_data.extend(synthetic)

    # 2. MeQSum
    logger.info("Downloading MeQSum dataset...")
    try:
        from datasets import load_dataset
        meqsum = load_dataset("bigbio/meqsum", trust_remote_code=True)
        meqsum_records = []
        for split in meqsum.keys():
            for row in meqsum[split]:
                meqsum_records.append({
                    "id": f"meq_{split}_{len(meqsum_records):05d}",
                    "type": "consumer_health",
                    "text": str(row.get("CHQ", "")),
                    "summary": str(row.get("Summary", "")),
                })
        meqsum_path = raw_dir / "meqsum.json"
        with open(meqsum_path, "w") as f:
            json.dump(meqsum_records, f, indent=2)
        logger.info(f"MeQSum: {len(meqsum_records)} records -> {meqsum_path}")
        all_data.extend(meqsum_records)
    except Exception as exc:
        logger.warning(f"MeQSum download failed: {exc}")

    # 3. PubMed summarization
    logger.info("Downloading PubMed summarization dataset...")
    try:
        from datasets import load_dataset
        pubmed = load_dataset("ccdv/pubmed-summarization", "document", split="train[:2000]")
        pubmed_records = []
        for i, row in enumerate(pubmed):
            pubmed_records.append({
                "id": f"pub_{i:05d}",
                "type": "pubmed_abstract",
                "text": str(row.get("article", ""))[:3000],
                "summary": str(row.get("abstract", ""))[:500],
            })
        pubmed_path = raw_dir / "pubmed.json"
        with open(pubmed_path, "w") as f:
            json.dump(pubmed_records, f, indent=2)
        logger.info(f"PubMed: {len(pubmed_records)} records -> {pubmed_path}")
        all_data.extend(pubmed_records)
    except Exception as exc:
        logger.warning(f"PubMed download failed: {exc}")

    # 4. Build train / val / test splits
    logger.info("Building train/val/test splits...")
    valid = [d for d in all_data if d.get("text", "").strip() and d.get("summary", "").strip()]
    random.shuffle(valid)
    n = len(valid)
    n_train = int(n * 0.80)
    n_val = int(n * 0.10)

    splits = {
        "train": valid[:n_train],
        "val": valid[n_train : n_train + n_val],
        "test": valid[n_train + n_val :],
    }

    for split_name, records in splits.items():
        path = processed_dir / f"{split_name}.json"
        with open(path, "w") as f:
            json.dump(records, f, indent=2)
        logger.info(f"  {split_name}: {len(records)} samples -> {path}")

    logger.info(f"\nDataset preparation complete. Total: {len(valid)} samples.")
    print(f"\nTotal samples : {len(valid)}")
    print(f"Train         : {len(splits['train'])}")
    print(f"Val           : {len(splits['val'])}")
    print(f"Test          : {len(splits['test'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and prepare MedEase datasets")
    parser.add_argument("--raw_dir", default="data/raw", help="Directory for raw downloaded data")
    parser.add_argument("--processed_dir", default="data/processed", help="Directory for processed splits")
    parser.add_argument("--synthetic_count", type=int, default=1000, help="Number of synthetic reports to generate")
    args = parser.parse_args()
    main(args)
