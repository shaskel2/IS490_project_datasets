"""
Builds long-format CSVs from transcribed IC3 annual report tables.

Sources:
  2022 IC3 Report  -> 2020, 2021, 2022 data
  2024 IC3 Report  -> 2023, 2024 data (also cross-validates 2022)
  2025 IC3 Report  -> 2025 data, incl. AI-related descriptor
"""

import pandas as pd
from pathlib import Path

# Raw data transcribed from IC3 annual report PDFs

# Complaint counts by category. Order is: (2020, 2021, 2022, 2023, 2024, 2025)
COUNTS = {
    "Advanced Fee":              (13020, 11034, 11264, 8045,  7097,  7762),
    "BEC":                       (19369, 19954, 21832, 21489, 21442, 24768),
    "Botnet":                    (None,  None,  568,   540,   587,   715),
    "Confidence/Romance":        (23751, 24299, 19021, 17823, 17910, 23159),
    "Credit Card/Check Fraud":   (17614, 16750, 22985, 13718, 12876, 18774),
    "Crimes Against Children":   (3202,  2167,  2587,  2361,  4472,  None),
    "Data Breach":               (2794,  1287,  2795,  3727,  3204,  3963),
    "Employment":                (16879, 15253, 14946, 15443, 20044, 24688),
    "Extortion":                 (76741, 39360, 39416, 48223, 86415, 89129),
    "Government Impersonation":  (12827, 11335, 11554, 14190, 17367, 32424),
    "Harassment/Stalking":       (None,  None,  11779, 9587,  11672, 21557),
    "Identity Theft":            (43330, 51629, 27922, 19778, 21403, 31675),
    "Investment":                (8788,  20561, 30529, 39570, 47919, 72984),
    "IPR/Copyright/Counterfeit": (4213,  4270,  2183,  1498,  1583,  2386),
    "Lottery/Sweepstakes":       (8501,  5991,  5650,  4168,  3690,  5623),
    "Malware":                   (1423,  810,   762,   659,   441,   893),
    "Non-Payment/Non-Delivery":  (108869, 82478, 51679, 50523, 49572, 56478),
    "Other":                     (10372, 12346, 9966,  8808,  12318, 20031),
    "Overpayment":               (10988, 6108,  6183,  4144,  2705,  2194),
    "Personal Data Breach":      (45330, 51829, 58859, 55851, 64882, 67456),
    "Phishing/Spoofing":         (269560, 342494, 321136, 298878, 193407, 191561),
    "Ransomware":                (2474,  3729,  2385,  2825,  3156,  3611),
    "Real Estate":               (13638, 11578, 11727, 9521,  9359,  12368),
    "SIM Swap":                  (None,  None,  2026,  1075,  982,   971),
    "Tech/Customer Support":     (15421, 23903, 32538, 37560, 36002, 47794),
    "Threats of Violence":       (None,  None,  2224,  1697,  1360,  4826),
    "Charity":                   (None,  None,  None,  None,  None,  662),
}

# Losses (USD) by category. Same tuple order as COUNTS.
# Phishing/Spoofing 2020-2022: summed from originally separate Phishing + Spoofing rows
#   2020: 54241075 + 216513728 = 270754803
#   2021: 44213707 + 82169806  = 126383513
#   2022: 52089159 + 107926252 = 160015411
LOSSES = {
    "Advanced Fee":              (83215405,    98694137,    104325444,   134516577,   102074512,   155910852),
    "BEC":                       (1866642107,  2395953296,  2742354049,  2946830270,  2770151146,  3046598558),
    "Botnet":                    (None,        None,        17099378,    22422708,    8860202,     13859049),
    "Confidence/Romance":        (600249821,   956039739,   735882192,   652544805,   672009052,   929287469),
    "Credit Card/Check Fraud":   (129820792,   172998385,   264148905,   173627614,   199889841,   282670235),
    "Crimes Against Children":   (660044,      198950,      577464,      2031485,     519424,      None),
    "Data Breach":               (128916648,   151568225,   459321859,   534397222,   364855818,   435240992),
    "Employment":                (62314015,    47231023,    52204269,    70234079,    264223271,   362934762),
    "Extortion":                 (70935939,    60577741,    54335128,    74821835,    143185736,   122499133),
    "Government Impersonation":  (109938030,   142643253,   240553091,   394050518,   405624084,   797943193),
    "Harassment/Stalking":       (None,        None,        5621402,     9677332,     10611223,    27707167),
    "Identity Theft":            (219484699,   278267918,   189205793,   126203809,   174354745,   185832657),
    "Investment":                (336469000,   1455943193,  3311742206,  4570275683,  6570639864,  8648617756),
    "IPR/Copyright/Counterfeit": (5910617,     16365011,    4591177,     7555329,     8715512,     26667006),
    "Lottery/Sweepstakes":       (61111319,    71289089,    83602376,    94502836,    102212250,   194147851),
    "Malware":                   (6904054,     5596889,     9326482,     1213317,     1365945,     19370572),
    "Non-Payment/Non-Delivery":  (265011249,   337493071,   281770073,   309648416,   785436888,   503373587),
    "Other":                     (101523082,   75837524,    117686789,   240053059,   280278325,   512146819),
    "Overpayment":               (51039922,    33407671,    38335772,    27955195,    21452521,    22898075),
    "Personal Data Breach":      (194473055,   517021289,   742438136,   744219879,   1453296303,  1314923988),
    "Phishing/Spoofing":         (270754803,   126383513,   160015411,   18728550,    70013036,    215843126),
    "Ransomware":                (29157405,    49207908,    34353237,    59641384,    12473156,    32320105),
    "Real Estate":               (213196082,   350328166,   396932821,   145243348,   173586820,   275110419),
    "SIM Swap":                  (None,        None,        72652571,    48798103,    25983946,    17366758),
    "Tech/Customer Support":     (146477709,   347657432,   806551993,   924512658,   1464755976,  2134675818),
    "Threats of Violence":       (None,        None,        4972099,     13531178,    1842186,     9509532),
    "Charity":                   (None,        None,        None,        None,        None,        7907609),
}

# AI classification. Based on whether the fraud mechanism depends on text quality, persona generation, or voice cloning (susceptible), or on technical attack vectors where AI provides little uplift (neutral).
AI_SUSCEPTIBLE = [
    "BEC",
    "Confidence/Romance",
    "Government Impersonation",
    "Investment",
    "Tech/Customer Support",
    "Phishing/Spoofing",
    "Employment",
]

AI_NEUTRAL = [
    "Credit Card/Check Fraud",
    "Non-Payment/Non-Delivery",
    "Ransomware",
    "Malware",
    "Real Estate",
    "Lottery/Sweepstakes",
    "Advanced Fee",
]


def classify(category):
    if category in AI_SUSCEPTIBLE:
        return "AI-susceptible"
    if category in AI_NEUTRAL:
        return "AI-neutral"
    return "Ambiguous"

#This builds the long one w/ cat
def build_long(data_dict, value_name):
    years = (2020, 2021, 2022, 2023, 2024, 2025)
    rows = []
    for category, vals in data_dict.items():
        for yr, v in zip(years, vals):
            rows.append({
                "year": yr,
                "category": category,
                value_name: v,
                "ai_classification": classify(category),
                "period": "pre-shock" if yr <= 2022 else "post-shock",
            })
    return pd.DataFrame(rows)

# Main
def main():
    here = Path(__file__).resolve().parent
    out_dir = here.parent / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    counts_long = build_long(COUNTS, "complaints")
    losses_long = build_long(LOSSES, "losses_usd")

    counts_long.to_csv(out_dir / "ic3_complaints_long.csv", index=False)
    losses_long.to_csv(out_dir / "ic3_losses_long.csv", index=False)

    combined = counts_long.merge(
        losses_long[["year", "category", "losses_usd"]],
        on=["year", "category"],
        how="left",
    )
    combined["loss_per_complaint"] = (
        combined["losses_usd"] / combined["complaints"]
    ).where(combined["complaints"].notna() & (combined["complaints"] > 0))
    combined.to_csv(out_dir / "ic3_combined_long.csv", index=False)

    print(f"Saved to {out_dir}")
    print(f"  AI-susceptible: {len(AI_SUSCEPTIBLE)} categories")
    print(f"  AI-neutral:     {len(AI_NEUTRAL)} categories")

#Main run
if __name__ == "__main__":
    main()
