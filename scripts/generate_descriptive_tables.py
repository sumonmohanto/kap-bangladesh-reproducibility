#!/usr/bin/env python3
"""Generate manuscript Tables 1, 2, 4, 5, and 6 from the de-identified CSV.

Table 1 is a framework table defined by the study protocol. Tables 2, 4, 5,
and 6 are calculated from the released survey responses. Outputs are aggregate
CSV files in ../results/. No respondent-level output is written.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "deidentified_survey.csv"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
N_EXPECTED = 550
USD_PER_BDT = 1 / 118.60

TABLE1_ROWS = [
    ("Improved housing", "Ventilation, shade structures, or cooling systems"),
    ("Heat stress mitigation", "Provision of shade, water sprinkling"),
    ("Improved breeds", "Use of climate-resilient livestock breeds"),
    ("Manure management", "Composting or biogas production"),
    ("Feed management", "Improved fodder storage and balanced feeding"),
    ("Water management", "Access to clean and sufficient water"),
    ("Animal health management", "Vaccination, disease prevention, and routine veterinary care"),
    ("Grazing or pasture management", "Controlled grazing and improved pasture use for sustainability"),
    ("Record keeping and farm monitoring", "Systematic records of production, feeding, health, and farm activities"),
    ("Climate risk preparedness", "Emergency plans to manage climate-related shocks"),
]

KNOWLEDGE = [
    ("Knowledge of climate-smart livestock", "A_S1_Knowledge_CSL", "binary"),
    ("Knowledge of the components of climate-smart livestock", "A_S2_Knowledge_Contents_CSL", "binary"),
    ("Knowledge of greenhouse gas (GHG) emissions", "A_S3_Knowledge_GHG", "binary"),
    ("Correct identification of methane as the main livestock GHG", "A_S4_Knowledge_Dominant_GHG", "methane"),
    ("Knowledge of livestock housing", "A_S5_Knowledge_Housing", "binary"),
    ("Knowledge of livestock water management", "A_S6_Knowledge_Water", "binary"),
    ("Knowledge of livestock feeding practices", "A_S7_Knowledge_Feeding", "binary"),
    ("Knowledge of livestock breeds", "A_S8_Knowledge_Breeds", "binary"),
    ("Knowledge of livestock health management", "A_S9_Knowledge_Health", "binary"),
    ("Knowledge of livestock manure management", "A_S10_Knowledge_Manure", "binary"),
    ("Knowledge of drought and flood impacts", "A_S11_Knowledge_DroughtFlood", "binary"),
    ("Knowledge of livestock disease risks", "A_S12_Knowledge_DiseaseRisk", "binary"),
    ("Knowledge of information sources", "A_S13_Knowledge_InfoSources", "binary"),
]

ATTITUDE = [
    ("Climate-smart livestock practices are important", "B_S1_Att_Importance"),
    ("Willing to adopt new climate-smart livestock practices", "B_S2_Att_WillingAdopt"),
    ("Methane reduction is a priority in livestock production", "B_S3_Att_MethanePriority"),
    ("Climate-related risks significantly affect livestock production", "B_S4_Att_RiskPerception"),
    ("Climate-smart livestock practices are effective", "B_S5_Att_Efficacy"),
    ("Climate-smart livestock practices are cost-effective", "B_S6_Att_CostEffectiveness"),
    ("Community support exists for the use of climate-smart livestock practices", "B_S7_Att_SocialNorms"),
    ("Confidence in the ability to implement climate-smart livestock practices", "B_S8_Att_SelfEfficacy"),
    ("Willingness to invest resources in climate-smart livestock practices", "B_S9_Att_WillingnessInvest"),
    ("Government or NGO support is necessary for adopting climate-smart livestock practices", "B_S10_Att_GovNGOSupport"),
]

PRACTICE = [
    ("Use of climate-smart livestock practices", "C_S1_Prac_CSL"),
    ("Practice of proper livestock housing management", "C_S2_Prac_Housing"),
    ("Ensuring an adequate and clean water supply for livestock", "C_S3_Prac_Water"),
    ("Adoption of appropriate livestock feeding practices", "C_S4_Prac_Feeding"),
    ("Use of suitable or improved livestock breeds for enhanced productivity", "C_S5_Prac_Breeds"),
    ("Practice of proper animal health care and disease prevention measures", "C_S6_Prac_Health"),
    ("Adoption of proper manure handling and management practices", "C_S7_Prac_Manure"),
    ("Application of appropriate grazing or pasture management practices", "C_S8_Prac_Grazing"),
    ("Maintenance of records related to livestock production and management", "C_S9_Prac_RecordKeeping"),
    ("Existence of emergency preparedness plans for climate-related events or livestock emergencies", "C_S10_Prac_EmergencyPlans"),
    ("Use of biogas systems in livestock operations", "C_S11_Prac_Biogas"),
    ("Practice of composting manure or organic waste", "C_S12_Prac_Composting"),
]


def percent(n: int, total: int) -> str:
    return f"{n} ({100 * n / total:.1f})"


def continuous_summary(series: pd.Series) -> tuple[str, str]:
    x = pd.to_numeric(series, errors="raise")
    mean, sd = x.mean(), x.std(ddof=1)
    median, q1, q3 = x.median(), x.quantile(.25), x.quantile(.75)
    return (f"{mean:.2f} ± {sd:.2f}", f"{median:.1f} ({q1:.1f}-{q3:.1f})")


def table2(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    age = pd.to_numeric(df["A_Q1_Age"])
    family = pd.to_numeric(df["A_Q4_Family_size"])
    farm_size = pd.to_numeric(df["A_Q7_Farm_size"])
    experience = pd.to_numeric(df["A_Q10_Farming_Experience"])
    income = pd.to_numeric(df["A_Q11_Annual_Agricultural_Income_(BDT)"])

    age_group = pd.cut(age, [0, 39, 59, np.inf], labels=["20-39", "40-59", "≥60"])
    family_group = pd.cut(family, [0, 4, 6, np.inf], labels=["Small (3-4)", "Medium (5-6)", "Large (7-8)"])
    education = pd.to_numeric(df["A_Q5_Education"]).map({1: "Illiterate", 2: "Primary", 3: "Secondary", 4: "Higher secondary"})
    farm_size_group = pd.cut(farm_size, [0, 2, 4, np.inf], labels=["Small (1-2)", "Medium (3-4)", "Large (5-8)"])
    experience_group = pd.cut(experience, [0, 10, 20, np.inf], labels=["Low (≤10)", "Medium (11-20)", "High (>20)"])
    farmer_type = pd.to_numeric(df["A_Q8_Farmer_type"]).map({1: "Smallholder (≤4 animals)", 2: "Medium-scale (5-6 animals)", 3: "Large-scale (≥7 animals)"})
    occupation = pd.to_numeric(df["A_Q9_Occupation"]).map({1: "Agriculture", 2: "Business", 3: "Job"})
    income_group = pd.cut(income, [-np.inf, 100000, 200000, np.inf], labels=["Low", "Medium", "High"])

    age_sum = continuous_summary(age)
    family_sum = continuous_summary(family)
    farm_sum = continuous_summary(farm_size)
    experience_sum = continuous_summary(experience)
    income_mean, income_median = continuous_summary(income)
    income_sum = (f"{income.mean():,.2f} ± {income.std(ddof=1):,.2f} BDT "
                  f"(USD {income.mean()*USD_PER_BDT:,.0f} ± {income.std(ddof=1)*USD_PER_BDT:,.0f})",
                  f"{income.median():,.1f} BDT (USD {income.median()*USD_PER_BDT:,.0f}) "
                  f"[{income.quantile(.25):,.1f}-{income.quantile(.75):,.1f} BDT "
                  f"(USD {income.quantile(.25)*USD_PER_BDT:,.0f}-{income.quantile(.75)*USD_PER_BDT:,.0f})]")

    rows = []
    def add(var, group, series, order, summaries=None, reindex=None):
        counts = series.value_counts(dropna=False)
        if reindex is not None:
            counts = counts.reindex(reindex, fill_value=0)
        for cat in order:
            count = int(counts.get(cat, 0))
            summary = summaries or ("-", "-")
            rows.append({"Variable": var, "Category": cat, "N (%)": percent(count, n),
                         "Mean ± SD": summary[0], "Median (IQR)": summary[1]})

    add("Age (years)", age_group, age_group, ["20-39", "40-59", "≥60"], age_sum, ["20-39", "40-59", "≥60"])
    add("Gender", None, pd.to_numeric(df["A_Q2_Gender"]).map({1: "Male", 2: "Female"}), ["Male", "Female"])
    add("Marital status", None, pd.to_numeric(df["A_Q3_Marital_status"]).map({1: "Married", 2: "Unmarried", 3: "Divorced"}), ["Married", "Unmarried", "Divorced"])
    add("Family size", None, family_group, ["Small (3-4)", "Medium (5-6)", "Large (7-8)"], family_sum,
        ["Small (3-4)", "Medium (5-6)", "Large (7-8)"])
    add("Education", None, education, ["Illiterate", "Primary", "Secondary", "Higher secondary"])
    add("Farm size", None, farm_size_group, ["Small (1-2)", "Medium (3-4)", "Large (5-8)"], farm_sum,
        ["Small (1-2)", "Medium (3-4)", "Large (5-8)"])
    add("Farming experience (years)", None, experience_group, ["Low (≤10)", "Medium (11-20)", "High (>20)"], experience_sum,
        ["Low (≤10)", "Medium (11-20)", "High (>20)"])
    add("Farm type", None, df["A_Q6_Farm_type"].astype(str).str.strip(), ["Cattle", "Goat", "Duck", "Poultry", "Buffalo", "Sheep"])
    add("Farmer type", None, farmer_type, ["Smallholder (≤4 animals)", "Medium-scale (5-6 animals)", "Large-scale (≥7 animals)"])
    add("Occupation", None, occupation, ["Agriculture", "Business", "Job"])
    income_order = ["Low", "Medium", "High"]
    income_labs = {"Low": "Low (≤100,000 BDT; ≤USD 843)",
                   "Medium": "Medium (100,001-200,000 BDT; USD 844-1,686)",
                   "High": "High (>200,000 BDT; >USD 1,686)"}
    add("Annual agricultural income [BDT (USD equivalent)]", None, income_group, income_order, income_sum, income_order)
    add("Animal health training", None, pd.to_numeric(df["A_Q12_Received_Training_on_Animal_Health"]).map({1: "Yes", 0: "No"}), ["Yes", "No"])
    out = pd.DataFrame(rows)
    income_mask = out["Variable"].eq("Annual agricultural income [BDT (USD equivalent)]")
    out.loc[income_mask, "Category"] = out.loc[income_mask, "Category"].map(income_labs)
    assert all(sum(int(x.split(" ")[0]) for x in out.loc[out.Variable == var, "N (%)"]) == n
               for var in out.Variable.unique())
    return out


def frequency_table(df: pd.DataFrame, items, choices, domain: str) -> pd.DataFrame:
    n = len(df)
    rows = []
    for label, column, *kind in items:
        if kind and kind[0] == "methane":
            values = pd.to_numeric(df[column], errors="raise").eq(1).astype(int)
        else:
            values = pd.to_numeric(df[column], errors="raise")
        counts = values.value_counts().reindex(choices, fill_value=0)
        row = {"Items": label}
        for code, choice in choices.items():
            row[f"{choice} / n (%)"] = percent(int(counts.loc[code]), n)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(DATA)
    if len(df) != N_EXPECTED:
        raise ValueError(f"Expected {N_EXPECTED} observations; found {len(df)}")
    if set(["Serial_no", "Name_of_respondent", "Contact_number", "Upazila"]) & set(df.columns):
        raise ValueError("A direct-identifier column is present; refusing to process")

    pd.DataFrame(TABLE1_ROWS, columns=["Indicators", "Description"]).to_csv(OUT / "table1_cslm_indicators.csv", index=False)
    table2(df).to_csv(OUT / "table2_sample_characteristics.csv", index=False)
    table4 = frequency_table(df, KNOWLEDGE, {1: "Yes/correct", 0: "No/incorrect"}, "Knowledge")
    table4.to_csv(OUT / "table4_knowledge_item_frequencies.csv", index=False)
    table5 = frequency_table(df, [(label, col) for label, col in ATTITUDE],
                             {1: "Strongly disagree", 2: "Disagree", 3: "Neutral", 4: "Agree", 5: "Strongly agree"}, "Attitude")
    table5.to_csv(OUT / "table5_attitude_item_frequencies.csv", index=False)
    table6 = frequency_table(df, [(label, col) for label, col in PRACTICE],
                             {0: "Never", 1: "Rarely", 2: "Sometimes", 3: "Often", 4: "Always"}, "Practice")
    table6.to_csv(OUT / "table6_practice_item_frequencies.csv", index=False)

    # Validation checks: each item response distribution must account for all respondents.
    for name, result in [("Table 4", table4), ("Table 5", table5), ("Table 6", table6)]:
        cols = [c for c in result.columns if c != "Items"]
        for _, row in result.iterrows():
            total = sum(int(str(row[c]).split(" ")[0]) for c in cols)
            if total != N_EXPECTED:
                raise AssertionError(f"{name} response counts sum to {total}, expected {N_EXPECTED}")
    print("Generated aggregate table CSVs:")
    for name in ["table1_cslm_indicators.csv", "table2_sample_characteristics.csv",
                 "table4_knowledge_item_frequencies.csv", "table5_attitude_item_frequencies.csv",
                 "table6_practice_item_frequencies.csv"]:
        print(f"- {OUT / name}")
    print("All item-frequency rows account for 550 respondents.")


if __name__ == "__main__":
    main()
