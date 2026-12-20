#!/usr/bin/env python3
"""Create a de-identified Excel workbook with Data and Codebook worksheets.

Input is the public-release CSV only. The script never reads the private source
workbook and creates no direct identifiers or location crosswalks.
"""
from pathlib import Path
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / 'data' / 'deidentified_survey.csv'
OUT = ROOT / 'data' / 'deidentified_survey_with_codebook.xlsx'

DESCRIPTIONS = {
    'Village': ('Pseudonymous village cluster code', 'Cluster identifier',
                'Untagged alphanumeric codes V001–V044; codes have no released geographic crosswalk.'),
    'Union': ('Pseudonymous union stratum code', 'Cluster identifier',
              'Untagged alphanumeric codes U01–U17; codes have no released geographic crosswalk.'),
    'A_Q1_Age': ('Age of respondent in years', 'Section A: respondent characteristics', 'Years; numerical age.'),
    'A_Q2_Gender': ('Gender of respondent', 'Section A: respondent characteristics', '1 = Male; 2 = Female.'),
    'A_Q3_Marital_status': ('Marital status of respondent', 'Section A: respondent characteristics',
                            '1 = Married; 2 = Unmarried; 3 = Divorced. Only code 1 is observed in the released data.'),
    'A_Q4_Family_size': ('Number of household members', 'Section A: household characteristics', 'Number of people.'),
    'A_Q5_Education': ('Highest reported education category', 'Section A: respondent characteristics',
                       '1 = Illiterate; 2 = Primary; 3 = Secondary; 4 = Higher secondary.'),
    'A_Q6_Farm_type': ('Livestock type reported for the farm', 'Section A: farm characteristics',
                       'Text categories: Buffalo, Cattle, Duck, Goat, Poultry, Sheep.'),
    'A_Q7_Farm_size': ('Number of animals owned', 'Section A: farm characteristics', 'Number of animals.'),
    'A_Q8_Farmer_type': ('Farm scale category by number of animals', 'Section A: farm characteristics',
                         '1 = Smallholder (≤4); 2 = Medium-scale (5–6); 3 = Large-scale (≥7).'),
    'A_Q9_Occupation': ('Primary occupation', 'Section A: respondent characteristics',
                        '1 = Agriculture; 2 = Business; 3 = Job/salaried employment.'),
    'A_Q10_Farming_Experience': ('Farming experience in years', 'Section A: respondent characteristics', 'Years.'),
    'A_Q11_Annual_Agricultural_Income_(BDT)': ('Self-reported total agricultural income during the preceding 12 months',
                        'Section A: income',
                        'Bangladeshi taka (BDT), from crop and livestock activities. Job/salary, business, and other non-agricultural income excluded. Not checked against records.'),
    'A_Q12_Received_Training_on_Animal_Health': ('Self-reported receipt of animal-health training', 'Section A: training',
                        '0 = No; 1 = Yes. No provider, duration, curriculum, timing, or frequency was recorded.'),
}
KNOWLEDGE_ITEMS = {
    'A_S1_Knowledge_CSL': 'Self-reported awareness of climate-smart livestock management',
    'A_S2_Knowledge_Contents_CSL': 'Self-reported awareness of climate-smart livestock components',
    'A_S3_Knowledge_GHG': 'Self-reported awareness of greenhouse-gas emissions from livestock',
    'A_S4_Knowledge_Dominant_GHG': 'Multiple-choice response identifying the main greenhouse gas emitted from livestock',
    'A_S5_Knowledge_Housing': 'Self-reported awareness of livestock housing',
    'A_S6_Knowledge_Water': 'Self-reported awareness of livestock water management',
    'A_S7_Knowledge_Feeding': 'Self-reported awareness of livestock feeding practices',
    'A_S8_Knowledge_Breeds': 'Self-reported awareness of livestock breeds',
    'A_S9_Knowledge_Health': 'Self-reported awareness of animal-health management',
    'A_S10_Knowledge_Manure': 'Self-reported awareness of manure management',
    'A_S11_Knowledge_DroughtFlood': 'Self-reported awareness of drought and flood risks',
    'A_S12_Knowledge_DiseaseRisk': 'Self-reported awareness of climate-related disease risks',
    'A_S13_Knowledge_InfoSources': 'Self-reported access to information sources about climate-smart livestock practices',
}
ATTITUDE_ITEMS = {
    'B_S1_Att_Importance': 'Climate-smart livestock practices are important',
    'B_S2_Att_WillingAdopt': 'Willingness to adopt new climate-smart livestock practices',
    'B_S3_Att_MethanePriority': 'Reducing methane emissions from livestock should be a priority',
    'B_S4_Att_RiskPerception': 'Perceived effects of climate-related risks on livestock production',
    'B_S5_Att_Efficacy': 'Perceived effectiveness of climate-smart livestock practices',
    'B_S6_Att_CostEffectiveness': 'Perceived cost-effectiveness of climate-smart practices',
    'B_S7_Att_SocialNorms': 'Perceived community support for climate-smart livestock practices',
    'B_S8_Att_SelfEfficacy': 'Perceived ability to implement climate-smart livestock practices',
    'B_S9_Att_WillingnessInvest': 'Willingness to invest resources in climate-smart practices',
    'B_S10_Att_GovNGOSupport': 'Perceived need for government or NGO support to adopt climate-smart practices',
}
PRACTICE_ITEMS = {
    'C_S1_Prac_CSL': 'Frequency of using climate-smart livestock practices',
    'C_S2_Prac_Housing': 'Frequency of practicing proper housing management',
    'C_S3_Prac_Water': 'Frequency of ensuring adequate and clean water supply',
    'C_S4_Prac_Feeding': 'Frequency of following appropriate feeding practices',
    'C_S5_Prac_Breeds': 'Frequency of using suitable or improved livestock breeds',
    'C_S6_Prac_Health': 'Frequency of practicing animal-health care and disease prevention',
    'C_S7_Prac_Manure': 'Frequency of following proper manure-management practices',
    'C_S8_Prac_Grazing': 'Frequency of applying appropriate grazing or pasture management',
    'C_S9_Prac_RecordKeeping': 'Frequency of maintaining livestock production and management records',
    'C_S10_Prac_EmergencyPlans': 'Frequency of having plans for climate events or livestock emergencies',
    'C_S11_Prac_Biogas': 'Frequency of using biogas systems in livestock operations',
    'C_S12_Prac_Composting': 'Frequency of composting manure or organic waste',
}


def spec_for(column: str):
    if column in DESCRIPTIONS:
        label, domain, coding = DESCRIPTIONS[column]
        return label, domain, coding, 'Survey response; see coding/units.'
    if column in KNOWLEDGE_ITEMS:
        if column == 'A_S4_Knowledge_Dominant_GHG':
            coding = '1 = Methane (scored 1 in the composite); 2 = CO₂; 3 = N₂O; 4 = Do not know (other responses scored 0).'
        else:
            coding = '0 = No/incorrect; 1 = Yes/correct. This variable reflects self-reported awareness/access for most items.'
        return KNOWLEDGE_ITEMS[column], 'Section B: knowledge items', coding, 'The 13 items together form the study-specific knowledge composite; some items assess self-reported awareness or access rather than objective facts.'
    if column in ATTITUDE_ITEMS:
        return ATTITUDE_ITEMS[column], 'Section C: attitude item', '1 = Strongly disagree; 2 = Disagree; 3 = Neutral; 4 = Agree; 5 = Strongly agree.', 'Original five-category response retained.'
    if column in PRACTICE_ITEMS:
        return PRACTICE_ITEMS[column], 'Section D: practice item', '0 = Never; 1 = Rarely; 2 = Sometimes; 3 = Often; 4 = Always.', 'Original five-category response retained; not independently verified.'
    raise KeyError(f'No codebook entry for {column}')


def main():
    data = pd.read_csv(CSV)
    records = []
    for col in data.columns:
        label, domain, coding, note = spec_for(col)
        observed = ', '.join(map(str, sorted(data[col].dropna().unique().tolist(), key=lambda x: str(x))))
        records.append({'Variable name': col, 'Description / label': label, 'Questionnaire domain': domain,
                        'Coding / units': coding, 'Observed values in release': observed,
                        'Missing values (n)': int(data[col].isna().sum()), 'Notes': note})
    codebook = pd.DataFrame(records)
    with pd.ExcelWriter(OUT, engine='openpyxl') as writer:
        data.to_excel(writer, sheet_name='Data', index=False)
        codebook.to_excel(writer, sheet_name='Codebook', index=False)
        wb = writer.book
        for ws in wb.worksheets:
            ws.freeze_panes = 'A2'
            ws.auto_filter.ref = ws.dimensions
            ws.sheet_view.showGridLines = False
            for cell in ws[1]:
                cell.font = Font(name='Aptos', bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='244A5A')
                cell.alignment = Alignment(vertical='center', wrap_text=True)
            ws.row_dimensions[1].height = 34
            if ws.title == 'Codebook':
                widths = [38, 52, 32, 78, 42, 18, 80]
                for i, width in enumerate(widths, 1):
                    ws.column_dimensions[get_column_letter(i)].width = width
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        c.alignment = Alignment(vertical='top', wrap_text=True)
            else:
                for i, col in enumerate(data.columns, 1):
                    ws.column_dimensions[get_column_letter(i)].width = min(max(len(str(col)) + 2, 12), 36)
                table = Table(displayName='DeidentifiedData', ref=ws.dimensions)
                table.tableStyleInfo = TableStyleInfo(name='TableStyleMedium2', showRowStripes=True,
                                                       showColumnStripes=False)
                ws.add_table(table)
    # Validate the workbook structure and confirm every dataset field is documented.
    check = pd.ExcelFile(OUT)
    assert check.sheet_names == ['Data', 'Codebook']
    assert len(codebook) == len(data.columns)
    reread = pd.read_excel(OUT, sheet_name='Data')
    assert reread.shape == data.shape
    print(f'Wrote {OUT} with {len(data)} records, {len(data.columns)} documented variables, and sheets Data/Codebook.')


if __name__ == '__main__':
    main()
