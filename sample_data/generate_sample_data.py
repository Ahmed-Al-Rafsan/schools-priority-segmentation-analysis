"""
Generate a synthetic sample dataset for the public repository.

This script creates 100 fake school records that match the schema and
statistical shape of real Australian school data, so that the analysis
pipeline (priority_scoring_analysis.py) can be run end-to-end without
needing the real, private dataset.

All school names, suburbs, emails, and identifiers are randomly generated
and do not correspond to real institutions.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 100

states = ['NSW', 'VIC', 'QLD', 'WA', 'SA', 'TAS', 'NT', 'ACT']
state_weights = [0.30, 0.22, 0.18, 0.12, 0.08, 0.04, 0.03, 0.03]

sectors = ['Government', 'Catholic', 'Independent']
sector_weights = [0.66, 0.18, 0.16]

types = ['Primary', 'Secondary', 'Combined', 'Special']
type_weights = [0.62, 0.20, 0.15, 0.03]

geolocations = ['Major Cities', 'Inner Regional', 'Outer Regional', 'Remote', 'Very Remote']
geo_weights = [0.60, 0.22, 0.12, 0.04, 0.02]

# Fake naming components
name_prefixes = ['Northbrook', 'Riverbend', 'Cedarvale', 'Goldfields', 'Karratha',
                 'Stonefield', 'Pinegrove', 'Maranoa', 'Tanami', 'Eaglehawk',
                 'Bluegum', 'Wattlecreek', 'Tindal', 'Yarralin', 'Cobargo',
                 'Marrabel', 'Coolibah', 'Galway', 'Halls Park', 'Echuca West']
name_suffixes = ['Primary School', 'Secondary College', 'Community School',
                 'District High School', 'Christian College', 'Public School',
                 'Education Campus', 'School', 'Independent School']

suburbs = ['Brookvale', 'Eastfield', 'Glenwood', 'Highton', 'Karratha South',
           'Lakeshore', 'Maitland West', 'Newhaven', 'Oakridge', 'Parkridge',
           'Quailton', 'Redcliffe Heights', 'Stonyfell', 'Tarneit North',
           'Valley View', 'Westbrook', 'Yarra Junction', 'Zillmere']

# Generate rows
rows = []
for i in range(N):
    state = np.random.choice(states, p=state_weights)
    sector = np.random.choice(sectors, p=sector_weights)
    school_type = np.random.choice(types, p=type_weights)
    geo = np.random.choice(geolocations, p=geo_weights)

    # Make Indigenous % correlate with remoteness and state (NT skewed high)
    if state == 'NT':
        base_indig = np.random.beta(2, 1) * 100
    elif geo in ['Remote', 'Very Remote']:
        base_indig = np.random.beta(2, 2) * 100
    elif geo == 'Outer Regional':
        base_indig = np.random.beta(1.5, 8) * 100
    else:
        base_indig = np.random.beta(1, 12) * 100
    indigenous_pct = round(min(base_indig, 100), 1)

    # ICSEA: lower for higher Indigenous %, lower for remote
    icsea_base = 1020
    icsea_base -= indigenous_pct * 2.5
    if geo in ['Remote', 'Very Remote']:
        icsea_base -= 80
    icsea = round(np.clip(icsea_base + np.random.normal(0, 50), 600, 1250))

    # Enrolments
    if school_type == 'Special':
        enrolments = int(np.clip(np.random.normal(80, 40), 10, 300))
    elif geo in ['Remote', 'Very Remote']:
        enrolments = int(np.clip(np.random.normal(120, 80), 10, 600))
    else:
        enrolments = int(np.clip(np.random.normal(450, 250), 50, 2500))

    # LBOTE % - higher in major cities
    if geo == 'Major Cities':
        lbote = round(np.clip(np.random.normal(35, 20), 0, 95), 1)
    else:
        lbote = round(np.clip(np.random.normal(8, 7), 0, 60), 1)

    # Staff scaled to enrolments
    teaching_staff = round(max(enrolments / 14 + np.random.normal(0, 3), 2), 1)
    fte_teaching = round(teaching_staff * np.random.uniform(0.85, 0.98), 1)

    # SEA quarters - rough split
    bottom_sea = round(np.clip(np.random.normal(30 - (icsea - 1000) / 10, 12), 0, 95), 1)

    name = f"{np.random.choice(name_prefixes)} {np.random.choice(name_suffixes)}"
    suburb = np.random.choice(suburbs)
    has_email = np.random.rand() < 0.94
    email = f"admin{i:03d}@school-demo.example" if has_email else None

    rows.append({
        'School Name': name,
        'Suburb': suburb,
        'State': state,
        'Postcode': np.random.randint(2000, 7999),
        'School Sector': sector,
        'School Type': school_type,
        'Geolocation': geo,
        'ICSEA': icsea,
        'Total Enrolments': enrolments,
        'Indigenous Enrolments (%)': indigenous_pct,
        'Language Background Other Than English - Yes (%)': lbote,
        'Teaching Staff': teaching_staff,
        'Full Time Equivalent Teaching Staff': fte_teaching,
        'Bottom SEA Quarter (%)': bottom_sea,
        'Email': email,
    })

df = pd.DataFrame(rows)

OUT_PATH = 'sample_schools_synthetic.csv'
df.to_csv(OUT_PATH, index=False)
print(f"Wrote {len(df)} synthetic rows to {OUT_PATH}")
print()
print("Preview:")
print(df.head())
print()
print("Indigenous % distribution:")
print(df['Indigenous Enrolments (%)'].describe())
