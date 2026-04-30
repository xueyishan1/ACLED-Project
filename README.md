# From Revolution to Civil War: A Data-Driven Analysis of Armed Conflict in Sudan, 2019–2025

**Course:** POLI3148 — Data Science in Politics and Public Administration  
**Author:** Xue Yishan (UID: 3035951404)  
**Submission:** Assignment 1  

---

## Project Overview

This project applies data science methods to analyze the trajectory of armed conflict in Sudan from January 2019 to April 2025, using event-level data from the Armed Conflict Location and Event Data Project (ACLED). The analysis traces Sudan's progression through three distinct political phases — a post-revolution transition, a military coup and consolidation period, and a full-scale civil war — examining how conflict intensity, geographic distribution, civilian targeting, and actor behavior changed across each phase.

The central deliverable is an interactive HTML report (`docs/index.html`) that presents a coherent analytical narrative supported by nine interactive Plotly visualizations. The report is structured around four research questions and targets approximately 1,500 words of analytical text, with data visualizations serving to enrich rather than replace the written analysis.


---

## Data Sources

**Primary dataset**: Armed Conflict Location and Event Data Project (ACLED)  
- **Retrieval method**:*ACLED Data Export Tool (https://acleddata.com/conflict-data/data-export-tool)  
- **Date of retrieval:** April 23, 2026  
- **Coverage:** Sudan, January 1, 2019 – April 23, 2025  
- **Event types included:** All (Battles, Violence against civilians, Protests, Riots, Explosions/Remote violence, Strategic developments)  
- **Raw size:** 23,767 events × 31 variables  

ACLED records political violence and protest events worldwide, coding dates, actors, locations, fatalities, and event types. Fatality figures represent a conservative minimum of direct violent deaths; indirect mortality is not captured. For a detailed description of ACLED's data generation process and its specific methodology for Sudan, see `code/01_data_cleaning.ipynb`.


---

## Methodology

The analysis follows a sequential pipeline across five Jupyter notebooks before final report generation:

1. **Data cleaning** (`01_data_cleaning.ipynb`): Date parsing, three-phase period labeling, conflict zone aggregation (four zones from Sudan's nineteen states), actor simplification (key belligerents identified from raw actor strings), and binary flags for civil war period and civilian targeting events.

2. **Exploratory data analysis** (`02_exploration.ipynb`): Distribution analysis of event types, temporal patterns, geographic spread, actor prominence, and fatality distribution, informing the four research questions.

3. **Main analysis** (`03_analysis.ipynb`): Phase-by-phase conflict intensity analysis, event-type composition shifts, zone-level fatality comparison, actor attribution of violence against civilians, sub-event type evolution, air/drone strike trend analysis, and SAF vs RSF tactical comparison.

4. **Spatial analysis** (`04_spatial_analysis.ipynb`): RSF geographic footprint mapping, state-level pre-war vs civil war event comparison, and conflict density grid construction.

5. **Report generation** (`generate_dashboard.py`): Python script that aggregates all data into a single JSON payload, renders a self-contained HTML report with embedded Plotly.js interactive charts, and writes the output to `docs/index.html`.

Three analytical periods are defined by political turning points: Phase 1 (January 2019 – October 2021: revolution and transition), Phase 2 (October 2021 – April 2023: coup and consolidation), and Phase 3 (April 2023 – April 2025: civil war). All code is written in Python.

---

## Key Findings

1. **Structural break at April 2023:** The civil war outbreak represents a categorical discontinuity in Sudan's conflict trajectory. Monthly fatalities in Phase 3 are an order of magnitude higher than the preceding phases, and this elevated intensity sustains through the study period's endpoint with no visible downward trend. The 2021 coup's destruction of civilian institutional constraints is the proximate cause of this discontinuity.

2. **Geographic expansion following the RSF's organizational inheritance:** The conflict spread from Khartoum to Darfur, Kordofan, and central Nile corridor states in a pattern determined by the RSF's pre-existing paramilitary infrastructure. Darfur accounts for the largest recorded fatality share among all regions. States with near-zero pre-war conflict history — Al Jazirah, Sennar, White Nile — became active conflict zones only after April 2023.

3. **Civilian targeting as a structural feature:** Violence against civilians constitutes approximately 21 percent of all civil war events and is not evenly distributed across actors. The RSF and allied Arab militias bear the largest recorded share of civilian fatalities, particularly in Darfur, where attack patterns mirror the 2003–2005 Janjaweed violence. The SAF contributes civilian harm primarily through air and drone strikes on populated areas.

4. **Distinct SAF and RSF tactical signatures:** SAF fatalities are concentrated in Explosions/Remote violence (airpower reliance); RSF fatalities peak in Battles and Violence against civilians (territorial seizure and civilian predation). Third-party militias and rebel groups have been progressively drawn into the conflict, adding ethnic and regional dimensions that complicate any bilateral resolution pathway.

---

## Limitations

- **Fatality undercount:** ACLED figures represent a conservative minimum of direct violent deaths and exclude indirect conflict mortality. Independent estimates substantially exceed ACLED figures for comparable periods.
- **Geographic reporting bias:** Events in remote or inaccessible areas — particularly rural Darfur and Kordofan — are systematically undercounted relative to urban centers with functioning communications infrastructure.
- **Actor attribution uncertainty:** In fluid combat environments with multiple co-present armed groups, actor attribution carries inherent uncertainty. ACLED coders make best-effort attributions from available sources, but misattribution cannot be excluded.


---

## Author

**Xue Yishan**  
University of Hong Kong  
UID: 3035951404  
Course: POLI3148 — Data Science in Politics and Public Administration  
Instructor: Prof. Haohan Chen  
Spring 2026
