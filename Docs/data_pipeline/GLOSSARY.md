# Emergency department risk

What is known at an ED arrival, and the two later outcomes: specialist-care diagnosis and death. `train_clean` is one parquet per source: `<label>_train_clean.parquet` (SWED) and `<label>_uu_train_clean.parquet` (UU).

## Patients and visits

### Patient
A person. Sampling, exclusion, and any later train/test split are by patient, so every visit of that person stays together.

### ED visit
One arrival of one patient at an emergency department, with one arrival time.

### Care contact
Any contact with health care, including primary care and hospital clinics. An ED visit is one kind of care contact. The diagnosis outcome uses specialist care only.

### Arrival
The time the ED visit starts. SWED stores it in UTC. UU stores Swedish local time with no time zone.  
Schema:  
ed_arrival_datetime: timestamp[us, tz=UTC]  
In file: 2017-01-04 21:04Z

### Arrival date
The calendar date of the arrival in Swedish local time. The 30-day windows are counted from this date, and the arrival date is day 0.  
Schema:  
ed_arrival_date: date32[day]  
In file: 2017-01-04

### Visit length
How long the ED visit lasted, in minutes. It closes the vitals window. A visit with no length is not kept.  
Schema:  
ed_time_total_minutes: double  
In file: 158.0

### Sex
Male or female. A UU visit recorded as neither is not kept.  
Schema:  
is_male: int32  
In file: 1

### Age
Age in whole years at the ED visit. The ED Atlas only scores ages 18 to 109. UU visits start at 16.  
Schema:  
ed_age: double  
In file: 43.0

### ED visit id
The pipeline's identity of one ED visit inside one subset. UU's own visit id is not unique, so joins use this. It is repeated on both rows when a visit has two complaints.  
Schema:  
ed_visit_id: int64  
In file: 0

## Sources

### SWED
Emergency-department and measurement data from the Stockholm region, joined to Sweden's national patient register and death register.

### UU
Emergency-department, measurement, and care-contact data from Akademiska sjukhuset in Uppsala.

### Patient register
Socialstyrelsen's national register of specialist care contacts and their diagnoses. This is SWED's source for the diagnosis outcome, one row per contact.  
Schema:  
lopnr_swed: double  
INDATUM: date32[day]  
Hdia: string  
In file: I489

### Death register
Socialstyrelsen's national register of deaths. This is SWED's source for the mortality outcome. UU has no separate death register; the death date sits on the ED visit.  
Schema:  
lopnr_swed: double  
inexact_death_date: bool  
date_death_minimp: date32[day]  
In file: 2017-08-28

### lopnr
SWED's pseudonym for a patient. A different identity system from UU's person id.  
Schema:  
lopnr_swed: double  
In file: 701403.0

### Person id
UU's pseudonym for a patient.  
Schema:  
PersonId: int64  
In file: 123

### Contact id
UU's own identifier of an ED visit. It is not unique in the source.  
Schema:  
ContactId: int64  
In file: 456

### Test patient
A SWED identity that is not a real patient, such as Tolvan (`701403`). Test patients are removed before a SWED sample is drawn.

### Raw data
The source tables as received, under `data/raw/`. Nothing in the pipeline writes over them.

## Pipeline products

### Subset
Every row, in every source table, that belongs to a sampled set of patients. The sample is of patients who have at least one ED visit, and a sampled patient brings all of their rows, so later joins stay complete.

### Label
The size tag of a subset: the exact patient count, written `500`, `1500`, or `100K`. Two sizes never share a file name.

### train_clean
The model-ready table for one source. One row per complaint of an ED visit, or one row when the visit has no complaint. SWED and UU use the same columns wherever both sources have the fact.

### Interim data
Anything produced on the way to `train_clean`: the subsets, the saved patient list, the SWED diagnosis vocabulary, and the privacy-guarded summary.

### Synthetic summary
A privacy-guarded description of one `train_clean`. Rare categories are merged, small counts are rounded, and there are no patient-level rows. It is for building a synthetic clone.

### Synthetic data
Invented rows that follow the shape of the real tables. For testing code. Never a result.

## Complaints

### Presenting complaint
The reason for the ED visit, recorded on arrival. A symptom, not a diagnosis. SWED arrives already coded. UU arrives as plain Swedish text.  
Schema:  
ed_presented_complaint_std: string  
In file: Bröstsmärta [29857009]

### SCTID
One SNOMED CT concept id, digits only. The brackets and the Swedish text around it are not part of the id.  
Schema:  
complaint_sctid: string  
In file: 29857009

### Complaint string
How a complaint is stored once it has codes: `text [sctid]`, or two of those joined by `+`. UU plain text is mapped into this form.  
Schema:  
ed_presented_complaint_std: string  
complaint_snomed: string  
In file: diabetes mellitus [73211009]

### No complaint
A complaint row for a visit with no complaint text, or text that has no SNOMED code. It is never a second complaint.  
Schema:  
complaint_sctid: string  
In file: none

### Primary complaint
The first complaint of a visit. Every visit has one complaint row in this role.  
Schema:  
complaint_role: string  
In file: primary

### Secondary complaint
The second complaint of a visit, present only when the complaint string has two codes. Only the first two codes are used.  
Schema:  
complaint_role: string  
In file: secondary

### Complaint weight
How much of the visit this row represents. One complaint weighs 1. Two complaints weigh 0.5 each, so the visit still counts once.  
Schema:  
complaint_weight: double  
In file: 1.0

### Other complaint
The category for a complaint code too rare, in this dataset, to keep its own category. The row's SCTID stays the real code.  
Schema:  
complaint_bucket_other_complaint: bool  
In file: true

### Complaint bucket
The complaint category on a row: the SCTID when the code is common enough, `none` when there is no code, otherwise `other_complaint`. Exactly one bucket is set.  
Schema:  
complaint_bucket_29857009: bool  
complaint_bucket_none: bool  
complaint_bucket_other_complaint: bool  
In file: true

## Vital signs

### Vital sign
A bedside measurement, not a laboratory test. This project keeps seven: systolic and diastolic blood pressure, pulse, temperature, oxygen saturation, respiratory rate, and consciousness. Null means no numeric reading in the vitals window.  
Schema:  
vital_consciousness: double  
vital_diastolic_bp: double  
vital_pulse: double  
vital_resp_rate: double  
vital_spo2: double  
vital_systolic_bp: double  
vital_temperature: double  
In file: 37.1

### Systolic blood pressure
The upper blood pressure, in mmHg. SNOMED 271649006. In UU it is the first result of a single blood-pressure measurement.  
Schema:  
vital_systolic_bp: double  
In file: 125.0

### Diastolic blood pressure
The lower blood pressure, in mmHg. SNOMED 271650006. In UU it is the second result of the same blood-pressure measurement.  
Schema:  
vital_diastolic_bp: double  
In file: 75.0

### Pulse
Heart beats per minute. SNOMED 65653002.  
Schema:  
vital_pulse: double  
In file: 85.0

### Temperature
Body temperature in °C. SNOMED 56342008.  
Schema:  
vital_temperature: double  
In file: 37.1

### SpO2
Oxygen saturation of the blood, in percent. A reading taken on extra oxygen is the same vital. UU's oxygen-flow result is not used. SNOMED 284032008.  
Schema:  
vital_spo2: double  
In file: 96.0

### Respiratory rate
Breaths per minute. SNOMED 86290005.  
Schema:  
vital_resp_rate: double  
In file: 18.0

### Consciousness
How awake and responsive the patient is, scored on a scale rather than measured by a device. SWED records a RETTS or NEWS score and UU records AVPU. Both are stored as this one vital, and the numeric scales are not the same. SNOMED 6942003.  
Schema:  
vital_consciousness: double  
In file: raw scale number

### AVPU
The UU consciousness scale: alert, voice, pain, unresponsive. It is stored as a number whose mapping onto those four levels is not known, and it is kept as the consciousness vital.

### RETTS
The Swedish triage system. Here it is only the SWED consciousness scale (`Medvetandegrad enl Retts`), not the priority colour. That score is kept as the consciousness vital.

### NEWS
National Early Warning Score, one number that summarises several vital signs. The summary itself is not a vital and is dropped. A consciousness score recorded on the NEWS scale is kept as the consciousness vital.

### Vitals window
From 60 minutes before arrival until the visit ends. Measurements outside it do not belong to the visit. The window itself is not stored. Only the reading that falls inside it is kept.

### First reading
The earliest numeric measurement of one vital inside the vitals window. That is the value written to `train_clean`. Empty means there was no numeric reading, and nothing is filled in.

### Lab test
A specimen analysed in a laboratory, such as CRP or haemoglobin. Lab rows are copied into a SWED subset and then ignored. They are not vital signs, and they do not appear in `train_clean`.  
Schema:  
from: string  
source_row: int32  
lopnr_swed: double  
inexact_time: bool  
datetime_analysis: timestamp[us, tz=UTC]  
date_analysis: date32[day]  
term_name: string  
value_str: string  
value_num: double  
unit: string  
lt_flag: bool  
gt_flag: bool  
other_flag: string  
ref_val1: string  
In file: B-Hemoglobin

## Diagnosis and death

### Diagnosis
What the clinician concludes the patient has. Coded in ICD-10, not SNOMED.  
Schema:  
diag_hdia_first: string  
diag_class: string  
In file: I489

### Main diagnosis
The single most important diagnosis of one care contact. SWED calls it `Hdia`. UU calls it `MainDiagnosis`. Secondary diagnoses are not used.  
Schema:  
Hdia: string  
MainDiagnosis: string  
In file: I109

### ICD-10
The diagnosis coding system: a letter plus digits. `I21` is myocardial infarction.

### ICD-10-SE
The Swedish edition of ICD-10. It adds a detail digit and sometimes a trailing letter. UU stores this form. The trailing letter is dropped before the code is compared with SWED.  
In file: R104X

### 3-character code
An ICD-10 category: a letter and two digits.  
In file: I48

### 4-character code
A more specific ICD-10 code: a letter and three digits, with no dot.  
In file: I489

### Block
A range of related ICD-10 codes stored as one value. SWED uses a block where a finer code is not in the register.  
In file: C15-C26

### Chapter
One of the top-level ICD-10 groups. A diagnosis code too rare for its own class is named by its chapter.  
Schema:  
diag_class: string  
In file: other_circulatory

### SWED level
The form a diagnosis code takes in SWED: a 4-character code, a 3-character code, or a block, whichever SWED actually stores. UU's full ICD-10-SE code is reduced to that form so both sources share one set of codes.  
Schema:  
diag_hdia_first: string  
In file: F32

### Hdia vocabulary
The set of diagnosis strings that occur as `Hdia` in SWED. Codes only, with no counts and no patients. It is the list UU codes are matched against.

### Specialist care
Hospital specialist clinics without admission (UU type `OV`) and inpatient wards (UU type `SV`). The diagnosis outcome uses only this care. SWED's patient register contains only this care.  
Schema:  
Type: string  
In file: OV

### Primary care
Care at a local health centre (UU type `PV`). Present in UU, and excluded from the diagnosis outcome.  
Schema:  
Type: string  
In file: PV

### 30-day window
Day 0 through day 30 after the arrival date, both days included. A diagnosis on the arrival date is inside the window. A diagnosis on day 31 is not.

### First diagnosis
The earliest specialist-care main diagnosis inside the 30-day window, already reduced to SWED level. Empty when there is none.  
Schema:  
diag_hdia_first: string  
diag_hdia_any: bool  
In file: I489

### diag_class
The diagnosis target on a visit. `NODIAG` when there is no first diagnosis. The diagnosis code itself when that code is common in this dataset. Otherwise `other_` plus the code's chapter.  
Schema:  
diag_class: string  
In file: I489

### NODIAG
The diagnosis class for a visit with no specialist-care main diagnosis inside the 30-day window.  
Schema:  
diag_class: string  
diag_hdia_any: bool  
diag_hdia_first: string  
In file: NODIAG

### 30-day mortality
Whether the patient died on the arrival date or on one of the next 30 days. Every kept visit has this outcome, true or false.  
Schema:  
died_30d: bool  
death_days_to_death: double  
In file: true

### Earliest death date
SWED's death date when the register only knows part of the date: the earliest date that partial date allows. A death is never placed later than it could have been. The date itself is not copied into `train_clean`. Only the day count is.  
Schema:  
date_death_minimp: date32[day]  
In file: 2017-08-28

### Inexact death date
A SWED death date that is only partly known. The death still counts. UU has no such flag.  
Schema:  
death_date_inexact: bool  
In file: true

## ED Atlas

### ED Atlas
A published Bayesian logistic regression for ED triage. It gives a probability of 30-day mortality, and of each of a fixed list of ICD-10 codes, from age, sex, and presenting complaint. It does not use vital signs. This project treats it as the model that vital signs are added to.

### Symptom
The ED Atlas's name for a presenting complaint: one cell in its complaint grid, identified by an SCTID.  
Schema:  
sctid: string  
In file: 29857009

### nosct:other
The ED Atlas symptom for a complaint that is not one of its SCTIDs. That includes a pipeline `none`. It is not the pipeline's rare-complaint bucket.  
Schema:  
sctid: string  
In file: nosct:other

### Logit-normal prediction
The ED Atlas's uncertainty for one probability: a normal distribution on the logit scale, for one age, sex, and symptom. The reported risk is the sigmoid of the mean. The stored numbers are on the logit scale, not probabilities.

### Prediction grid
The ED Atlas risks already computed for every symptom, every integer age from 18 to 109, and both sexes. One row per symptom, age, and sex.

### Parameter posterior
The ED Atlas's distribution over its regression coefficients. The mean formula is sex, a cubic spline of age, and symptom, with all interactions. One symptom id is stored per complaint cell, including `nosct:other`.

### Two-complaint mixture
How a visit with two complaints gets one risk. Each complaint is scored on its own, and the two probabilities are averaged. In `train_clean` that visit is two rows with `complaint_weight` 0.5.

## Missing data

### Base variable
A covariate that is always observed. In the missing-data simulations that is age, sex, and comorbidity.  
Schema:  
age: double  
sex: double  
comorbidity: double  
In file: 62.0

### Comorbidity
A count of other conditions the patient already has. A base variable in the simulations, not a column of `train_clean`.  
Schema:  
comorbidity: double  
In file: 2

### Recorded
A vital sign that has a number. Null means it was not recorded.

### MCAR
Missing completely at random. Whether a vital was recorded does not depend on the patient or on the value.

### MAR
Missing at random. Whether a vital was recorded depends only on things that are observed, such as age, sex, or the outcome, not on the vital's own value.

### MNAR
Missing not at random. Whether a vital was recorded depends on the value itself.

### Selection model
A model of the decision to record a vital. The probability of recording can depend on the base variables, the outcome, and the vital's own value.

### Own-value effect
The part of a selection model that makes recording depend on the vital's own value. Zero means the missingness is ignorable. Fixed at a chosen value, it is a sensitivity analysis rather than an estimate.

### Ignorable missingness
Missingness that does not depend on the missing value, so the analysis does not need a model of why the value is absent. MCAR and MAR are ignorable. MNAR is not.

### Informative presence
Recording that depends on the outcome, because sicker patients are measured more often, but not on the vital's own value. That is still MAR.

### Sickness load
How many of the simulated diagnoses a patient has, standardised. A ward can record a vital more readily when this is high. It is computed from the diagnosis columns, which are 0 or 1, and is not itself stored.

### Ward
A hospital unit in the multi-diagnosis simulation, with its own habit of which vital signs it records.  
Schema:  
ward: int64  
In file: 3

### Lab panel
The five laboratory tests in the hospital simulation, ordered as one decision: glucose, lactate, creatinine, white cells, and sodium. If the panel is not ordered, all five are missing together.  
Schema:  
glucose: double  
lactate: double  
creatinine: double  
wbc: double  
sodium: double  
In file: 6.5

### Pattern group
A category of which blocks of measurements are missing, computed from what was observed. Each block is scored 0 when nothing is missing, 1 when some are missing, and 2 when all are missing. It can be known for a new patient, because it does not use the missing values.

### Missing flag
An indicator that a measurement is absent, used as a predictor alongside the values. It is added at fit time. It is not a selection model.

### Deterioration
The single binary outcome in the one-outcome missing-data simulation. It is not 30-day mortality.  
Schema:  
y: int64  
In file: 1

### Held-out patient
A patient who is scored and does not update the model.

### Extra deletion
Recorded vital signs removed at random after the fact, on a scored copy, on top of the missingness already in the data. It stands in for a ward that measures less after the model is deployed. The stored file is unchanged.
