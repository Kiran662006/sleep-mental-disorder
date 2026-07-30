# Dataset Collection and Analysis

## Primary Dataset: Sleep Health and Lifestyle Dataset

### Source
Kaggle: [Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)

### Description
This dataset contains sleep and lifestyle factors of individuals. It includes 400+ records with the following features:

### Features
| Feature | Type | Description |
|---------|------|-------------|
| Person ID | Numeric | Unique identifier |
| Gender | Categorical | Male/Female |
| Age | Numeric | Age in years |
| Occupation | Categorical | Job type (Doctor, Engineer, Nurse, etc.) |
| Sleep Duration | Numeric | Hours of sleep per day |
| Quality of Sleep | Numeric | Sleep quality rating (1-10) |
| Physical Activity Level | Numeric | Minutes of activity per day |
| Stress Level | Numeric | Stress level rating (1-10) |
| BMI Category | Categorical | Normal, Overweight, Obese, etc. |
| Blood Pressure | Text | Systolic/Diastolic values |
| Heart Rate | Numeric | Resting heart rate (bpm) |
| Daily Steps | Numeric | Steps per day |
| Sleep Disorder | Categorical | Target: None, Insomnia, Sleep Apnea |

### Target Variable Distribution
- None: ~60% - No sleep disorder
- Sleep Apnea: ~22% - Sleep apnea condition
- Insomnia: ~18% - Insomnia condition

## Supplementary Dataset: Student Mental Health

### Source
Kaggle: [Student Mental Health Dataset](https://www.kaggle.com/datasets/shariful07/student-mental-health)

### Features
| Feature | Description |
|---------|-------------|
| Depression | Binary indicator |
| Anxiety | Binary indicator |
| Panic Attack | Binary indicator |
| Treatment | Treatment history |
| Demographics | Age, Gender, City, etc. |

## Supplementary Dataset: Heart Rate Variability

### Source
PhysioNet: [Sleep Heart Health Study](https://physionet.org/content/shhps/1.0.0/)

### Features
- Heart rate variability metrics
- Sleep stage annotations
- Respiratory patterns

## Data Quality Considerations

1. **Missing Values**: BMI Category may have NaN for some records
2. **Blood Pressure**: Stored as string "systolic/diastolic", needs splitting
3. **Target Imbalance**: "None" class is overrepresented
4. **Outliers**: Heart rate and steps may have extreme values

## Download Instructions

### Method 1: Direct Download
```python
# Using Kaggle API
kaggle datasets download -d uom190346a/sleep-health-and-lifestyle-dataset
# Place the CSV in data/raw/
```

### Method 2: Manual Download
1. Visit https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset
2. Click "Download"
3. Extract the CSV file to `sleep_mental_health_project/data/raw/`

## Expected Dataset Statistics

- Total records: ~400
- Features: 13
- Target classes: 3
- Missing values: Minor (<5%)
- Duplicates: None expected
