# MAP - Charting Student Math Misunderstandings

A short README for the current NLP baseline used to classify student answers and identify math misconceptions.

## Goal

This project builds a model for the Kaggle competition **MAP - Charting Student Math Misunderstandings**.

For each student response, the model predicts the `Category:Misconception` output in the required top-k format:

```text
True_Correct:NA False_Neither:NA False_Misconception:<misconception>
```

## Project Structure

```text
.
+-- data/
|   +-- train.csv
|   +-- test.csv
|   +-- sample_submission.csv
+-- model/
|   +-- model_1.py
+-- eda.ipynb
+-- submission.ipynb
+-- note.txt
+-- README.md
```

## Current Baseline

Main file: `model/model_1.py`

The `MisconceptionClassifier` baseline has three main parts:

1. A lookup table that predicts whether an answer is `True` or `False` based on the pair `QuestionId` and `MC_Answer`.
2. A TF-IDF + Logistic Regression classifier that predicts the reason type: `Correct`, `Neither`, or `Misconception`.
3. A second TF-IDF + Logistic Regression classifier that predicts the specific misconception class when the response belongs to the `Misconception` group.

The model builds its text input from:

```text
QuestionText + MC_Answer + StudentExplanation
```

## Installation

Python 3.11 or a similar recent version is recommended.

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
```

## How to Run

### Run with Notebook

Open `submission.ipynb` and run the cells in order.

The notebook will:

1. Load `train.csv` and `test.csv`.
2. Train `MisconceptionClassifier`.
3. Generate a submission file.

On Kaggle, the notebook currently uses:

```python
DATA_PATH = "/kaggle/input/competitions/map-charting-student-math-misunderstandings"
```

For local runs, change it to:

```python
DATA_PATH = "data"
```

### Run with Python

```python
import pandas as pd
from model.model_1 import MisconceptionClassifier

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

classifier = MisconceptionClassifier()
classifier.fit(train)

submission = classifier.predict(test)
submission.to_csv("submission.csv", index=False)
```

## Data

`train.csv` contains the main columns:

- `row_id`
- `QuestionId`
- `QuestionText`
- `MC_Answer`
- `StudentExplanation`
- `Category`
- `Misconception`

`test.csv` contains:

- `row_id`
- `QuestionId`
- `QuestionText`
- `MC_Answer`
- `StudentExplanation`

The expected submission output contains:

- `row_id`
- `Category:Misconception`


