# ISE Advisor App

An academic guidance and machine learning project for the ISE department. The student portal provides academic records, prerequisite-based registration guidance, course-risk predictions, and academic outlook forecasts based on simulated student data.

## Run the project

The pre-generated portal can be opened directly in a browser using `ISE_App.html`.

To regenerate the portal from the dataset and trained models:

```bash
python -m venv .venv
```

Activate the environment (Windows PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and run:

```bash
python -m pip install -r requirements.txt
python app.py
```

## Project files

- `ISE_Advisor.ipynb`: data analysis, model training and evaluation notebook.
- `dataset.csv`: simulated student academic dataset.
- `models.joblib`: trained model bundle.
- `app.py`: prediction and HTML portal generation script.
- `portal.html`: portal template.
- `ISE_App.html`: generated, ready-to-open student portal.
- `requirements.txt`: Python dependencies.

The dataset is simulated; the project is for academic demonstration, not production academic decisions.
