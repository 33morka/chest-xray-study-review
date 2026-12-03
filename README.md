# Chest X-ray Study Review

## Full package

Download the project ZIP from [Releases](../../releases). It contains the checkpoints, sample studies, data, and evaluation outputs used by the application.

## Run on Windows

Extract this archive to a regular folder. With Python 3.13 (64-bit) installed and available as python, run Setup.cmd once. Setup downloads the Python dependencies. Then open Start.cmd and visit http://127.0.0.1:8766/paired in your browser. For a quick example, click Load sample study and then Review study. The older single-image review remains at http://127.0.0.1:8766/. Keep the Start window open while using the app.

The English two-view workflow accepts frontal and lateral PNG/JPEG images and the English report from the same exam. Patient Summary explains selected terms in the uploaded report. Doctor Notes retains source passages and shows an exploratory report-level check against both images. This is a research project. Its model results require clinical review.

Microsoft Edge or Google Chrome is needed for the older review's PDF download. The app and inference run locally once dependencies are installed. The included model files are ready for inference.

## Contents

- integration/ contains the app, image review and two-view model code.
- report_model/ contains the text-only experiments.
- outputs/ contains checkpoints, example studies, evaluation results and saved training features.
- radiology_ready_dataset.csv contains the study metadata and labels.
- data/iu_xray_curated.zip contains the supplied chest images and source reports.
- reference/report.html is the supplied project reference report.

## Reproduce experiments

From PowerShell in the extracted project directory after running Setup.cmd:

    .\.venv-report\Scripts\python.exe -m report_model.prepare --archive data/iu_xray_curated.zip
    .\.venv-report\Scripts\python.exe -m integration.train_two_view --archive data/iu_xray_curated.zip
    .\.venv-report\Scripts\python.exe -m unittest discover -s integration -p "test_*.py"

Training the text classifier additionally needs scikit-learn.

    .\.venv-report\Scripts\python.exe -m pip install scikit-learn
    .\.venv-report\Scripts\python.exe -m integration.train_text

The uploaded-study gate and image models are experimental. They can reject valid X-rays or miss an invalid input. The two-view results measure report retrieval and do not establish medical accuracy.
