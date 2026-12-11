# Independent Chest X-ray Gradio Demonstration

This project runs the Gradio interface locally. It does **not** depend on a live
Google Colab session or a temporary `gradio.live` link.

## 1. Project layout

Keep the three trained model files in the `models` folder:

```text
CXR_Independent_Gradio_Interface/
├── app.py
├── requirements.txt
├── README.md
└── models/
    ├── mobilenetv2_finetuned_best.keras
    ├── densenet121_finetuned_best.keras
    └── resnet50_finetuned_best.keras
```

The model files are not included in this source ZIP because they are large and
already exist in your Google Drive project folder.

## 2. Copy the model files from Google Drive

In your Colab notebook, run this cell to create a ZIP containing only the three
trained models:

```python
import os
import zipfile

project_dir = "/content/gdrive/MyDrive/CXR_Project"
model_files = [
    "mobilenetv2_finetuned_best.keras",
    "densenet121_finetuned_best.keras",
    "resnet50_finetuned_best.keras"
]

zip_path = "/content/cxr_trained_models.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for name in model_files:
        source = os.path.join(project_dir, name)
        if not os.path.exists(source):
            raise FileNotFoundError(source)
        z.write(source, arcname=name)

print("Created:", zip_path)
```

Then download it from Colab:

```python
from google.colab import files
files.download("/content/cxr_trained_models.zip")
```

Extract `cxr_trained_models.zip` on your computer and place the three `.keras`
files inside this project's `models/` folder.

## 3. Install and run on Ubuntu

Open a terminal inside this project folder. Python 3.11 is recommended for the
TensorFlow version specified here.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open this address in your browser:

`http://127.0.0.1:7860`

The app runs on your computer. Keep the terminal open while using it. Press
`Ctrl+C` in the terminal to stop the app.

## 4. Important research notes

- Three trained models are combined using equal-weight soft voting.
- Probability-level temperature scaling uses `T = 0.5413856`.
- The selective prediction decision uses entropy calculated from the **raw**
  ensemble probabilities, with threshold `0.3307488`.
- Calibrated probabilities are shown separately and are not used for the
  abstention decision.
- Grad-CAM uses the highest-probability raw ensemble class for an uploaded
  image because its true label is unknown.
- The application is a research demonstration, not a clinically validated
  medical device. Do not use it for diagnosis or treatment decisions.

## 5. If installation fails

TensorFlow compatibility depends on your operating system, Python version,
CPU/GPU setup, and available system libraries. If the pinned TensorFlow version
does not install on your machine, tell me the output of:

```bash
python3 --version
uname -m
```

Do not change the model files or overwrite your original research directory.
