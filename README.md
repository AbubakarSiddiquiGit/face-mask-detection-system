# Face Mask Detection System (Clean Backup)

This is a clean, code-only backup of the Face Mask Detection System. It contains only the source code and pre-trained models. All runtime files (like the virtual environment, caches, and the SQLite database) have been excluded.

## Included Files
- `app.py`: Main Flask server and routes.
- `database.py`: Database initialization script.
- `detection.py`: AI detection logic using TensorFlow and OpenCV.
- `requirements.txt`: Python package dependencies.
- `models/`: Pre-trained weights for the AI face and mask detectors.
- `templates/`: HTML layouts and pages.
- `static/`: CSS styling (Tailwind).

## Full Setup Guide

Since this is a fresh backup, you will need to set up the environment and database from scratch. Follow these instructions:

### 1. Prerequisites
Ensure you have **Python 3.13** (or your current Python version) installed on your system.

### 2. Open Terminal
Open PowerShell or Command Prompt and navigate to this folder:
```powershell
cd path\to\face-mask-detection-backup
```

### 3. Create a Virtual Environment
Create a fresh virtual environment to isolate the project dependencies:
```powershell
python -m venv venv
```

### 4. Activate the Virtual Environment
Activate it using the activation script:
```powershell
.\venv\Scripts\Activate.ps1
```
*(If you are on Command Prompt, use `.\venv\Scripts\activate.bat` instead).*

### 5. Install Dependencies
Install all required packages. (Note: `requirements.txt` has been pre-configured to be compatible with newer Python versions).
```powershell
pip install -r requirements.txt
```

### 6. Run the Application
Start the Flask server:
```powershell
python app.py
```

### 7. Initializing the Database
When you run `python app.py` for the first time in this folder, the system will automatically:
1. Create a fresh `database.db` file.
2. Build the necessary tables for users, logs, and config.
3. Automatically generate the default `admin` account (which we configured as a **Super Admin**).

**Default Super Admin Credentials (upon first launch):**
- Username: `admin`
- Password: `password`

*Make sure to log in and change this password immediately, or use your reset script if needed!*

You can now access the application at `http://127.0.0.1:5000/`.
