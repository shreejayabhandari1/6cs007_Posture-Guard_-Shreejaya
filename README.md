# Posture Guard - how to run (Windows)

Folder layout
  app.py              the Streamlit frontend (run this)
  posture_logic.py    posture angles, smoothing, alert timer, profiles
  explore.py          dataset exploration (optional)
  data/raw/data.csv   MultiPosture dataset
  requirements.txt    libraries needed

Run the frontend
1. Open PowerShell or Command Prompt IN this folder (the one containing app.py).
2. Activate your environment (the one you already made):
       posture_env312\Scripts\activate
   If it is not in this folder, give its full path, e.g.
       C:\path\to\posture_env312\Scripts\activate
   No environment yet?  python -m venv posture_env312   then activate it.
3. Install the libraries:
       pip install -r requirements.txt
4. Start the app:
       streamlit run app.py
5. The browser opens http://localhost:8501  (if not, type that address yourself).

Using it
  1. Choose a profile (Wheelchair / SCI or General) in the left sidebar.
  2. Press "Start monitoring" and allow the camera.
  3. Press "Start calibration" and sit normally for 5 seconds.
  4. Watch the posture status, timer and alerts. Use "I have moved", "Snooze" or "Dismiss".
  5. Press "Stop", then open the "Session history" tab to see or download the log.

Stop the app: press Ctrl+C in the terminal.
Camera will not open: close Zoom/Teams/Camera app, or change VideoCapture(0) to VideoCapture(1) in app.py.
Run the data exploration:  python explore.py   (from this folder)

Note: classify() in posture_logic.py is a placeholder angle-threshold rule.
The trained Random Forest/SVM model is the next step.
