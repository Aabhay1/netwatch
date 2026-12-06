# NetWatch — Network Anomaly Detection System

A beginner-friendly student project prototype for offline network-flow analysis.

## Features
- Built-in synthetic demo traffic
- CSV upload for traffic datasets
- Isolation Forest anomaly detection
- Overview dashboard and charts
- Traffic explorer with filters and search
- Alerts and single-record investigation view
- CSV exports for results and investigation notes

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create a virtual environment (recommended):

   Windows:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

   macOS/Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```

5. Start the app:
   ```bash
   python -m streamlit run app.py
   ```

6. Open the local address Streamlit prints in the terminal.

## CSV data
The app tries to recognize common feature names such as `Flow Duration`, `Total Fwd Packets`,
`Total Backward Packets`, `Flow Bytes/s`, `Flow Packets/s`, and `Destination Port`.
Your CSV should have a header row and at least two usable numeric traffic features.

## Important notes
- Built-in demo records are synthetic and are only for interface testing.
- Isolation Forest flags unusual patterns; a flag is not proof of an attack.
- Risk scores are relative within a run, not calibrated probabilities.
- Live packet capture, automatic blocking, authentication, and production deployment are not implemented.
- Use network data only when you are authorized to analyze it.

## Suggested next milestones
1. Validate on a labeled public dataset.
2. Evaluate precision, recall, false positives, and other suitable metrics.
3. Add configurable detection settings.
4. Implement live monitoring in an authorized lab.
