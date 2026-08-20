# Cancer Risk Level Prediction

Predicts patient cancer risk tier (Low / Medium / High) from demographic,
environmental exposure, and symptom-severity data, and serves it through a
Streamlit form.

## Repository contents
- `cancer_risk_notebook.ipynb` — EDA, preprocessing, SMOTE, model comparison
  (Logistic Regression → Decision Tree → Random Forest → Gradient Boosting →
  XGBoost), Optuna tuning, and model serialization.
- `app.py` — Streamlit inference app.
- `cancer_risk_model.joblib` — saved model + scaler + encoders (produced by
  running the notebook; not committed if you're starting fresh).
- `requirements.txt` — Python dependencies.

## Run locally
```bash
pip install -r requirements.txt
# run the notebook once to produce cancer_risk_model.joblib, then:
streamlit run app.py
```

## Deploy to AWS EC2

### 1. Launch the instance and get in
- Launch a `t2.micro` EC2 instance, Ubuntu 22.04 LTS AMI (fits the AWS free tier).
- In the instance's **security group**, add an inbound rule: custom TCP, port
  `8501`, source `0.0.0.0/0` (or restrict to your IP) — this is the port
  Streamlit serves on.
- SSH in:
  ```bash
  ssh -i your-key.pem ubuntu@<EC2_PUBLIC_IP>
  ```
- Clone the repo:
  ```bash
  git clone <your-repo-url>.git
  cd <your-repo-folder>
  ```

### 2. Set up the Python environment
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Make sure `cancer_risk_model.joblib` is present in the folder (either commit
it to the repo via Git LFS, or `scp` it up separately — it's a binary
artifact, so keeping it out of a plain git diff is usually cleaner).

### 3. Run the app
```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```
Visit `http://<EC2_PUBLIC_IP>:8501` in your browser.

To keep it running after you disconnect / across reboots, wire it up as a
`systemd` service instead of leaving it in a terminal session:

```ini
# /etc/systemd/system/cancer-risk-app.service
[Unit]
Description=Cancer Risk Streamlit App
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/<your-repo-folder>
ExecStart=/home/ubuntu/<your-repo-folder>/venv/bin/streamlit run app.py --server.port 8501 --server.address 0.0.0.0
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable cancer-risk-app
sudo systemctl start cancer-risk-app
sudo systemctl status cancer-risk-app   # confirm it's active
```

## Disclaimer
This is a triage/screening aid trained on a public demo dataset — it is not a
validated diagnostic tool and shouldn't be used for real clinical
decision-making without proper validation on real, IRB-approved clinical data.
