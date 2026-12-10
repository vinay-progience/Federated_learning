# One image for the server, the admin and every hospital of the age-split study. Build from this folder (the one with run_private_job.py):
#   docker build -f deploy/Dockerfile -t hospital-fl-age:0.1 .
# Hospitals run ONLY their own reviewed copy of the code below; the job ships no code to them.
# The server's own extra code (early_stop_lr.py) is shipped by the job and must be approved by name (see README.md).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/hospital-fl
COPY deploy/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Hospital side only. No data and no startup kits are baked into the image.
# omop_drug_outcome/: the study's cohort rules and model design, unchanged from the main project.
COPY client.py cohort.py causal.py ./omop_drug_outcome/
# age_split/: the privacy step (noise) and the hospital's training script.
COPY private_client.py dp_report.py ./age_split/
ENV PYTHONPATH=/opt/hospital-fl/omop_drug_outcome:/opt/hospital-fl/age_split PYTHONUNBUFFERED=1

RUN useradd --create-home fl && mkdir -p /workspace && chown fl /workspace
USER fl
WORKDIR /workspace
