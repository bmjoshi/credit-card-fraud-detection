FROM jupyter/scipy-notebook:python-3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 && \
    rm -rf /var/lib/apt/lists/*

USER $NB_UID

RUN pip install --no-cache-dir \
    scikit-learn==1.4.0 \
    xgboost==2.0.3 \
    lightgbm==4.3.0 \
    joblib==1.3.2 \
    imbalanced-learn==0.12.0 \
    confluent-kafka==2.3.0 \
    psycopg2-binary==2.9.9 \
    seaborn==0.13.2 \
    plotly==5.18.0

WORKDIR /home/jovyan/work
COPY fraud_model_development.ipynb ./
