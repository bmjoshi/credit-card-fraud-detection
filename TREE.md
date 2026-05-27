fraud_detection_system/
├── README.md
├── docker-compose.yml
├── .env
├── .gitignore
├── kafka/
│   ├── Dockerfile
│   ├── kafka_producer.py
│   ├── kafka_consumer.py
│   └── schema.json
├── spark/
│   ├── Dockerfile
│   ├── src/
│   │   ├── fraud_detector.py
│   │   ├── preprocessing.py
│   │   └── models.py
│   └── requirements/
│       └── requirements.txt
├── airflow/
│   ├── Dockerfile
│   ├── dags/
│   │   ├── fraud_detection_dag.py
│   │   └── model_retraining_dag.py
│   ├── plugins/
│   │   └── custom_operators.py
│   ├── logs/
│   ├── config/
│   │   └── airflow.cfg
│   └── requirements.txt
├── models/
│   └── .gitkeep
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   └── output/
│       └── .gitkeep
├── scripts/
│   ├── start_services.sh
│   ├── stop_services.sh
│   └── test_pipeline.sh
├── docs/
│   ├── architecture.md
│   └── setup.md
└── tests/
    └── test_fraud_detector.py
