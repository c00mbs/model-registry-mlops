"""Deterministic MLOps core. No live model serving or external service is claimed."""
from .tracking import ExperimentTracker, Run
from .registry import ModelRegistry, GateError
from .drift import population_stability_index, ks_statistic, DriftDetector
from .deployment import DeploymentSimulator
from .audit import AuditLog
from .config import load_config, validate_config
from .report import gate_report, promotion_report, drift_report, compare_runs
__all__=["ExperimentTracker","Run","ModelRegistry","GateError","population_stability_index","ks_statistic","DriftDetector","DeploymentSimulator","AuditLog","load_config","validate_config","gate_report","promotion_report","drift_report","compare_runs"]
__version__="0.3.0"
from .schema import FeatureSchema, SchemaError
from .ingestion import ingest_file, dataset_gates, IngestionError
from .model import LogisticModel, evaluate, split_holdout
from .store import FileStore, StoreError
from .pipeline import train_and_register, canary_evaluate, promote, rollback, approve
__all__ += ["FeatureSchema","SchemaError","ingest_file","dataset_gates","IngestionError","LogisticModel","evaluate","split_holdout","FileStore","StoreError","train_and_register","canary_evaluate","promote","rollback","approve"]
from .model import (GradientBoostingModel, MLPModel, MODEL_KINDS,
                    model_from_dict, train_model)
from .analysis import calibration_report, fairness_slice_eval
from .model_card import generate_model_card
from .pipeline import load_model_checked, predict_file, resolve_record
__all__ += ["GradientBoostingModel", "MLPModel", "MODEL_KINDS",
            "model_from_dict", "train_model", "calibration_report",
            "fairness_slice_eval", "generate_model_card",
            "load_model_checked", "predict_file", "resolve_record"]
