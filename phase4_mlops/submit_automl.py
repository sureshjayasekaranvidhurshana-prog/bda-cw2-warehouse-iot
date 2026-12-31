"""Phase 4.1, part 2 - submit the AutoML classification job to Azure Machine Learning.

Run prepare_automl_data.py first, then: python phase4_mlops/submit_automl.py
Sign-in happens in the browser, so no key is stored. The results open in Studio.
"""
import os
import sys

from azure.ai.ml import Input, MLClient, automl
from azure.ai.ml.constants import AssetTypes
from azure.identity import InteractiveBrowserCredential
from dotenv import load_dotenv

RESOURCE_GROUP = "BDA-Coursework2"
WORKSPACE = "mlw-bda-cw2"


def table(name):
    return Input(type=AssetTypes.MLTABLE, path=f"data/automl/{name}")


def build_job(vm_size):
    job = automl.classification(
        experiment_name="warehouse-stock-risk",
        training_data=table("train"),
        validation_data=table("validation"),  # later in time than the training rows
        test_data=table("test"),              # newest rows, never used to pick the model
        target_column_name="Target",
        primary_metric="AUC_weighted",
        enable_model_explainability=True,     # gives feature importance
    )
    job.set_limits(timeout_minutes=15,        # cap set by the coursework brief
                   trial_timeout_minutes=5,
                   max_trials=20,
                   max_concurrent_trials=1,   # one small machine only
                   enable_early_termination=True)
    # Serverless compute: Azure starts one machine for the job and removes it afterwards.
    # A plain dictionary with Azure's own field names is used because azure-ai-ml 1.36 sends
    # its ResourceConfiguration class as instance_type, which the service rejects.
    job.resources = {"instanceType": vm_size, "instanceCount": 1}
    return job


def main():
    load_dotenv()
    subscription = os.getenv("AZURE_SUBSCRIPTION_ID")
    if not subscription:
        sys.exit("AZURE_SUBSCRIPTION_ID is missing from .env")
    if not os.path.exists("data/automl/train/MLTable"):
        sys.exit("Run phase4_mlops/prepare_automl_data.py first, from the BDA CW folder.")
    client = MLClient(InteractiveBrowserCredential(), subscription, RESOURCE_GROUP, WORKSPACE)
    job = client.jobs.create_or_update(build_job(os.getenv("AML_VM_SIZE", "Standard_D4s_v3")))
    print("Submitted:", job.name)
    print("Open in Studio:", job.studio_url)


if __name__ == "__main__":
    main()
