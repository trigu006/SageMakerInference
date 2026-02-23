
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import sklearn
import json
import joblib
import logging
import boto3
import pathlib
from io import StringIO
import argparse
import os
import numpy as np
import pandas as pd

# Instantiate and configure the logger
logger = logging.getLogger()  # Get the root logger (or name it explicitly, e.g., logging.getLogger("my_logger"))
logger.setLevel(logging.INFO)  # Set the log level (INFO, DEBUG, ERROR, etc.)

# Add a handler to output logs to the console
if not logger.handlers:  # Avoid adding multiple handlers during script reloads
    console_handler = logging.StreamHandler()  # Default handler to log to console
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')  # Define log message format
    console_handler.setFormatter(formatter)  # Set the format for the handler
    logger.addHandler(console_handler)  # Add the handler to the logger

def model_fn(model_dir):
    clf = joblib.load(os.path.join(model_dir, "model.joblib"))
    return clf

# Process input
def input_fn(request_body, request_content_type):
    logger.info(f"Request body: {request_body}")
    logger.info(f"Content type: {request_content_type}")

    if request_content_type == 'application/json':
        try:
            data = json.loads(request_body)
            instances = data.get("instances", [])
            if not isinstance(instances, list) or not instances:
                raise ValueError("Invalid 'instances' format. Expected a non-empty list.")
            return instances
        except Exception as e:
            logger.error(f"Error in input_fn: {str(e)}")
            raise
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

# Generate predictions
def predict_fn(input_data, model):
    predictions = model.predict(input_data)
    return {"predictions": predictions.tolist()}

# Serialize output
def output_fn(prediction, response_content_type):
    if response_content_type == 'application/json':
        return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported content type: {response_content_type}")

if __name__ == '__main__':
    print("[INFO] Extracting arguments")
    # Instantiate the argument parser
    parser = argparse.ArgumentParser()

    # Set hyperparameters
    parser.add_argument("--n_estimators", type = int, default = 100)
    parser.add_argument("--random_state", type = int, default = 0)

    # Set additional stuff
    parser.add_argument("--model-dir", type = str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train", type = str, default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--test", type = str, default=os.environ.get("SM_CHANNEL_TEST"))
    parser.add_argument("--train-file", type = str, default='RadNexus - Sample Train.csv')
    parser.add_argument("--test-file", type = str, default='RadNexus - Sample Test.csv')

    args, _ = parser.parse_known_args()

    print("SK Learn version:", sklearn.__version__)
    print("Joblib version:", joblib.__version__)

    print("[INFO] Reading data", end='\n\n')
    # Train and test dataframes
    train_df = pd.read_csv(os.path.join(args.train, args.train_file))
    test_df = pd.read_csv(os.path.join(args.test, args.test_file))

    features = list(train_df.columns)
    label = features.pop(-1)

    print("Building training and testing datasets", end = '\n\n')
    x_train = train_df[features]
    x_test = test_df[features]
    y_train = train_df[label]
    y_test = test_df[label]
    
    # Instantiate the model
    print("Training random forest model...")
    model = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.random_state)
    model.fit(x_train, y_train)
    print()

    model_path = os.path.join(args.model_dir, "model.joblib")
    joblib.dump(model, model_path)
    print("Model persisted at", model_path)
    print()

    # Predict testing set
    y_pred_test = model.predict(x_test)
    test_acc = accuracy_score(y_test, y_pred_test)
    test_rep = classification_report(y_test, y_pred_test)

    print()
    print("-----------METRICS-----------")
    print()
    print("Total rows are:", x_test.shape[0])
    print("[TESTING] Model accuracy:", test_acc)
    print("[TESTING] Testing Report:")
    print(test_rep)
    
