"""I load the dataset and create the train, validation, and test splits."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_and_split(random_state=42):
    dataset = load_breast_cancer(as_frame=True)
    features = dataset.data
    target = 1 - dataset.target

    X_train, X_temp, y_train, y_temp = train_test_split(
        features, target, test_size=0.40, stratify=target, random_state=random_state
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_valid, X_test, y_train, y_valid, y_test

