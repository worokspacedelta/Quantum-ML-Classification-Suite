from time import perf_counter
from sklearn.svm import SVC


def train_classical_models(X_train, y_train, X_test, y_test):
    models = {
        "Linear SVM": SVC(kernel="linear", C=1.0),
        "RBF SVM": SVC(kernel="rbf", C=1.0, gamma="scale"),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        start = perf_counter()
        model.fit(X_train, y_train)
        train_seconds = perf_counter() - start
        predict_start = perf_counter()
        predictions = model.predict(X_test)
        predict_seconds = perf_counter() - predict_start
        results[name] = {
            "predictions": predictions,
            "train_seconds": train_seconds,
            "predict_seconds": predict_seconds,
        }
        fitted[name] = model
    return fitted, results
