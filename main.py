import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Паттерн Composite: цепочка предобработки
class PreprocessingStep:
    def fit(self, X):
        return self

    def transform(self, X):
        raise NotImplementedError


class FillMissingValues(PreprocessingStep):
    def fit(self, X):
        self.means_ = np.nanmean(X, axis=0)
        return self

    def transform(self, X):
        X = X.copy()
        for i in range(X.shape[1]):
            X[:, i] = np.where(np.isnan(X[:, i]), self.means_[i], X[:, i])
        return X


class StandardScalerStep(PreprocessingStep):
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


class PreprocessingPipeline(PreprocessingStep):
    def __init__(self):
        self.steps = []

    def add(self, step):
        self.steps.append(step)
        return self

    def fit(self, X):
        for step in self.steps:
            step.fit(X)
            X = step.transform(X)
        return self

    def transform(self, X):
        for step in self.steps:
            X = step.transform(X)
        return X

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# Паттерн Facade: единый интерфейс запуска эксперимента
class ExperimentFacade:
    def __init__(self, random_state=42, test_size=0.2):
        self.config = {"random_state": random_state, "test_size": test_size}

    def run(self):
        print("--- Запуск эксперимента ---")
        print(f"Конфигурация: {self.config}")
        print("Выбранная модель: LogisticRegression")

        data = load_iris()
        X, y = data.data.astype(float), data.target

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config["test_size"],
            random_state=self.config["random_state"],
        )

        # fit только на train - избегаем утечки данных
        pipeline = (
            PreprocessingPipeline()
            .add(FillMissingValues())
            .add(StandardScalerStep())
        )
        X_train = pipeline.fit_transform(X_train)
        X_test = pipeline.transform(X_test)

        model = LogisticRegression(
            random_state=self.config["random_state"], max_iter=200
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metric = accuracy_score(y_test, predictions)
        print(f"Метрика: accuracy = {metric:.4f}")
        print("Статус: SUCCESS")
        return metric


if __name__ == "__main__":
    ExperimentFacade().run()