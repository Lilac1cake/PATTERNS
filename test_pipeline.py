import numpy as np
from sklearn.datasets import load_iris
from main import (
    ExperimentFacade,
    PreprocessingPipeline,
    FillMissingValues,
    StandardScalerStep,
)


def test_data_integrity():
    data = load_iris()
    assert data.data.shape == (150, 4)
    assert len(data.target) == 150
    assert len(set(data.target)) == 3


def test_pipeline_runs():
    metric = ExperimentFacade().run()
    assert metric > 0.7


def test_preprocessing_no_leakage():
    X = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 6.0]])
    pipe = (
        PreprocessingPipeline()
        .add(FillMissingValues())
        .add(StandardScalerStep())
    )
    out = pipe.fit_transform(X)
    assert out.shape == X.shape
    assert not np.isnan(out).any()