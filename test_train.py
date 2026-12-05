from train import train

def test_training_pipeline():
    model, metrics = train()
    assert model.n_features_in_ == 30
    assert 0 <= metrics["roc_auc"] <= 1
    assert sum(map(sum,metrics["confusion_matrix"])) == 114
