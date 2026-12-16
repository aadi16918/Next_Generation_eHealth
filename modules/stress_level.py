
def predict_stress_level(features):
    """
    Stress prediction interface.
    A trained model and labelled data are needed for real predictions.
    """
    required_features = ["heart_rate", "activity"]

    for feature in required_features:
        if feature not in features:
            raise ValueError(f"Missing required feature: {feature}")

    return {
        "stress_level": "Insufficient data",
        "confidence": None,
        "method": "Placeholder - model not trained"
    }
