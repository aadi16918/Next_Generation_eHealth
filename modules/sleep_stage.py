
def predict_sleep_stage(features):
    """
    Basic sleep-stage estimation interface.
    This is a placeholder until a trained model is added.
    """
    required_features = ["heart_rate", "activity"]

    for feature in required_features:
        if feature not in features:
            raise ValueError(f"Missing required feature: {feature}")

    # Do not claim clinical sleep-stage detection without a trained model.
    return {
        "sleep_stage": "Insufficient data",
        "confidence": None,
        "method": "Placeholder - model not trained"
    }
