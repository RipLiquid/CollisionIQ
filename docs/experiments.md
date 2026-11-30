# Optional CollisionIQ experiments

Run these from the repository root with the installed virtual environment. Prepare the [Toronto dataset](../README.md#dataset) and run the cleaner before scripts that need the processed CSV.

| Task | Command |
|---|---|
| Inspect the raw GeoJSON | `python src/inspect_data.py` |
| Audit raw data quality | `python src/audit_data.py` |
| Generate the interactive Folium map | `python src/interactive_map.py` |
| Train the baseline model | `python src/train_model.py` |
| Compare logistic regression and random forest | `python src/compare_models.py` |
| Run the feature-engineering experiment | `python src/feature_model.py` |
| Plot feature importance | `python src/feature_importance.py` |
