@echo off
echo ============================================
echo Soiil Type Classification - Complete Pipeline
echo ============================================
echo.

echo Installing dependencies...
pip install -r requirements.txt

echo.
echo Generating dataset...
python src\data\generate_dataset.py

echo.
echo Training model...
python src\models\train_model.py

echo.
echo ============================================
echo Pipeline Complete!
echo Models saved to models\best_model.joblib
echo Dataset saved to data\raw\soil_data.csv
echo ============================================