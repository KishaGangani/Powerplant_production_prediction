# Power Plant Production Prediction

A deep learning regression project built with **PyTorch** to predict net hourly electrical energy output (`PE`) of a Combined Cycle Power Plant from ambient environmental conditions, achieving an **R² score of `0.9345`** on the test set.

## Project Structure

```text
Powerplant_production_prediction/
├── code/
│   └── Poerplant_production.ipynb   # Preprocessing, PyTorch ANN training, loss plot & evaluation
├── data/
│   └── powerplant_data.csv          # Combined Cycle Power Plant dataset (9,568 rows)
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset Overview

- **File:** `data/powerplant_data.csv`
- **Records:** 9,568 hourly observations, 5 columns (`0` missing values)
- **Features:**
  - `AT`: Ambient Temperature
  - `V`: Exhaust Vacuum
  - `AP`: Ambient Pressure
  - `RH`: Relative Humidity
- **Target:** `PE` — Net hourly electrical energy output (MW)

## Workflow & Model Architecture

1. **Train/Test Split:** 80/20 split (`random_state=42`).
2. **Feature Scaling:** `StandardScaler` fit on training data and applied to test data.
3. **PyTorch ANN (`nn.Module`):**
   - `Linear(4 → 6)` + `ReLU`
   - `Linear(6 → 6)` + `ReLU`
   - `Linear(6 → 1)` (continuous energy prediction)
4. **Training Configuration:**
   - Loss: `MSELoss`
   - Optimizer: `Adam`
   - Batch size: `32` (`DataLoader`)
   - Epochs: `100`
   - Checkpointing: Saves the best model state (`best_mpdel.pt`) based on validation loss, then reloads it for final evaluation.

## Results

| Metric | Value |
| --- | :---: |
| Train MSE | `20.53` |
| **Test MSE** | **`18.73`** |
| **Approx. Test RMSE** | **`4.33 MW`** |
| **Test R² Score** | **`0.9345`** |

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/KishaGangani/Powerplant_production_prediction.git
   cd Powerplant_production_prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Open the notebook**
   ```bash
   jupyter notebook code/Poerplant_production.ipynb
   ```

> **Notebook note:** Cell 1 reads `pd.read_csv("powerplant_data.csv")`. If running from `code/`, update that path to `../data/powerplant_data.csv`. Model checkpoint `best_mpdel.pt` is excluded via `.gitignore` and generated automatically during training.

## Author

- **Kisha Gangani** — [@KishaGangani](https://github.com/KishaGangani)
