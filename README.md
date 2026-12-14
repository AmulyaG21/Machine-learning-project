# Scrabble Player Rating Prediction

A machine learning project that predicts human Scrabble player ratings from game outcomes and opponent bot statistics, complete with exploratory data analysis, multi-model benchmarking, submission generation, and a Gradio web interface.

## Overview

Given game-level records between human players and three AI bots (`BetterBot`, `HastyBot`, and `STEEBot`), the notebook merges player and bot records per game, engineers player frequency and bot-encoding features, compares eight regression models using K-Fold cross-validation, exports predictions to `submission.csv`, saves the trained model (`model.pkl`), and serves an interactive prediction UI via Gradio.

## Project Structure

```text
machine learning project/
├── ScrabbleGame1.ipynb       # End-to-end EDA, feature engineering, training, evaluation & Gradio UI
├── data/
│   ├── train.csv/train.csv   # Training game-player records (100,820 rows)
│   ├── test.csv/test.csv     # Test game-player records (44,726 rows)
│   ├── games.csv/games.csv   # Game metadata (72,773 rows, 12 columns)
│   ├── turns.csv/turns.csv   # Turn-by-turn move logs (2,005,498 rows, 9 columns)
│   ├── sample_submission.csv # Sample submission format (22,363 rows)
│   └── submission.csv        # Generated predictions
├── submission.csv            # Latest generated test predictions (22,363 rows)
├── model.pkl                 # Serialized trained RandomForestRegressor model
└── README.md                 # Project documentation
```

> **Note for GitHub:** `model.pkl` (~394 MB) and `data/turns.csv/turns.csv` (~110 MB) exceed GitHub's 100 MB file size limit. Consider adding `*.pkl` and large CSV files to `.gitignore` or tracking them with Git LFS before pushing.

## Dataset Summary

| File | Rows | Columns | Description |
| --- | ---: | ---: | --- |
| `train.csv` | 100,820 | 4 | `game_id`, `nickname`, `score`, `rating` |
| `test.csv` | 44,726 | 4 | Bot rows (with ratings) and human rows (missing `rating` to predict) |
| `games.csv` | 72,773 | 12 | Game settings, lexicon, timing, rating mode, duration, winner |
| `turns.csv` | 2,005,498 | 9 | Turn-level racks, board locations, moves, and points |
| `sample_submission.csv` | 22,363 | 2 | Target submission format (`game_id`, `rating`) |

## Feature Engineering

`train` and `test` are concatenated, sorted by `game_id`, and split into human (`user_df`) and bot (`bot_df`) tables merged on `game_id` (`72,773` total games: `50,410` labeled training games and `22,363` unlabeled test games).

Model input features:
- `game_id`: Unique game identifier
- `user_score`: Final score achieved by the human player
- `bot_name`: Label-encoded opponent bot (`BetterBot = 0`, `HastyBot = 1`, `STEEBot = 2`)
- `bot_score`: Final score achieved by the bot
- `bot_rating`: Rating of the opponent bot
- `user_freq`: Total number of games played by the human user across the dataset

Target variable:
- `user_rating`: Human player's Scrabble rating

## Model Benchmarking (2-Fold Cross-Validation)

Eight regression models were evaluated on the labeled training set (`50,410` games), sorted by RMSE:

| Model | $R^2$ | RMSE | MAE |
| --- | ---: | ---: | ---: |
| **Random Forest (`RandomForestRegressor`)** | **0.840250** | **91.786876** | **54.905986** |
| LightGBM (`LGBMRegressor`) | 0.836670 | 92.814846 | 60.482418 |
| Gradient Boosting (`GradientBoostingRegressor`) | 0.721782 | 121.115781 | 87.255873 |
| Decision Tree (`DecisionTreeRegressor`) | 0.669252 | 132.070587 | 71.872644 |
| Linear Regression (`LinearRegression`) | 0.551497 | 153.803727 | 114.360005 |
| Ridge (`Ridge`) | 0.551497 | 153.803727 | 114.360014 |
| Lasso (`Lasso`) | 0.551455 | 153.811030 | 114.381434 |
| Neural Network (`MLPRegressor`) | -0.556835 | 284.598242 | 217.988130 |

## Getting Started

### Prerequisites

Install the required Python dependencies (Python 3.12 recommended):

```bash
python -m pip install jupyter ipykernel pandas numpy matplotlib seaborn scikit-learn==1.6.1 lightgbm gradio
```

### Running the Notebook

1. Open `ScrabbleGame1.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Verify the CSV paths in the data-loading cell point to your local `data/` directory.
3. Run all cells to reproduce the EDA plots, model benchmarks, `submission.csv`, `model.pkl`, and the Gradio web interface.

### Gradio Web Interface

The notebook includes a Gradio app (`Scrabble Game`) that accepts the 6 numeric features (`game_id`, `user_score`, `bot_name`, `bot_score`, `bot_rating`, `user_freq`) and predicts the human player's rating using the trained Random Forest model (`model.pkl`).

When launched locally, the interface is available at:

```text
http://127.0.0.1:7860
```
