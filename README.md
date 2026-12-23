# Big Mart Sales - Visualization and Prediction

A project on the Big Mart sales dataset: clean the data, explore it visually, then predict item-outlet sales with regression models.

## What I did

- Cleaned missing values and inconsistent category labels. The same category was written in different ways, which is a common real-data problem.
- Explored sales patterns with visualizations.
- Engineered features from the item and outlet information.
- Trained and compared 4 regression models.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## What I learned

Inconsistent labels look like a small thing, but they quietly split one category into several. Checking unique values in every categorical column is now a habit for me.
