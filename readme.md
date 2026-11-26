#### Project Proposal
#### vo2053 - Valentin Ortiz Ferretiz

# Predicting Big-Move Days in the S&P 500
#### A binary classification problem: at each day's close, a prediction is made of whether the S&P 500 will move more than 1% in either direction on the next trading day. Two models are compared, an interpretable decision tree and XGBoost, against the move implied by the VIX.

## Project at a glance

| Item | Choice |
| --- | --- |
| Problem type | **Binary classification** (big move vs. quiet day) on time-series data |
| Forecast horizon | **One trading day ahead**: features at day *t*'s close → label for day *t+1* |
| Data | S&P 500 and VIX daily data from Yahoo Finance, plus a calendar of scheduled economic events |
| One example | One trading day = one row of features and one label |
| Training / test | 2000–2021 for training and tuning (about 5,500 days); 2022–present for the final test (about 1,200 days) |
| Models | `DecisionTreeClassifier` (interpretable) and `XGBClassifier` (gradient boosting) |
| Baselines | Base rate; VIX-implied move rule |
| Main metrics | Precision, recall and F1 for the big-move class; average precision; ROC-AUC |

## 1. What problem are you trying to solve?

Each next trading day is classified as a **big-move day** or a quiet day for the S&P 500. A big-move day is defined as a day when the index closes more than 1% above or below the previous day's close. The task is framed as a **binary classification problem**:

- **y = 1 (big move):** |next-day return| > 1%
- **y = 0 (quiet day):** |next-day return| ≤ 1%

The output of the model is a class (1 or 0) and a probability of a big move, not a predicted return. For this reason, it is a classification problem and not a regression problem.

**Forecast setup:** the data is a time series, and the problem is a **one-step-ahead forecast**:

- The prediction is made at the close of day *t*, and only information available at that time is used.
- The prediction is for day *t+1* only. Predictions further ahead (for example, the next week) are outside the scope of this project.
- One prediction is made per trading day.

**Why this problem:** the direction of tomorrow's move is close to a coin flip, but its *size* is partly predictable. Turbulent days tend to be followed by turbulent days, and calm days by calm days. For this reason, the problem is considered realistic for a classifier.

**Why 1%:** the S&P 500's daily moves have historically had a standard deviation of roughly 1%, so a move above 1% is larger than a typical day. With this threshold, a usable minority class is obtained, and the threshold matches the daily move implied by the VIX at its typical level, which makes the VIX benchmark in section 4 meaningful. The exact share of big-move days in each period is computed and reported in the notebook.

**What the VIX is:** the VIX (Cboe Volatility Index, often called the market's "fear gauge") is a measure of how much the S&P 500 is expected to move over the next 30 days. It is calculated from the prices of S&P 500 options and expressed as an annualized percentage: a VIX of 16 indicates that a swing of about 16% over a year, or roughly 1% per day, is expected by the market (16 / √252 ≈ 1%).

**Why it matters:**

- **Options trading:** a profit is made by strategies such as a straddle (buying both a call and a put) when a large move occurs in either direction.
- **Risk management:** position sizes can be reduced by investors ahead of days with a high predicted chance of a big move.

## 2. Which dataset do you plan to use?

Daily market data will be obtained from **Yahoo Finance** using the `yfinance` Python library, covering **January 2000 to the present**. Data from December 1998 is also downloaded, only as a warm-up period, so that the rolling features (up to 252 trading days) are complete from the first day of 2000.

| Ticker | Data | Use |
| --- | --- | --- |
| ^GSPC | S&P 500 daily open, high, low, close, volume | Target and price-based features |
| ^VIX | CBOE Volatility Index daily close | The market's own expectation of volatility |

A small calendar of scheduled macroeconomic events will also be built: Federal Reserve FOMC decisions, CPI inflation reports and monthly jobs reports. CPI and jobs-report release dates will be obtained from the St. Louis Fed's free FRED API, and FOMC decision dates from the Federal Reserve's published meeting calendars (scheduled meetings only, since emergency meetings are not known in advance). The dates will be turned into yes/no features. These events are considered relevant because they are among the most common causes of large market moves, and their dates are announced in advance, so the model can be informed when a big move is more likely without any future information being used.

**How the time series becomes a table:** each trading day is one row. The row for day *t* contains features computed from data up to and including day *t*, and the label is built from day *t+1*'s return. For example:

| Date | Today's abs. return | 20-day volatility | VIX | … | y (tomorrow > 1%?) |
| --- | --- | --- | --- | --- | --- |
| day *t−1* | … | … | … | … | 0 or 1 |
| day *t* | … | … | … | … | 0 or 1 |

**Features** (all known at today's close):

| Group | Features | Lookback |
| --- | --- | --- |
| Recent move size | Today's absolute return; average absolute return over the last 5 days | 1–5 days |
| Realized volatility | Standard deviation of daily returns over 5, 10 and 20 days; ratio of 5-day to 20-day volatility | 5–20 days |
| Intraday range | (high − low) / close, today and its 10-day average | 1–10 days |
| VIX | Level, daily change, and level relative to its 20-day average | 1–20 days |
| Direction | Today's signed return; distance below the 52-week high | 1–252 days |
| Volume | Today's volume relative to its 20-day average | 20 days |
| Calendar | Day of week; three yes/no flags for whether tomorrow is a scheduled FOMC, CPI or jobs-report day | Known in advance |

**How much history is used:** two different amounts of history are involved.

- **Feature lookback:** each row's features use at most the previous 252 trading days (one year, for the 52-week high). Most features use 20 days or fewer.
- **Training span:** the models learn from all days from 2000 to 2021, about 5,500 rows. This period covers several very different market conditions (the dot-com crash, the 2008 financial crisis, calm years such as 2017, and COVID), so the models see both calm and turbulent periods.

**Data split (chronological, never shuffled):**

- **Training and tuning:** 2000–2021. Hyperparameters are chosen with `TimeSeriesSplit` cross-validation (5 folds, expanding window) inside this period: in each fold, the model is trained on all earlier years and validated on the years that follow. A gap of one day (`gap=1`) is used between training and validation, because the label of the last training day is built from the first validation day's return.
- **Test (used once, at the end):** 2022–present.

An unbiased estimate of performance on unseen data is provided by a separate test set that is never used for tuning. Learning from future data is prevented by the time-based split. Tomorrow's return is used only to build the label, never as a feature. The last day of the data has no label yet (tomorrow has not happened) and is dropped.

## 3. Which exact models do you plan to try?

Two models are trained on the same features and the same splits:

1. **`DecisionTreeClassifier`** (scikit-learn): the main, interpretable model.
2. **`XGBClassifier`** (the `xgboost` library): a gradient-boosting model, used to test whether a more powerful model finds signal that a single tree misses.

### Decision tree

**Why a decision tree:**

- **Interpretable:** readable rules are produced by a shallow tree, for example "if VIX > 22 and today's move > 1.5%, predict a big move."
- **Handles mixed features:** volatility levels, ratios and yes/no event flags can be used together without feature scaling.
- **Captures interactions:** interactions between features are captured; for example, an FOMC day may be found to matter more when volatility is already high.

**Hyperparameters tuned with `TimeSeriesSplit` cross-validation on 2000–2021:**

| Hyperparameter | Values to try | Purpose |
| --- | --- | --- |
| `max_depth` | 3, 4, 5, 6, 8 | Limits tree size to prevent overfitting |
| `min_samples_leaf` | 20, 50, 100, 200 | Requires enough days in each leaf for a reliable rule |
| `ccp_alpha` | 0, 0.0005, 0.001, 0.005 | Prunes branches that add little value |
| `class_weight` | None, 'balanced' | Keeps the model from ignoring the minority "big move" class |

Splits use the Gini impurity criterion.

### XGBoost

**What XGBoost is:** XGBoost (eXtreme Gradient Boosting) builds many small decision trees one after another. Each new tree is trained to correct the errors of the trees before it, and the final prediction combines all of them. It is an optimized implementation of gradient boosting, with built-in regularization to limit overfitting, and it is one of the strongest models for tabular data such as this feature table.

**Why XGBoost:**

- **Higher accuracy is usually obtained** than with a single tree, because many trees are combined.
- **The same inputs are used:** no feature scaling is needed, so the decision tree's features and splits are reused unchanged.
- **Class imbalance is handled** with the `scale_pos_weight` parameter.
- **A clear comparison is obtained:** if XGBoost performs much better than the tree, the tree's simple rules miss part of the signal; if the two perform similarly, the simple rules capture most of it.

The main cost is interpretability: XGBoost's hundreds of trees cannot be read as rules. Its feature importances are reported instead, to show which features it relies on most. The decision tree therefore remains the model used to explain the results.

**Hyperparameters tuned with the same `TimeSeriesSplit` cross-validation:**

| Hyperparameter | Values to try | Purpose |
| --- | --- | --- |
| `n_estimators` | 100, 300, 500 | Number of trees |
| `max_depth` | 2, 3, 4 | Keeps each tree small |
| `learning_rate` | 0.05, 0.1 | How much each new tree corrects the previous ones; smaller values are slower but less prone to overfitting |
| `min_child_weight` | 5, 20 | Requires enough data in each leaf, similar to `min_samples_leaf` |
| `scale_pos_weight` | 1, (quiet days / big-move days) | Gives more weight to the minority "big move" class, similar to `class_weight='balanced'` |

`subsample` and `colsample_bytree` are fixed at 0.8 (each tree uses a random 80% of the days and of the features), which reduces overfitting. scikit-learn's `HistGradientBoostingClassifier` implements a very similar algorithm and could be substituted; XGBoost is used as recommended in the proposal feedback.

**Libraries:** `yfinance` (data), `pandas` (features), `scikit-learn` (decision tree, cross-validation, metrics), `xgboost` (XGBoost), `matplotlib` (plots).

## 4. Which exact metrics do you plan to use to evaluate?

The following metrics will be reported for both models:

| Metric | Question it answers |
| --- | --- |
| Precision (big move) | When a big move is predicted by the model, how often is it right? |
| Recall (big move) | What share of actual big-move days were caught by the model? |
| F1-score (big move) | A single score balancing precision and recall; used to tune hyperparameters for both models |
| Average precision (AP) | How precise the model's big-move warnings are as recall increases, summarized across all thresholds (scikit-learn's `average_precision_score`, a summary of the precision-recall curve). A score of about the base rate is obtained by random guessing, so it suits imbalanced classes |
| ROC-AUC | Overall ranking ability; 0.5 means no better than random |
| Confusion matrix | Counts of correct predictions, false alarms and missed big moves |
| Accuracy | Reported for completeness, always next to the base rate |

Results will be compared with two simple reference points:

- **Base rate:** the share of big-move days in each period. Precision clearly above it is expected from the models.
- **VIX-implied move:** an expected daily move of about VIX / √252 is implied by the VIX (for example, a VIX of 16 implies about 1%). Whether big-move days are identified by the models better than by the simple rule "predict a big move when the VIX-implied move exceeds 1%" will be checked.

The comparison is organized from simplest to most complex:

| Approach | Question answered |
| --- | --- |
| Base rate | How often do big moves happen? |
| VIX-implied move rule | What does the options market already expect? |
| Decision tree | Do simple, readable rules add information beyond the VIX? |
| XGBoost | Does a more powerful model add even more? |

All metrics are reported on the training data, the cross-validation folds and the test period, so overfitting is shown as a gap between them. The final results are presented in one table (approach × metric) for the 2022–present test period.

## 5. How is your approach different from existing approaches?

Three common approaches already exist:

- **Direction prediction:** in many machine learning projects, whether the market goes up or down is predicted. Results are usually close to random, because daily direction is largely unpredictable.
- **Statistical volatility models:** in GARCH-family models, volatility is forecast as a continuous number. These models are well established but are not designed to answer a yes/no question, and only past returns are relied on.
- **The VIX:** the market's own forecast of volatility over the next 30 days, derived from option prices. It is a strong signal, but individual days are not distinguished by it.

The proposed approach differs in four ways:

1. **A practical yes/no target:** "will tomorrow move more than 1%?" can be mapped directly to trading and risk decisions, such as a straddle being bought or exposure being reduced.
2. **Predicting size instead of direction:** the part of market behavior that is actually predictable is targeted.
3. **Scheduled-event features:** known FOMC, CPI and jobs-report dates are combined with volatility signals, so it can be learned by the models that event days matter more in some conditions than others.
4. **Interpretable rules and a stronger model, both checked against the market:** readable rules are produced by the decision tree, and XGBoost tests whether a more powerful model finds additional signal. Both are evaluated against the VIX-implied move, to test whether information is added beyond what is already expected by the options market.
