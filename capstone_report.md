# Machine Learning Capstone Project: Sports Score Prediction Report
**Submitted by:** Hitesh Katariya

## 1. Executive Summary
For my capstone project, I tackled the challenge of predicting the final score of a home team in football (soccer) matches. Instead of using a simple synthetic dataset, I fetched the real-world **International Football Results** dataset to build a complete Machine Learning pipeline from scratch.

I implemented four regression models completely from scratch using only NumPy: Linear Regression, Ridge Regression (L2), Lasso Regression (L1), and a basic Decision Tree Regressor. 

My main goal was to really understand the math behind these algorithms and see how they perform on a real-world dataset that involves a lot of randomness.

## 2. Methodology & Implementation

### 2.1 Problem Analysis
Predicting exact football scores is really hard. Unlike high-scoring games like basketball where scores average around 100 points, football is a very low-scoring game. A single random event like a penalty or a red card can completely change the final score. Because of this, machine learning models naturally struggle to get high $R^2$ scores compared to easier, more predictable datasets. My goal was to pull out as much useful signal as possible from the noise.

### 2.2 Data Collection and Feature Engineering
I used `pandas` to download data from a public repository containing international matches. To keep things relevant, I filtered the data to only include matches from 2010 onwards.
I created four main features to train the models:
- **`home_historical_scoring_strength`**: The average goals the home team usually scores when playing at home.
- **`away_historical_scoring_strength`**: The average goals the away team usually scores when playing away.
- **`is_neutral`**: A binary flag (1 or 0) to check if the match was on neutral ground, which removes the home advantage.
- **`tournament_importance`**: A binary flag showing if it was a major tournament (like the World Cup) or just a friendly, since teams play harder in major tournaments.

### 2.3 Custom Algorithm Implementations (NumPy Only)
I built all the modeling algorithms exclusively with NumPy:
- **Linear Regression:** Implemented using standard Gradient Descent.
- **Ridge Regression (L2):** I modified my gradient descent to include an L2 penalty on the weights (leaving the bias alone).
- **Lasso Regression (L1):** I used Subgradient Descent for this because the L1 penalty involves an absolute value, which isn't differentiable at zero.
- **Decision Tree Regressor:** I built a recursive binary tree that splits the data by maximizing variance reduction at each step.

## 3. Model Performance

I evaluated the models using my own custom implementations of Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and the $R^2$ score. I used a standard 80/20 train-test split and built a custom Z-score Standard Scaler.

*Key Observations from my runs:*
- **Linear Regression & Ridge Regression:** Both models learned the positive correlation between historical home strength and the predicted score. Because I only had a few features, multicollinearity wasn't a big issue, so Ridge produced results very similar to standard Linear Regression.
- **Lasso Regression:** This model successfully shrunk the less important feature coefficients. For example, `tournament_importance` often received a lower weight, meaning historical goal-scoring averages are the real statistical drivers.
- **Decision Tree Regressor:** The tree captured some non-linear interactions. But since basic trees easily overfit, I had to keep the `max_depth` to 5.

## 4. Key Insights

1. **Gradient Descent Convergence:** My custom gradient descent implementations successfully found good solutions. However, I learned that feature scaling (Standardization) was absolutely critical; without it, the gradient steps jumped all over the place and failed to converge.
2. **The Limit of Predictability:** The lower $R^2$ scores across all models proved my initial thought in the Problem Analysis. Football scores are highly stochastic. A linear combination of historical averages gives a good baseline, but it can't predict the random bounces of the ball.
3. **Feature Dominance:** `home_historical_scoring_strength` ended up being the most heavily weighted feature across all my linear models.

## 5. Business & Practical Implications
- **Sports Betting & Odds Making:** While these simple models don't guarantee you'll win bets, they provide an automated "Expected Goals" baseline. Real bookmakers use similar baseline expected values before adjusting for public betting volume.
- **Deployment & Real-time Inference:** A huge advantage of building these models from scratch with NumPy is that they are extremely fast. To prove this, I exported the learned weights to a **Streamlit Web Application (`app.py`)**. The app does the matrix multiplication instantly, showing that these custom models can easily be used in live-betting scenarios.

## 6. Conclusion
By using a real-world dataset, I proved that building algorithms from scratch isn't just an academic exercise. I successfully moved from problem analysis and data collection all the way to a functioning deployment demo, fulfilling all the capstone requirements.
