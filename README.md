# SVR-tuned-with-GA
 - This repo is made for my Homework at a University that will not be named :)
 - The data used in this repo is not mine, so it will not be published here
 - This code was made with the help of ChatGPT Codex 6.2 Sol-Light
# Method

This project uses **Support Vector Regression (SVR) with a Gaussian radial basis function (RBF) kernel** to predict grid load and solar panel power at 30-minute intervals.

## Grid load prediction

The load model predicts `P_giao (kW)` using the timestamp and `Holiday Type`. Month, time of day, and day of week are encoded with sine and cosine so that nearby times remain close across boundaries such as midnight and the end of the year. A 12-hour harmonic helps capture multiple peaks within a day. Holiday types are encoded as `0`, `0.5`, and `1`.

A genetic algorithm implemented with **PyGAD** tunes the SVR hyperparameters `C`, `gamma`, and `epsilon` on a base-10 logarithmic scale. The fitness function is **negative mean squared error (−MSE)** on the last seven days of available readings in each training month. After tuning, the model is refit on all readings from the training months.

## Solar panel power prediction

The solar panel model predicts `P_PV (kW)` from solar irradiance (`ALLSKY`), air temperature (`T2M`), and corrected precipitation (`PRECTOTCORR_Clean`). It fits a separate SVR with fixed hyperparameters for each rainy season (May–November) and dry season (December–April).

Local Gaussian RBF interpolation estimates weather at the half-hour timestamps between hourly readings. The original hourly weather readings are retained, and the SVR uses the resulting weather series to predict power every 30 minutes.

## Training and evaluation

Both models use the first two months of each three-month group for training and hold out the third month for evaluation.

| Training months | Held-out month |
| --- | --- |
| November–December | January |
| February–March | April |
| May–June | July |
| August–September | October |

Predictions are compared with hourly measurements at matching timestamps using **mean absolute error (MAE)** and **root mean squared error (RMSE)**, both reported in kW. This split evaluates performance on held-out months within the historical dataset. A real-time forecasting evaluation would require training only on data available before each forecast.
