# xLSTM-Mixer upstream subset

Source revision [730b0531aa9456e498765028f3c22ca3677de42e](https://github.com/mauricekraus/xLSTM-Mixer/tree/730b0531aa9456e498765028f3c22ca3677de42e). Copyright (c) 2025 Maurice Kraus. See LICENSE.

This subset contains the model, task enum and layers required to run it. The imported decomposition layer retains its two required definitions. The imports are relative within this copy, and the sLSTM layer selects the official vanilla backend for CPU execution.

Kraus, Divo, Dhami and Kersting, “xLSTM-Mixer: Multivariate Time Series Forecasting by Mixing via Scalar Memories.” [Article](https://arxiv.org/abs/2410.16928)
