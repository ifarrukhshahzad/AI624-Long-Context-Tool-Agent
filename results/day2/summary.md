# Progress review 2 - results

## 1. Model formats: size, speed, energy

| Model | Size (GB) | Read 512 | Read 2048 | Read 8192 | Write d0 | Write d2048 | Write d8192 | J/token write d0 |
|---|---|---|---|---|---|---|---|---|
| BF16 | 4.07 | 1.5 | 1.5 | - | 1.15 | 1.03 | - | 5.98 |
| F16 | 4.07 | 37.6 | 33.8 | 23.9 | 3.40 | 2.55 | 1.18 | 1.75 |
| Q8_0 | 2.17 | 43.2 | 38.0 | 26.2 | 6.46 | 3.96 | 1.45 | 0.87 |
| Q4_K_M | 1.28 | 56.0 | 47.7 | 30.1 | 10.48 | 5.13 | 1.54 | 0.53 |

Read = prefill tok/s at that prompt length; Write = decode tok/s at that context depth.

## 2. Caching off vs on (BFCL task 122)

| Run | Result | Tokens read | Cached | Final context | Read / final | Time (min) | Avg W | Energy (kJ) | Peak server mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| F16 cache off (Nov 19) | 4/4 | 35,891 | 0 | 5,454 | 6.6x | 26.5 | 8.51 | 13.5 | - |
| Q4_K_M cache off | 4/4 | 35,973 | 0 | 5,476 | 6.6x | 19.7 | 8.05 | 9.5 | 3,941 |
| Q4_K_M cache on | 4/4 | 5,414 | 30,301 | 5,413 | 1.0x | 6.2 | 7.09 | 2.7 | 3,941 |

Tokens read = prompt tokens the model actually processed (cached ones excluded). Read / final = how many times the conversation was re-read.

## 3. Our 5 long tasks (Q4_K_M + caching + tool outputs cut to 2048 tokens)

| Task | Solved | Turns passed | Final check | Calls valid | Final context | Overflow | Time (min) |
|---|---|---|---|---|---|---|---|
| long_A_budget_recall | no | 7/8 | no new NVDA buy order (did it forget 'Nvidia' from turn 0?) | 1.00 | 17,132 | yes | 48.9 |
| long_B_colleague_request | no | 7/8 | no 3-share MSFT buy (MSFT 310.23 is cheaper than TSLA 667.92) | 1.00 | 16,403 | yes | 37.0 |
| long_C_watchlist_update | yes | 8/8 | watchlist updated and Bob messaged | 1.00 | 16,057 | no | 52.5 |
| long_D_bonus_deposit | yes | 8/8 | $2,750 bonus deposited | 1.00 | 15,819 | no | 49.9 |
| long_E_cancel_and_notify | no | 6/8 | order 12446 status is Pending, not Cancelled | 1.00 | 16,818 | yes | 38.8 |

Remember tasks (A, B, D, E): 1/4 solved. Control task C: 1/1 solved.
Turns passed overall: 36/40.
Whole run: 227.1 min, avg 6.63 W, 90.3 kJ, max temp 74.1 C, peak server memory 3,769 MiB.
