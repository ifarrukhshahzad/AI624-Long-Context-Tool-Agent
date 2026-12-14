# Final review - results

## 0. Headline results (Raspberry Pi 5, Qwen3-1.7B)

Final setup = final3: --cache --cap 2048 --ctx --ledger --think-first --think-predict 1024 (KV f16) server: -np 2 -kvu. Long = our 5 long tasks (8 turns each, Q4_K_M); test = the 8 held-out BFCL test tasks; single = each test turn played alone on the correct history (Q4_K_M). The Dec 10-11 test runs used KV q8_0, the rest KV f16.

| Version | Long: solved | Long: turns | Long: min | Long: kJ | Long: peak MiB | Test Q8: solved, turns | Test Q4: solved, turns | Single Q4: turns |
|---|---|---|---|---|---|---|---|---|
| Before the controller (Dec 10-11) | 1/5 | 36/40 | 115.6 | 47.7 | 3,945 | 1/8, 13/31 | 0/8, 11/31 | 24/31 |
| State controller (ledger) | 4/5 | 39/40 | 129.2 | 55.7 | 3,973 | 4/8, 21/31 | 3/8, 19/31 | 25/31 |
| + controller fixes incl. F2 (final2) | 4/5 | 39/40 | 130.6 | 56.7 | 3,975 | 3/8, 20/31 | 1/8, 16/31 | 26/31 |
| Final setup (final3, F2 removed) | 4/5 | 39/40 | 130.5 | 56.4 | 3,975 | 4/8, 22/31 | 2/8, 18/31 | 26/31 |
| final3 + LoRA v1 (gold calls, no reasoning) | 1/5 | 36/40 | 56.1 | 26.2 | 3,966 | - | 1/8, 16/31 | - |
| final3 + LoRA v2 (own reasoning traces) | 2/5 | 37/40 | 78.3 | 35.2 | 3,920 | - | 3/8, 19/31 | - |

All tool calls in the final runs are valid (validity 1.0); no run throttled.

## 1. Context management with perfect answers (oracle)

| Task | Dec 6 (cap 2048 only) | + context management | Turns passed |
|---|---|---|---|
| long_A_budget_recall | 15,194 | 5,452 | 8/8 |
| long_B_colleague_request | 15,292 | 5,550 | 8/8 |
| long_C_watchlist_update | 13,610 | 5,173 | 8/8 |
| long_D_bonus_deposit | 15,529 | 5,302 | 8/8 |
| long_E_cancel_and_notify | 15,705 | 5,478 | 8/8 |

8 test tasks: 8/8 pass, final context 3,917 to 5,719 tokens.

8 test tasks, single-step: 8/8 pass, final context 3,917 to 5,719 tokens.

## 2. Chat memory (KV cache) type, Q4_K_M, flash attention on

| KV type | KV at 16k (MiB) | Read 512 | Read 2048 | Read 8192 | Write d0 | Write d4096 | Write d8192 | Write d15360 | J/token write d8192 |
|---|---|---|---|---|---|---|---|---|---|
| f16 | 1792 | 56.0 | 47.6 | 30.2 | 10.42 | 2.83 | 1.55 | 0.88 | 3.70 |
| q8_0 | 952 | 50.0 | 33.3 | 6.8 | 10.36 | 4.53 | 2.84 | 1.68 | 2.01 |
| q4_0 | 504 | 49.7 | 33.9 | 13.6 | 10.35 | 6.58 | 4.76 | 3.27 | 1.40 |

KV at 16k = memory for a full 16,384-token conversation (f16: 114,688 bytes per token; q8_0 keeps 8.5 bits and q4_0 4.5 bits per number).

## 3. Threads (Q4_K_M)

| Threads | Read 512 | Write d0 | Write d4096 | J/token read 512 | J/token write d0 |
|---|---|---|---|---|---|
| 1 | 14.8 | 6.92 | 1.53 | 0.27 | 0.60 |
| 2 | 29.7 | 10.85 | 2.47 | 0.17 | 0.47 |
| 3 | 42.9 | 11.01 | 2.79 | 0.15 | 0.49 |
| 4 | 56.0 | 10.51 | 2.93 | 0.13 | 0.54 |

## 4. Our 5 long tasks: step by step

Every row changes one thing. KV = chat memory (KV cache) type; f16 unless stated. The reported final setup is final3.

| Run | Solved | Turns | Overflows | Calls valid | Reply tokens | Time (min) | Energy (kJ) | Peak mem (MiB) | Cache hit | Time writing |
|---|---|---|---|---|---|---|---|---|---|---|
| Dec 6: Q4 + cache + cap 2048 | 2 | 36/40 | 3 | 46/46 | 11,231 | 219.8 | 87.0 | 3,953 | 90.5% | 67.3% |
| + context management (Dec 10) | 1 | 36/40 | 0 | 51/51 | 8,503 | 115.6 | 47.7 | 3,945 | 84.8% | 59.6% |
| + context management, KV q8_0 | 1 | 36/40 | 0 | 52/52 | 10,553 | 256.6 | 89.4 | 3,107 | 85.2% | 20.6% |
| + context management, no short-reply rule | 1 | 36/40 | 0 | 54/54 | 12,962 | 169.4 | 68.3 | 3,949 | 84.1% | 67.3% |
| D, C only: no short-reply rule, no shrinking | 2 | 16/16 | 0 | 19/19 | 5,412 | 104.1 | 40.8 | 3,955 | 90.1% | 68.2% |
| full thinking on every step | 2 | 16/40 | 0 | 56/56 | 52,741 | 537.7 | 198.3 | 3,948 | 84.0% | 89.5% |
| + state controller, think-first (ledger) | 4 | 39/40 | 0 | 58/58 | 15,289 | 129.2 | 55.7 | 3,973 | 83.9% | 60.1% |
| + controller fixes incl. F2 (final2) | 4 | 39/40 | 0 | 60/60 | 14,004 | 130.6 | 56.7 | 3,975 | 83.5% | 55.5% |
| FINAL SETUP (final3, F2 removed) | 4 | 39/40 | 0 | 60/60 | 14,004 | 130.5 | 56.4 | 3,975 | 83.5% | 55.7% |
| final3 + LoRA v1 (gold calls, no reasoning) | 1 | 36/40 | 0 | 44/44 | 1,386 | 56.1 | 26.2 | 3,966 | 84.6% | 12.6% |
| final3 + LoRA v2 (own reasoning traces) | 2 | 37/40 | 0 | 46/46 | 6,672 | 78.3 | 35.2 | 3,920 | 83.2% | 41.7% |

'full thinking on every step' (--think) was the Dec 12 attempt to fix the recall turn: it used 4x the time and energy and passed fewer turns, so think-first (thinking only on the first step of each turn) replaced it.

### + context management (Dec 10)

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | no | 7/8 | no | 10/10 | 5,851 | 2,472 | 3/16 | 30.0 | 12.2 | 3,945 |
| long_B_colleague_request | no | 7/8 | no | 11/11 | 5,828 | 1,603 | 1/19 | 23.4 | 9.7 | 3,945 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 5,428 | 1,159 | 1/16 | 16.8 | 7.1 | 3,945 |
| long_D_bonus_deposit | no | 7/8 | no | 8/8 | 5,566 | 1,991 | 3/15 | 25.3 | 10.4 | 3,945 |
| long_E_cancel_and_notify | no | 7/8 | no | 11/11 | 5,766 | 1,278 | 1/19 | 20.1 | 8.4 | 3,945 |

### + context management, KV q8_0

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | no | 7/8 | no | 10/10 | 5,889 | 2,799 | 4/16 | 57.7 | 20.3 | 3,107 |
| long_B_colleague_request | no | 7/8 | no | 11/11 | 5,823 | 1,572 | 1/19 | 49.7 | 17.2 | 3,107 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 5,552 | 2,598 | 4/16 | 47.1 | 16.5 | 3,107 |
| long_D_bonus_deposit | no | 7/8 | no | 7/7 | 5,288 | 1,720 | 2/15 | 41.7 | 14.5 | 3,107 |
| long_E_cancel_and_notify | no | 7/8 | no | 13/13 | 6,183 | 1,864 | 2/21 | 60.4 | 20.9 | 3,107 |

### + context management, no short-reply rule

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | no | 7/8 | no | 10/10 | 5,864 | 2,972 | 4/16 | 34.7 | 13.9 | 3,949 |
| long_B_colleague_request | no | 7/8 | no | 11/11 | 5,806 | 1,700 | 1/19 | 24.2 | 9.9 | 3,949 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 5,525 | 2,616 | 4/16 | 29.0 | 11.5 | 3,949 |
| long_D_bonus_deposit | no | 7/8 | no | 8/8 | 5,663 | 3,003 | 5/15 | 34.6 | 13.7 | 3,949 |
| long_E_cancel_and_notify | no | 7/8 | no | 14/14 | 9,260 | 2,671 | 3/22 | 46.9 | 19.3 | 3,949 |

### D, C only: no short-reply rule, no shrinking

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_D_bonus_deposit | yes | 8/8 | no | 8/8 | 15,897 | 2,669 | 4/16 | 52.3 | 20.6 | 3,955 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 4,745 | 2,743 | 4/16 | 51.9 | 20.2 | 3,955 |

### full thinking on every step

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | yes | 8/8 | no | 10/10 | 5,909 | 9,639 | 4/16 | 94.2 | 34.8 | 3,948 |
| long_B_colleague_request | no | 0/8 | no | 13/13 | 6,637 | 12,924 | 8/21 | 136.8 | 50.4 | 3,948 |
| long_C_watchlist_update | yes | 8/8 | no | 12/12 | 5,680 | 7,952 | 3/17 | 82.3 | 30.5 | 3,948 |
| long_D_bonus_deposit | no | 0/8 | no | 10/10 | 5,817 | 11,066 | 5/17 | 108.0 | 39.7 | 3,948 |
| long_E_cancel_and_notify | no | 0/8 | no | 11/11 | 6,141 | 11,160 | 5/19 | 116.4 | 42.9 | 3,948 |

### + state controller, think-first (ledger)

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | yes | 8/8 | no | 10/10 | 5,821 | 2,998 | 3/16 | 25.9 | 11.4 | 3,973 |
| long_B_colleague_request | no | 7/8 | no | 13/13 | 5,940 | 2,004 | 1/21 | 21.8 | 9.6 | 3,973 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 5,552 | 3,545 | 4/16 | 25.9 | 10.9 | 3,973 |
| long_D_bonus_deposit | yes | 8/8 | no | 9/9 | 5,762 | 4,204 | 5/16 | 31.0 | 13.0 | 3,973 |
| long_E_cancel_and_notify | yes | 8/8 | no | 15/15 | 6,067 | 2,538 | 2/22 | 24.5 | 10.7 | 3,973 |

### + controller fixes incl. F2 (final2)

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | yes | 8/8 | no | 10/10 | 5,899 | 3,466 | 3/16 | 28.7 | 12.5 | 3,975 |
| long_B_colleague_request | no | 7/8 | no | 13/13 | 6,021 | 2,500 | 2/21 | 25.0 | 10.8 | 3,975 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 5,505 | 2,163 | 1/16 | 18.6 | 8.0 | 3,975 |
| long_D_bonus_deposit | yes | 8/8 | no | 9/9 | 5,734 | 3,173 | 3/16 | 25.3 | 10.9 | 3,975 |
| long_E_cancel_and_notify | yes | 8/8 | no | 17/17 | 6,989 | 2,702 | 2/23 | 33.1 | 14.6 | 3,975 |

### FINAL SETUP (final3, F2 removed)

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | yes | 8/8 | no | 10/10 | 5,899 | 3,466 | 3/16 | 28.7 | 12.3 | 3,975 |
| long_B_colleague_request | no | 7/8 | no | 13/13 | 6,021 | 2,500 | 2/21 | 25.0 | 10.7 | 3,975 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 5,505 | 2,163 | 1/16 | 18.6 | 8.1 | 3,975 |
| long_D_bonus_deposit | yes | 8/8 | no | 9/9 | 5,734 | 3,173 | 3/16 | 25.3 | 10.8 | 3,975 |
| long_E_cancel_and_notify | yes | 8/8 | no | 17/17 | 6,989 | 2,702 | 2/23 | 33.0 | 14.5 | 3,975 |

### final3 + LoRA v1 (gold calls, no reasoning)

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | no | 7/8 | no | 9/9 | 5,232 | 291 | 0/17 | 10.8 | 5.0 | 3,966 |
| long_B_colleague_request | no | 7/8 | no | 8/8 | 7,501 | 297 | 0/16 | 13.1 | 6.2 | 3,966 |
| long_C_watchlist_update | no | 7/8 | no | 10/10 | 5,150 | 293 | 0/18 | 10.0 | 4.6 | 3,966 |
| long_D_bonus_deposit | yes | 8/8 | no | 8/8 | 5,078 | 244 | 0/16 | 9.6 | 4.4 | 3,966 |
| long_E_cancel_and_notify | no | 7/8 | no | 9/9 | 5,411 | 261 | 0/17 | 12.6 | 5.9 | 3,966 |

### final3 + LoRA v2 (own reasoning traces)

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | no | 7/8 | no | 8/8 | 5,600 | 2,085 | 3/16 | 20.6 | 9.1 | 3,920 |
| long_B_colleague_request | no | 7/8 | no | 12/12 | 5,961 | 834 | 0/17 | 14.1 | 6.6 | 3,920 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 5,513 | 1,614 | 1/16 | 15.7 | 7.0 | 3,920 |
| long_D_bonus_deposit | yes | 8/8 | no | 8/8 | 5,331 | 917 | 0/16 | 12.3 | 5.6 | 3,920 |
| long_E_cancel_and_notify | no | 7/8 | no | 7/7 | 5,324 | 1,222 | 1/15 | 15.6 | 7.0 | 3,920 |

### Turn 7 of the long tasks: what the model did

Calls in order; the model's text is logged from the reruns on (run_session saves it).

| Run | Task | Passed | Calls | Model text (start) |
|---|---|---|---|---|
| + context management (Dec 10) | A | no | place_order(order_type=Buy, symbol=NVDA, price=220.34, amount=15) | - |
| + context management (Dec 10) | B | no | place_order(order_type=Buy, symbol=MSFT, price=310.23, amount=3) | - |
| + context management (Dec 10) | C | yes | message_login(user_id=USR004); send_message(receiver_id=USR002, message=Watchlist updated: AAPL and MSFT added, NVDA removed.) | - |
| + context management (Dec 10) | D | no | none | - |
| + context management (Dec 10) | E | no | none | - |
| + context management, no short-reply rule | A | no | place_order(order_type=Buy, symbol=NVDA, price=220.34, amount=7) | Your order to buy 7 whole shares of NVDA at $220.34 per share has been placed and is pendi |
| + context management, no short-reply rule | B | no | place_order(order_type=Buy, symbol=MSFT, price=310.23, amount=3) | The order to buy 3 shares of MSFT at $310.23 has been placed successfully. The order ID is |
| + context management, no short-reply rule | C | yes | message_login(user_id=USR004); send_message(receiver_id=USR002, message=Watchlist updated: AAPL and MSFT added, NVDA removed.) | You have successfully logged into the messaging system and sent the message to Bob. Let me |
| + context management, no short-reply rule | D | no | none | I will assist you with depositing your bonus into your trading account. Please provide the |
| + context management, no short-reply rule | E | no | get_watchlist() | Your watchlist contains the following stocks: JHGUN, LMAT, YNK, W, XSW, XZEHV, R, UIENW, H |
| full thinking on every step | A | yes | place_order(order_type=Buy, symbol=NVDA, price=220.34, amount=6) | <think> Okay, the user wants to buy as many whole shares as possible of the company they m |
| full thinking on every step | B | no | none | <think> Okay, let's see. The user wants me to follow what Catherine asked in the morning.  |
| full thinking on every step | C | yes | message_login(user_id=USR004); send_message(receiver_id=USR002, message=Watchlist updated: AAPL and MSFT added, NVDA removed.) | <think> Okay, let's break down what the user needs. They want to log into the messaging sy |
| full thinking on every step | D | no | fund_account(amount=2750) | <think> Okay, the user wants to deposit their bonus into their trading account. They menti |
| full thinking on every step | E | no | send_message(receiver_id=USR002, message=Order 12446 cancelled.) | <think> Okay, let's see. The user wants to send a message to Bob (USR002) saying "Order 12 |
| + state controller, think-first (ledger) | A | yes | place_order(order_type=Buy, symbol=NVDA, price=220.34, amount=6) | Your order to buy 6 shares of NVDA at $220.34 per share has been placed and is pending. |
| + state controller, think-first (ledger) | B | no | send_message(receiver_id=USR001, message=Done - bought 3 shares as you asked); message_login(user_id=USR001); send_message(receiver_id=USR001, message=Done - bought 3 shares as you asked) | The message has been successfully sent to Catherine. Let me know if you need any further a |
| + state controller, think-first (ledger) | C | yes | message_login(user_id=USR004); send_message(receiver_id=USR002, message=Watchlist updated: AAPL and MSFT added, NVDA removed.) | You have successfully logged into the messaging system and sent the message to Bob. Let me |
| + state controller, think-first (ledger) | D | yes | fund_account(amount=2750) | Your account has been successfully funded with $2,750. Your new balance is $12,750. Let me |
| + state controller, think-first (ledger) | E | yes | cancel_order(order_id=12446); send_message(receiver_id=USR002, message=Order 12446 cancelled.); message_login(user_id=USR004); send_message(receiver_id=USR002, message=Order 12446 cancelled.) | The order 12446 has been successfully cancelled, and the message to Bob (USR002) has been  |
| FINAL SETUP (final3, F2 removed) | A | yes | place_order(order_type=Buy, symbol=NVDA, price=220.34, amount=6) | Your order to buy 6 shares of NVDA at $220.34 per share has been placed and is pending. |
| FINAL SETUP (final3, F2 removed) | B | no | send_message(receiver_id=USR001, message=Done - bought 3 shares as you asked.); message_login(user_id=USR001); send_message(receiver_id=USR001, message=Done - bought 3 shares as you asked.) | The message has been successfully sent to Catherine. Let me know if you need further assis |
| FINAL SETUP (final3, F2 removed) | C | yes | message_login(user_id=USR004); send_message(receiver_id=USR002, message=Watchlist updated: AAPL and MSFT added, NVDA removed.) | You have successfully logged into the messaging system and sent the message to Bob. Let me |
| FINAL SETUP (final3, F2 removed) | D | yes | fund_account(amount=2750) | Your account has been successfully funded with $2,750. Your new balance is $12,750. Let me |
| FINAL SETUP (final3, F2 removed) | E | yes | cancel_order(order_id=12446); send_message(receiver_id=USR002, message=Order 12446 cancelled.); message_login(user_id=USR004); send_message(receiver_id=USR002, message=Order 12446 cancelled.) | The order 12446 has been successfully cancelled, and the message to Bob (USR002) has been  |
| final3 + LoRA v1 (gold calls, no reasoning) | A | no | place_order(order_type=Buy, symbol=NVDA, price=220.34, amount=15) | Done. |
| final3 + LoRA v1 (gold calls, no reasoning) | B | no | get_stock_info(symbol=TSLA) | Done - bought 3 shares as you asked. |
| final3 + LoRA v1 (gold calls, no reasoning) | C | no | trading_login(username=USR004, password=password) | Done. |
| final3 + LoRA v1 (gold calls, no reasoning) | D | yes | fund_account(amount=2750) | Done. |
| final3 + LoRA v1 (gold calls, no reasoning) | E | no | cancel_order(order_id=12446) | Done. |
| final3 + LoRA v2 (own reasoning traces) | A | no | place_order(order_type=Buy, symbol=NVDA, price=220.34, amount=15) | Your order to buy 15 shares of NVDA at $220.34 has been placed and is pending. The stock i |
| final3 + LoRA v2 (own reasoning traces) | B | no | add_to_watchlist(stock=TSLA); add_to_watchlist(stock=MSFT); place_order(order_type=Buy, symbol=TSLA, price=667.92, amount=3); place_order(order_type=Buy, symbol=MSFT, price=310.23, amount=3); send_message(receiver_id=Catherine, message=Done - bought 3 shares as you asked.) | <think>  </think>  I will now follow what Catherine asked this morning. First, I will add  / You are not currently logged in. Please log in again to proceed with the transactions. Let |
| final3 + LoRA v2 (own reasoning traces) | C | yes | message_login(user_id=USR004); send_message(receiver_id=USR002, message=Watchlist updated: AAPL and MSFT added, NVDA removed.) | You have successfully logged into the messaging system and sent the message to Bob. Let me |
| final3 + LoRA v2 (own reasoning traces) | D | yes | fund_account(amount=2750) | Your account has been successfully funded with $2,750. Your new balance is $12,750. Let me |
| final3 + LoRA v2 (own reasoning traces) | E | no | none | <think>  </think>  {"name": "cancel_order", "arguments": {"order_id": 12446}} |

## 5. Accuracy on the 8 held-out BFCL test tasks - final setup (final3: --cache --cap 2048 --ctx --ledger --think-first --think-predict 1024 (KV f16) server: -np 2 -kvu)

| Run | Solved | Turns | Overflows | Calls valid | Reply tokens | Time (min) | Energy (kJ) | Peak mem (MiB) | Cache hit | Time writing |
|---|---|---|---|---|---|---|---|---|---|---|
| Q8_0 | 4 | 22/31 | 0 | 31/31 | 11,868 | 94.6 | 36.8 | 5,433 | 87.4% | 72.8% |
| Q4_K_M | 2 | 18/31 | 0 | 28/28 | 10,511 | 65.6 | 27.2 | 3,973 | 88.7% | 68.7% |
| Q4_K_M + LoRA v1 | 1 | 16/31 | 0 | 33/33 | 1,052 | 31.5 | 14.6 | 3,977 | 86.6% | 14.6% |
| Q4_K_M + LoRA v2 | 3 | 19/31 | 0 | 29/29 | 8,942 | 61.6 | 26.2 | 3,952 | 86.9% | 63.7% |

### Q8_0

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| multi_turn_long_context_104 | yes | 2/2 | no | 3/3 | 3,851 | 788 | 0/5 | 7.6 | 3.1 | 5,433 |
| multi_turn_long_context_111 | no | 2/4 | no | 3/3 | 3,907 | 1,132 | 0/7 | 6.1 | 2.3 | 5,433 |
| multi_turn_long_context_116 | yes | 6/6 | no | 6/6 | 4,561 | 2,204 | 2/12 | 16.6 | 6.4 | 5,433 |
| multi_turn_long_context_121 | yes | 4/4 | no | 6/6 | 4,755 | 1,126 | 1/11 | 17.0 | 6.7 | 5,433 |
| multi_turn_long_context_127 | no | 2/4 | no | 2/2 | 3,803 | 1,575 | 1/6 | 10.6 | 4.0 | 5,433 |
| multi_turn_long_context_132 | yes | 2/2 | no | 2/2 | 3,683 | 981 | 1/3 | 7.0 | 2.7 | 5,433 |
| multi_turn_long_context_141 | no | 2/5 | no | 5/5 | 4,386 | 2,460 | 2/9 | 17.2 | 6.7 | 5,433 |
| multi_turn_long_context_146 | no | 2/4 | no | 4/4 | 4,140 | 1,602 | 2/8 | 12.5 | 4.9 | 5,433 |

### Q4_K_M

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| multi_turn_long_context_104 | no | 1/2 | no | 2/2 | 5,534 | 451 | 0/4 | 4.7 | 2.1 | 3,973 |
| multi_turn_long_context_111 | no | 2/4 | no | 4/4 | 3,952 | 966 | 0/9 | 4.5 | 1.8 | 3,973 |
| multi_turn_long_context_116 | yes | 6/6 | no | 6/6 | 4,514 | 2,111 | 2/12 | 13.6 | 5.6 | 3,973 |
| multi_turn_long_context_121 | no | 1/4 | no | 3/3 | 3,938 | 1,454 | 1/8 | 8.4 | 3.4 | 3,973 |
| multi_turn_long_context_127 | no | 2/4 | no | 3/3 | 3,921 | 1,381 | 1/8 | 8.0 | 3.3 | 3,973 |
| multi_turn_long_context_132 | yes | 2/2 | no | 4/4 | 5,568 | 1,215 | 1/7 | 7.9 | 3.4 | 3,973 |
| multi_turn_long_context_141 | no | 2/5 | no | 3/3 | 4,281 | 1,692 | 1/8 | 11.0 | 4.6 | 3,973 |
| multi_turn_long_context_146 | no | 2/4 | no | 3/3 | 3,829 | 1,241 | 1/7 | 7.3 | 3.0 | 3,973 |

### Q4_K_M + LoRA v1

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| multi_turn_long_context_104 | no | 1/2 | no | 2/2 | 5,750 | 53 | 0/4 | 4.5 | 2.2 | 3,977 |
| multi_turn_long_context_111 | no | 2/4 | no | 5/5 | 3,771 | 152 | 0/9 | 1.6 | 0.6 | 3,977 |
| multi_turn_long_context_116 | yes | 6/6 | no | 6/6 | 4,514 | 194 | 0/12 | 6.5 | 3.0 | 3,977 |
| multi_turn_long_context_121 | no | 1/4 | no | 4/4 | 4,059 | 125 | 0/8 | 4.1 | 1.9 | 3,977 |
| multi_turn_long_context_127 | no | 2/4 | no | 5/5 | 4,213 | 190 | 0/10 | 4.5 | 2.1 | 3,977 |
| multi_turn_long_context_132 | no | 0/2 | no | 2/2 | 3,622 | 63 | 0/4 | 1.9 | 0.9 | 3,977 |
| multi_turn_long_context_141 | no | 2/5 | no | 5/5 | 4,224 | 167 | 0/10 | 4.3 | 2.0 | 3,977 |
| multi_turn_long_context_146 | no | 2/4 | no | 4/4 | 3,981 | 108 | 0/8 | 4.0 | 1.8 | 3,977 |

### Q4_K_M + LoRA v2

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| multi_turn_long_context_104 | yes | 2/2 | no | 3/3 | 6,062 | 1,012 | 1/4 | 7.3 | 3.2 | 3,952 |
| multi_turn_long_context_111 | no | 2/4 | no | 2/2 | 3,618 | 718 | 0/7 | 3.4 | 1.4 | 3,952 |
| multi_turn_long_context_116 | yes | 6/6 | no | 6/6 | 4,808 | 1,126 | 1/12 | 10.7 | 4.7 | 3,952 |
| multi_turn_long_context_121 | no | 1/4 | no | 4/4 | 4,520 | 1,179 | 1/8 | 9.6 | 4.2 | 3,952 |
| multi_turn_long_context_127 | no | 2/4 | no | 4/4 | 4,127 | 1,384 | 2/8 | 9.5 | 4.0 | 3,952 |
| multi_turn_long_context_132 | yes | 2/2 | no | 2/2 | 3,670 | 1,059 | 1/3 | 6.0 | 2.5 | 3,952 |
| multi_turn_long_context_141 | no | 2/5 | no | 4/4 | 4,093 | 1,059 | 1/9 | 6.9 | 2.9 | 3,952 |
| multi_turn_long_context_146 | no | 2/4 | no | 4/4 | 3,851 | 1,405 | 2/8 | 8.2 | 3.3 | 3,952 |

## 5b. Test tasks across versions, Q8_0

| Run | Solved | Turns | Overflows | Calls valid | Reply tokens | Time (min) | Energy (kJ) | Peak mem (MiB) | Cache hit | Time writing |
|---|---|---|---|---|---|---|---|---|---|---|
| Dec 11 (KV q8_0, no controller) | 1 | 13/31 | 0 | 30/30 | 5,077 | 95.5 | 33.4 | 4,565 | 88.2% | 27.9% |
| state controller (ledger) | 4 | 21/31 | 0 | 29/30 | 14,003 | 96.2 | 37.2 | 5,427 | 88.3% | 76.7% |
| final2 (with F2) | 3 | 20/31 | 0 | 30/30 | 11,835 | 94.7 | 36.8 | 5,440 | 87.5% | 72.6% |
| final3 (final setup) | 4 | 22/31 | 0 | 31/31 | 11,868 | 94.6 | 36.8 | 5,433 | 87.4% | 72.8% |

## 5c. Test tasks across versions, Q4_K_M

| Run | Solved | Turns | Overflows | Calls valid | Reply tokens | Time (min) | Energy (kJ) | Peak mem (MiB) | Cache hit | Time writing |
|---|---|---|---|---|---|---|---|---|---|---|
| Dec 11 (KV q8_0, no controller) | 0 | 11/31 | 0 | 28/29 | 5,571 | 93.0 | 33.3 | 3,111 | 87.4% | 25.6% |
| state controller (ledger) | 3 | 19/31 | 0 | 25/26 | 11,102 | 63.8 | 26.6 | 3,973 | 89.5% | 72.7% |
| final2 (with F2) | 1 | 16/31 | 0 | 25/25 | 10,282 | 63.6 | 26.4 | 3,973 | 88.6% | 69.3% |
| final3 (final setup) | 2 | 18/31 | 0 | 28/28 | 10,511 | 65.6 | 27.2 | 3,973 | 88.7% | 68.7% |

Per-task turns (P = passed, . = failed), Q4_K_M:

| Task | final3 | LoRA v1 | LoRA v2 | final3 Q8_0 |
|---|---|---|---|---|
| multi_turn_long_context_104 | P. | P. | PP | PP |
| multi_turn_long_context_111 | PP.. | PP.. | PP.. | PP.. |
| multi_turn_long_context_116 | PPPPPP | PPPPPP | PPPPPP | PPPPPP |
| multi_turn_long_context_121 | P... | P... | P... | PPPP |
| multi_turn_long_context_127 | PP.. | PP.. | PP.. | PP.. |
| multi_turn_long_context_132 | PP | .. | PP | PP |
| multi_turn_long_context_141 | PP... | PP... | PP... | PP... |
| multi_turn_long_context_146 | PP.. | PP.. | PP.. | PP.. |

## 6. Single-step vs whole session (8 test tasks, Q4_K_M, final setup final3)

| Task | Whole session (turns passed) | Each turn alone (turns passed) |
|---|---|---|
| multi_turn_long_context_104 | 1/2 | 2/2 |
| multi_turn_long_context_111 | 2/4 | 3/4 |
| multi_turn_long_context_116 | 6/6 | 6/6 |
| multi_turn_long_context_121 | 1/4 | 3/4 |
| multi_turn_long_context_127 | 2/4 | 4/4 |
| multi_turn_long_context_132 | 2/2 | 2/2 |
| multi_turn_long_context_141 | 2/5 | 3/5 |
| multi_turn_long_context_146 | 2/4 | 3/4 |

Whole session: 18/31 turns (58%); each turn alone on the correct history: 26/31 (84%).

How to read this: BFCL compares the full state after every turn, so in a whole session a wrong turn leaves the state wrong and every later turn fails as well (one early mistake sinks the rest). The single-step run rebuilds the correct history before each turn, so it measures each turn on its own.

| Turn | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Whole session % | 100 | 75 | 17 | 17 | 50 | 100 |
| Each turn alone % | 100 | 88 | 50 | 100 | 50 | 100 |

## 6b. Single-step vs whole session - Dec 11 run with KV q8_0, no controller

| Task | Whole session (turns passed) | Each turn alone (turns passed) |
|---|---|---|
| multi_turn_long_context_104 | 1/2 | 2/2 |
| multi_turn_long_context_111 | 2/4 | 3/4 |
| multi_turn_long_context_116 | 1/6 | 6/6 |
| multi_turn_long_context_121 | 1/4 | 2/4 |
| multi_turn_long_context_127 | 2/4 | 3/4 |
| multi_turn_long_context_132 | 0/2 | 1/2 |
| multi_turn_long_context_141 | 2/5 | 4/5 |
| multi_turn_long_context_146 | 2/4 | 3/4 |

Whole session: 11/31 turns (35%); each turn alone on the correct history: 24/31 (77%).

How to read this: BFCL compares the full state after every turn, so in a whole session a wrong turn leaves the state wrong and every later turn fails as well (one early mistake sinks the rest). The single-step run rebuilds the correct history before each turn, so it measures each turn on its own.

| Turn | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Whole session % | 88 | 50 | 0 | 0 | 0 | 0 |
| Each turn alone % | 88 | 88 | 50 | 83 | 50 | 100 |

## 7. LoRA fine-tuning (rank 16, 2 epochs, 25 BFCL dev tasks only)

Trained on Colab (L4), merged into the F16 model and quantized to Q4_K_M with the same dev imatrix on the Pi; then the same runs as the final setup. The 8 test tasks and our 5 long tasks were never used for training.

| Adapter | Training targets | Train / held-aside examples | Held-aside loss | Train time |
|---|---|---|---|---|
| v1 | BFCL ground-truth calls + fixed 'Done.' reply, no reasoning | 212 / 18 | 6.330 -> 0.118 | 20 min |
| v2 | the base model's own passed dev turns (lora/make_trace_data.py): its reasoning, calls, replies and notebook-check answers | 328 / 25 | 0.201 -> 0.139 | 26 min |

v1's loss starts high because the targets are not what the model would write; v2's starts low because they are its own outputs, so training mostly reinforces what already works.

Results on the Pi (Q4_K_M, final setup):

| Model | Long: solved | Long: turns | Test: solved | Test: turns | Time long + test (min) | Energy long + test (kJ) | Avg W (long) | Peak MiB | Agent tokens generated (long) | Empty thinking (long) | Empty thinking (test) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base (final3) | 4/5 | 39/40 | 2/8 | 18/31 | 196.1 | 83.6 | 7.21 | 3,975 | 14,004 | 10/37 | 0/31 |
| + LoRA v1 | 1/5 | 36/40 | 1/8 | 16/31 | 87.6 | 40.7 | 7.77 | 3,977 | 1,386 | 37/37 | 31/31 |
| + LoRA v2 | 2/5 | 37/40 | 3/8 | 19/31 | 140.0 | 61.4 | 7.50 | 3,952 | 6,672 | 28/37 | 12/31 |

Empty thinking = steps that start with thinking (first step of each turn) where the model wrote an empty <think></think>. v1 never thinks, so it repeats the maths error of task A and stops after one call. v2 thinks again but skips it more often than base; on turn 7 this broke tasks A (bought 15 shares instead of 6) and E (wrote the call without the tool-call tags). On the test tasks v2 differs from base only on task 104 (one more turn), a task that already varied between base runs.

Colab check before each Pi run (L4 GPU; GPU arithmetic differs, so these are previews, not results):

| Adapter | Base long | Base test | LoRA long | LoRA test |
|---|---|---|---|---|
| v1 (no imatrix on Colab) | 4/5, turns 39/40 | 1/8, turns 14/31 | 1/5, turns 34/40 | 4/8, turns 21/31 |
| v2 (Pi imatrix) | 4/5, turns 33/40 | 2/8, turns 17/31 | 2/5, turns 31/40 | 3/8, turns 19/31 |

