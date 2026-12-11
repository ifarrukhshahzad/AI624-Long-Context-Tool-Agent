# Final review - results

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

| Run | Solved | Turns | Overflows | Calls valid | Reply tokens | Time (min) | Energy (kJ) | Peak mem (MiB) | Cache hit | Time writing |
|---|---|---|---|---|---|---|---|---|---|---|
| Dec 6: Q4 + cache + cap 2048 | 2 | 36/40 | 3 | 46/46 | 11,231 | 219.8 | 87.0 | 3,953 | 90.5% | 67.3% |
| + context management | 1 | 36/40 | 0 | 51/51 | 8,503 | 115.6 | 47.7 | 3,945 | 84.8% | 59.6% |
| + KV q8_0 (final) | 1 | 36/40 | 0 | 52/52 | 10,553 | 256.6 | 89.4 | 3,107 | 85.2% | 20.6% |
| final + LoRA | not run |||||||||| |

### + context management

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | no | 7/8 | no | 10/10 | 5,851 | 2,472 | 3/16 | 30.0 | 12.2 | 3,945 |
| long_B_colleague_request | no | 7/8 | no | 11/11 | 5,828 | 1,603 | 1/19 | 23.4 | 9.7 | 3,945 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 5,428 | 1,159 | 1/16 | 16.8 | 7.1 | 3,945 |
| long_D_bonus_deposit | no | 7/8 | no | 8/8 | 5,566 | 1,991 | 3/15 | 25.3 | 10.4 | 3,945 |
| long_E_cancel_and_notify | no | 7/8 | no | 11/11 | 5,766 | 1,278 | 1/19 | 20.1 | 8.4 | 3,945 |

### + KV q8_0 (final)

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| long_A_budget_recall | no | 7/8 | no | 10/10 | 5,889 | 2,799 | 4/16 | 57.7 | 20.3 | 3,107 |
| long_B_colleague_request | no | 7/8 | no | 11/11 | 5,823 | 1,572 | 1/19 | 49.7 | 17.2 | 3,107 |
| long_C_watchlist_update | yes | 8/8 | no | 11/11 | 5,552 | 2,598 | 4/16 | 47.1 | 16.5 | 3,107 |
| long_D_bonus_deposit | no | 7/8 | no | 7/7 | 5,288 | 1,720 | 2/15 | 41.7 | 14.5 | 3,107 |
| long_E_cancel_and_notify | no | 7/8 | no | 13/13 | 6,183 | 1,864 | 2/21 | 60.4 | 20.9 | 3,107 |

## 5. Accuracy on the 8 held-out BFCL test tasks (final config)

| Run | Solved | Turns | Overflows | Calls valid | Reply tokens | Time (min) | Energy (kJ) | Peak mem (MiB) | Cache hit | Time writing |
|---|---|---|---|---|---|---|---|---|---|---|
| Q8_0 | 1 | 13/31 | 0 | 30/30 | 5,077 | 95.5 | 33.4 | 4,565 | 88.2% | 27.9% |
| Q4_K_M | 0 | 11/31 | 0 | 28/29 | 5,571 | 93.0 | 33.3 | 3,111 | 87.4% | 25.6% |
| Q4_K_M + LoRA | not run |||||||||| |

### Q8_0

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| multi_turn_long_context_104 | no | 1/2 | no | 2/2 | 3,443 | 124 | 0/4 | 3.7 | 1.5 | 4,565 |
| multi_turn_long_context_111 | no | 2/4 | no | 4/4 | 4,084 | 465 | 0/8 | 7.8 | 2.7 | 4,565 |
| multi_turn_long_context_116 | no | 1/6 | no | 5/5 | 4,111 | 383 | 0/11 | 9.4 | 3.3 | 4,565 |
| multi_turn_long_context_121 | no | 1/4 | no | 4/4 | 4,195 | 762 | 1/8 | 15.6 | 5.4 | 4,565 |
| multi_turn_long_context_127 | no | 2/4 | no | 4/4 | 5,690 | 970 | 1/8 | 16.6 | 5.8 | 4,565 |
| multi_turn_long_context_132 | yes | 2/2 | no | 2/2 | 4,975 | 208 | 0/4 | 5.4 | 1.9 | 4,565 |
| multi_turn_long_context_141 | no | 2/5 | no | 5/5 | 4,337 | 1,225 | 2/10 | 20.6 | 7.2 | 4,565 |
| multi_turn_long_context_146 | no | 2/4 | no | 4/4 | 5,640 | 940 | 1/8 | 16.3 | 5.7 | 4,565 |

### Q4_K_M

| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens | Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| multi_turn_long_context_104 | no | 1/2 | no | 3/3 | 5,994 | 610 | 1/4 | 11.4 | 4.3 | 3,111 |
| multi_turn_long_context_111 | no | 2/4 | no | 4/4 | 3,801 | 301 | 0/8 | 2.2 | 0.8 | 3,111 |
| multi_turn_long_context_116 | no | 1/6 | no | 5/5 | 4,117 | 831 | 1/11 | 11.0 | 3.9 | 3,111 |
| multi_turn_long_context_121 | no | 1/4 | no | 4/4 | 4,218 | 784 | 1/8 | 14.6 | 5.2 | 3,111 |
| multi_turn_long_context_127 | no | 2/4 | no | 4/4 | 5,678 | 958 | 1/8 | 15.2 | 5.4 | 3,111 |
| multi_turn_long_context_132 | no | 0/2 | no | 2/2 | 5,219 | 635 | 1/4 | 13.0 | 4.6 | 3,111 |
| multi_turn_long_context_141 | no | 2/5 | no | 4/4 | 4,287 | 776 | 1/9 | 16.6 | 5.9 | 3,111 |
| multi_turn_long_context_146 | no | 2/4 | no | 2/3 | 3,762 | 676 | 1/7 | 9.1 | 3.3 | 3,111 |

## 6. Single-step vs whole session (8 test tasks, Q4_K_M, final config)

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

| Turn | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Whole session % | 88 | 50 | 0 | 0 | 0 | 0 |
| Each turn alone % | 88 | 88 | 50 | 83 | 50 | 100 |

## 7. LoRA

lora_train_log.json from Colab not copied to results/final yet.

