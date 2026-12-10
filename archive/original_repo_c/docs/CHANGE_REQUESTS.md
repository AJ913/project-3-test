# Client Wish List — Formal Taxonomy Change Requests (`docs/CHANGE_REQUESTS.md`)

**Governance (`client/README.md`):** All scoring in this repository uses the unmodified `client/intent_to_queue.csv`. Each change request below follows the client's 4-point specification (current intent/queue, proposed queue, 3 real training examples by row ID, and rupee impact under the bank's cost model), backed strictly by Train-only 5-fold OOF confusion counts (`results/val/oof_noise_audit.json`) and our 30-error validation audit (`docs/ERROR_SHEET.csv`).

---

## Summary of Train-Only OOF Cross-Queue Confusion (`n = 8,002`)

- **Total OOF intent disagreements:** `836` (`89.55%` intent accuracy); **`558` (66.7%) stay inside the same queue** (Rs 0 cost), while **`278` (33.3%) cross queues** (`96.53%` queue accuracy).
- **Top 3 cross-queue friction pairs:** `CHARGES <-> TRANSFERS` (33 OOF errors), `CHARGES <-> CARDS` (30 OOF errors), and `FRAUD <-> CHARGES` (23 OOF errors — highest rupee risk due to the Rs 2,000 live-card penalty).

---

## CR-1 [MOVE / MERGE]: Align Currency-Support Intents (`fiat_currency_support` & `supported_cards_and_currencies`)

1. **Current intent & queue:** `fiat_currency_support` (`CHARGES`) vs `supported_cards_and_currencies` (`CARDS`).
2. **Proposed queue:** Move `fiat_currency_support` from `CHARGES` → `CARDS` (or co-locate both currency-support intents in `CHARGES` alongside `exchange_rate` and `exchange_via_app`).
3. **Three training examples (from `data/splits/train.csv`):**
   - `TR2333` (`supported_cards_and_currencies`, `CARDS`): *"Which currencies do you handle?"* (OOF predicted `fiat_currency_support`, `CHARGES`, $p=0.751$).
   - `TR2376` (`supported_cards_and_currencies`, `CARDS`): *"Can I use this app for any currency?"* (OOF predicted `exchange_via_app`, `CHARGES`, $p=0.716$).
   - `TR6100` (`transfer_into_account`, `TRANSFERS`): *"What currencies can I use to top up my account?"* (OOF predicted `supported_cards_and_currencies`, `CARDS`, $p=0.876$).
   - *(Also drives 4 of 30 audited validation misroutes: `V0183`, `V0184`, `V0599`, `V0591`.)*
4. **Rupee impact:** Eliminating `~12` cross-queue confusions per 8,002 messages (~1.5/1,000) saves **~Rs 60/1,000** (~Rs 2,400/week at 40k msgs/wk) in avoidable Rs 40 misroutes and reduces unnecessary `HUMAN` deferrals.

## CR-2 [MOVE]: Co-Locate Card-Payment Execution States (`reverted_card_payment?` & `pending_card_payment` → `CARDS`)

1. **Current intents & queue:** `reverted_card_payment?` (`CHARGES`), `pending_card_payment` (`CHARGES`).
2. **Proposed queue:** `CARDS` (co-located with `declined_card_payment`).
3. **Three training examples (from `data/splits/train.csv`):**
   - `TR5406` (`reverted_card_payment?`, `CHARGES`): *"The card payment didn't work"* (OOF predicted `declined_card_payment`, `CARDS`, $p=0.926$).
   - `TR4191` (`pending_card_payment`, `CHARGES`): *"I tried to make a payment with my card and it was declined. Why is it pending?"* (OOF predicted `declined_card_payment`, `CARDS`, $p=0.797$).
   - `TR5152` (`transaction_charged_twice`, `CHARGES`): *"I need a transaction reversed from my account."* (OOF predicted `cancel_transfer`, `TRANSFERS`, $p=0.735$).
   - *(Validation `docs/ERROR_SHEET.csv` rows `V1359` ["Card payment has be declined."], `V1042`, `V1182`, `V1033`.)*
4. **Rupee impact:** `CHARGES <-> CARDS` accounts for **30 OOF cross-queue confusions** (`~3.75/1,000`), worth **~Rs 150/1,000** (**~Rs 6,000/week**) in direct re-route cost savings and cleaner card-desk ownership.

## CR-3 [SPLIT / ESCALATION RULE]: Separate Suspected-Fraud Unrecognised Charges from Fee Disputes (`extra_charge_on_statement`)

1. **Current intent & queue:** `extra_charge_on_statement` (`CHARGES`).
2. **Proposed queue:** Split into `known_fee_dispute` (`CHARGES`) and `unrecognised_statement_charge` (`FRAUD`), plus enforce Bank Rule 3 so any ticket asking *"Is it fraud?"* maps to `FRAUD`.
3. **Three training examples (from `data/splits/train.csv`):**
   - `TR0507` (`extra_charge_on_statement`, `CHARGES`): *"I see a charge of 1L I do not recognize on my statement"* (OOF predicted `card_payment_not_recognised`, `FRAUD`, $p=0.717$).
   - `TR0517` (`extra_charge_on_statement`, `CHARGES`): *"What is this fee debit on my account?"* (OOF predicted `direct_debit_payment_not_recognised`, `FRAUD`, $p=0.692$).
   - `TR3803` (`direct_debit_payment_not_recognised`, `FRAUD`): *"I need to cancel a transaction on my debit card."* (OOF predicted `cancel_transfer`, `TRANSFERS`, $p=0.860$).
   - *(Validation `docs/ERROR_SHEET.csv` row `V1900`: "...strange transaction... Is it fraud?" labeled `cash_withdrawal_charge`, `CHARGES`.)*
4. **Rupee impact:** Preventing even **1** `FRAUD -> CHARGES` misroute per 1,000 messages saves **Rs 2,040/1,000** (**Rs 81,600/week** at 40k msgs/week) — by far the highest-ROI taxonomy cleanup.

## CR-4 [SPLIT / CLARIFY]: ATM PIN-Block & Withdrawal/Deposit Boundary (`declined_cash_withdrawal`, `pending_cash_withdrawal`)

1. **Current intents & queue:** `declined_cash_withdrawal` (`CASH`, #1 most cross-queue-confused intent: 15 OOF errors) and `pending_cash_withdrawal` (`CASH`, 10 OOF errors).
2. **Proposed queue:** Route PIN-block ATM failures to `pin_blocked` (`CARDS`), audit unrecognised ATM items toward `FRAUD` (5 OOF errors), and keep ATM cash *deposits* strictly in `TOPUPS`.
3. **Three training examples (from `data/splits/train.csv`):**
   - `TR4056` (`declined_cash_withdrawal`, `CASH`): *"i entered my pin in wrong and got it frozen. how many tries do i have"* (OOF predicted `pin_blocked`, `CARDS`, $p=0.769$).
   - `TR0663` (`pending_cash_withdrawal`, `CASH`): *"I am not seeing recent cash withdrawal on my account."* (OOF predicted `cash_withdrawal_not_recognised`, `FRAUD`, $p=0.836$).
   - `TR6640` (`wrong_exchange_rate_for_cash_withdrawal`, `CHARGES`): *"The amount of cash I requested to withdrawal did not match what I received when exchanged"* (OOF predicted `wrong_amount_of_cash_received`, `CASH`, $p=0.900$).
4. **Rupee impact:** Eliminates ~25 OOF cross-queue confusions (`~3.1/1,000`, **~Rs 125/1,000** in misroutes plus lower `HUMAN` deferral on `CASH` tickets).

## CR-5 [POST-PILOT ADDITION]: Indian Payment Rails (`UPI`, `IMPS`, `NEFT`, `Aadhaar KYC`) & Top-Up Fee Boundary

1. **Current gap:** `0 / 10,003` Banking77 training messages mention `UPI`, `IMPS`, `NEFT`, `IFSC`, `RuPay`, `Aadhaar`, `KYC`, `OTP`, or `INR/Rs`; additionally, `top_up_by_bank_transfer_charge` (`CHARGES`) collides with `TOPUPS` (`V0364`, `V0384`).
2. **Proposed change (post-pilot `v2-improved`):** Add Indian sub-intents under `TRANSFERS` (`upi_imps_neft_failed`), `TOPUPS` (`upi_card_topup`), and `ACCOUNT` (`aadhaar_pan_kyc`) once real adjudicated Indian support tickets are available.
3. **Evidence:** `data/splits/split_manifest.json` (`indian_term_counts_in_b77_train`: 0 across all 17 terms) and `docs/ERROR_SHEET.csv` rows `V0364` & `V0384`.
4. **Rupee impact:** Raising Indian-wording automation coverage from ~50% back to ≥ 80% saves **Rs 3,600 / 1,000** (**Rs 1.44 lakh/week**) in `HUMAN` deferrals while maintaining `0%` fraud misses.
