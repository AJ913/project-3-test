# Field sample B: collection

Started Tue 8 Dec 2026 by Adi. Target: 40 messages from people outside the team (`data/field_b.csv`, ids B01 to B40). Never used for training.

## Message to send to writers (WhatsApp or email)

> Hi! For a college project I need short messages people would send to their bank's support team. Could you write 3 or 4, each about a different real kind of problem (card, UPI, transfer, refund, KYC, ATM, a payment you didn't make, anything)? Write it exactly as you would really type it, Hinglish is welcome. Please make up any names, numbers or amounts, don't use your real ones. Thanks!

## Tracker

| Writer (initials only) | Asked on | Messages received | Added as ids |
|---|---|---|---|
| | | | |

## Rules

- Remove names, phone numbers, account or card numbers and any other personal detail before a message enters the file.
- Label every message twice, independently, against `client/queues.md` (label_1, label_2); labels are one of the seven queues or OUT_OF_SCOPE. A message reporting possible fraud is FRAUD whatever else it asks.
- Settle disagreements by the bank's rule 3 (the queue that must act first) and write the rule in the README.
- Run `python client/accept.py agree --file data/field_b.csv`, then re-run `python src/data.py` and the leak check.
