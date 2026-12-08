# Product requirements: support inbox triage for the bank

One page. Each section follows a letter of TRIAGE (our construction, from the brief). Every rupee figure comes from the bank's cost model, which is invented for teaching.

| Owner | Reviewed by | Version and date | Pull request |
|---|---|---|---|
| Adi (AJ913) | <reviewer> | v1, Tue 8 Dec 2026 (Stage 1, submitted late) | <#n> |

## T: Task. The problem in the client's money

About 40,000 messages reach the inbox each week. If a person reads and routes every one, the bank pays Rs 12 a message, **Rs 12,000 per 1,000 messages, about Rs 4.8 lakh a week**. The keyword router it uses today is cheaper per message but, on our validation split, sends 23.0% of what it auto-routes to the wrong queue and leaves 43 of 119 fraud messages in a non-fraud queue, which puts it at **Rs 63,877 per 1,000** (`results/val/keyword.json`). For every message our system decides one thing: auto-route it to one of seven queues, or hand it to a person (HUMAN), and return a confidence.

**Users and their journey.** The customer writes; the system decides; a triage agent reads HUMAN messages (Rs 12); queue agents work CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT and CASH and re-route anything misplaced (Rs 40); the fraud desk freezes cards within minutes, so a fraud message in any other queue costs an extra Rs 2,000; the operations lead owns the intent-to-queue map and the change requests.

```mermaid
flowchart LR
  A[Customer message arrives] --> B{Empty, non-banking or low confidence?}
  B -- yes --> H[HUMAN: triage agent routes it, Rs 12]
  B -- no --> F{Any fraud signal?}
  F -- yes, sure --> FD[FRAUD queue: fraud desk freezes card]
  F -- yes, unsure --> H
  F -- no --> Q[Top queue: queue agent acts]
  Q --> R{Right queue?}
  R -- no --> M[Agent re-routes by hand, Rs 40; + Rs 2,000 if it was fraud]
  R -- yes --> D[Resolved]
```

## R: Risk. What each wrong call costs

| Wrong call | Who is hurt, and how | Cost in the client's model | Cost the model leaves out |
|---|---|---|---|
| A fraud message routed to a non-fraud queue | Customer: card stays live while money can leave; bank: fraud loss and complaint | Rs 40 + Rs 2,000 | Money actually stolen while the card is live, regulator complaints, trust |
| A misroute between two ordinary queues | Customer waits longer; queue agent loses time | Rs 40 | Slower answer, repeat contacts, a customer who writes again |
| An out-of-scope message auto-routed | A queue agent reads chit-chat | Rs 40 (counted as a misroute) | Little; mostly agent annoyance |
| A clear banking message handed to a person | Triage agent does work the system could have done | Rs 12 | Slightly slower first response |

The asymmetry decides the design: one missed fraud message (Rs 2,040) costs as much as sending 170 messages to a person. A fraud doubt always goes to FRAUD or HUMAN, never to another queue.

## I: Inputs. What we have and what we lack

- **Data:** Banking77 (PolyAI, CC BY 4.0): 10,003 training messages over 77 intents, folded to 7 queues by the bank's map; CLINC150 (CC BY 3.0) for out-of-scope and field sample A. Both downloaded from the original sources and hash-checked by `client/build_data.py` ("matches the client's copy" twice).
- **Biggest weakness for an Indian bank:** the data is UK/EU flavoured. Banking77 train has 0 mentions of UPI, rupee, KYC, Aadhaar, NEFT, IMPS, OTP or any Hinglish word, against 66 of GBP and 43 of "pound" (`results/audit.txt`). There are no out-of-scope messages in training at all.
- **How field sample B tests it:** 40 messages written by people outside the team, in Indian wording (UPI, rupees, KYC, Hinglish), labelled twice. If the system's auto-route share or fraud catch on B falls far below validation, the bank's third claim fails.

## Scope and non-goals

- **In scope:** one queue or HUMAN with a confidence for each English (or light Hinglish) text message; the keyword router, a TF-IDF plus logistic regression baseline and a small PyTorch model, each scored by `client/accept.py`; change requests for the intent map.
- **Not in scope this week:** replying to customers or drafting answers; reading attachments, screenshots or voice notes; full Hindi or other Indian-language scripts; changing the official map (we raise change requests only); live integration with Freshdesk; using the bank's own history (its labels came from the router).

## Success measures linked to the client terms

| Client term | How we measure it | Our target on validation, with margin | Evidence file |
|---|---|---|---|
| Fraud messages auto-routed to a wrong queue (limit 4 of 240, 1.7%) | `client/accept.py score` | 0 of 119 (the scaled limit on our split is 1) | `results/val/<system>.json` |
| Out-of-scope messages auto-routed (limit 10%) | same | at most 5 of 100 | same |
| Misroutes among auto-routed (limit 3%) | same | at most 2.0% | same |
| Messages auto-routed (limit at least 70%) | same | at least 75% | same |
| Cost per 1,000 messages (limit below Rs 12,000) | same | below Rs 10,000 | same |

Validation targets are stricter than the limits because the frozen test and field writing will be harder than a split drawn from the same source we train on, and because the fraud limit on our split rounds down to one message.

## A: Alternatives. Eliminated one at a time, with a number

| Option | What it is | Evidence for | Evidence against | The deciding number | Verdict and date |
|---|---|---|---|---|---|
| Send everything to a person | Today's safe pole | Passes all three safety terms | Auto-routes 0% | Rs 12,000 per 1,000, fails two terms (brief p.7) | Eliminated, 8 Dec |
| Keep the bank's keyword router | Ordered regex rules, first match wins | Cheap, explainable, 73.2% auto-routed | 43 of 119 fraud left in wrong queues; 23.0% misroutes | Rs 63,877 per 1,000 on validation (`results/val/keyword.json`) | Eliminated as the product, kept as the reference, 8 Dec |
| TF-IDF plus logistic regression with a confidence threshold and a fraud rule | Classical baseline, operating point chosen on validation | Strong on short, keyword-rich text; probabilities give a threshold | Cuts confidence on other people's wording: field A auto-routes only 36.7% | Rs 2,729 per 1,000, fraud missed 0 of 119 on validation (`results/val/baseline.json`, DEC-004) | Kept as the ship candidate, 8 Dec |
| Small PyTorch model (mean of embeddings) | Neural model with its own threshold | Can learn wording beyond exact keywords | Needs more care; confidence is model-specific | Stage 3 | Open, decided Wed 9 Dec |

## G: Guardrails. When the system refuses and hands over

1. **Empty or whitespace-only input** goes to HUMAN. Test: `predict.py ""` prints HUMAN.
2. **No real words** (no token in the training vocabulary, for example "asdf qwerty") goes to HUMAN. Test: a nonsense string prints HUMAN.
3. **Not about banking** (top queue probability below the threshold chosen on validation, which holds 100 out-of-scope messages) goes to HUMAN. Test: "Will it rain in Goa this weekend?" prints HUMAN.
4. **Fraud doubt:** if the summed FRAUD probability is above a low fraud threshold but not the top choice with confidence, the message goes to HUMAN, never to another queue. Test: on validation, fraud missed is 0.
5. **Low confidence on any queue** (below the operating-point threshold) goes to HUMAN.

## E: Evidence that would change the decision

- **Kill 1:** any system that leaves more than 1 of 119 validation fraud messages in a non-fraud queue at its chosen threshold is not shipped, whatever its cost.
- **Kill 2:** if the best system cannot reach at least 70% auto-routed with misroutes at or under 3% on validation, we recommend HUMAN-assisted routing rather than auto-routing.
- **Kill 3:** if on field sample B fraud messages are missed or the auto-route share drops more than 15 points below validation, we report the bank's third claim as false and do not recommend go-live without Indian training data.

**Claim we test first:** claim 1, "about one message in five lands in the wrong queue". The number that settles it is the keyword router's misroute share on validation. Answer so far: 23.0% of auto-routed messages and 16.9% of all messages (269 of 1,595) land in a wrong queue, so the claim is roughly right (`results/val/keyword.json`, DEC-003).

## Risks to the project this week

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Stage 1 submitted late | Happened | Gate mark | Stage 1 and Stage 2 both closed on Tue 8 Dec | Adi |
| Fraud term fails because fraud intents overlap CHARGES/CARDS wording | High | Ship blocker | Sum FRAUD probability over its 6 intents; separate fraud threshold | Adi |
| Field sample B gathered too late to label twice | Medium | R6 fails | Writers briefed on Tue 8 Dec; collect by Wed noon | Adi |
| Accidental tuning on the frozen test | Low | Results distrusted | No `accept.py test` before Thu 10 Dec; `results/test_runs.log` checked | Adi |
