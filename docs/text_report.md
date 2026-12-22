# Text report (Part C)

## 1. Text cleaning
`clean_text` lowercases, removes web addresses, mentions, order references and hashtags with regular expressions (order references first, so '#ORD...' does not leave a stray word), removes punctuation and digits, and splits into words. `preprocess` also removes stop words (scikit-learn's English list) and applies Porter stemming.

Output of the check on all 900 tickets and five original tickets next to their cleaned form (docs/outputs/clean_text_output.txt):

```
tickets: 900 | tickets failing the cleaning check: 0
empty after preprocess: 0

ORIGINAL : incomplete order delivered, the raita is absent https://help.example.com/t/6474
CLEANED  : incomplete order delivered the raita is absent
PREPROC. : incomplet order deliv raita absent

ORIGINAL : kyc verification is stuck and I cannot continue @support #worstservice
CLEANED  : kyc verification is stuck and i cannot continue
PREPROC. : kyc verif stuck continu

ORIGINAL : how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456
CLEANED  : how many more days will the refund take to reflect also why is my dinner so delayed please help
PREPROC. : day refund reflect dinner delay help

ORIGINAL : GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT
CLEANED  : got paneer instead of chicken wrong item delivered this is urgent
PREPROC. : got paneer instead chicken wrong item deliv urgent

ORIGINAL : I was promised a refund but nothing has come back to my account, very disappointed!!!
CLEANED  : i was promised a refund but nothing has come back to my account very disappointed
PREPROC. : promis refund come account disappoint
```

### Stemming versus lemmatization

Three words from this corpus where the two techniques differ:

| Word | Porter stem (chosen) | WordNet lemma |
|---|---|---|
| application | applic | application |
| arrive | arriv | arrive |
| arrived | arriv | arrived |

I chose **Porter stemming**. For routing, only matching word families matters (delayed, delays and delay must all count as the same signal), and stems do that without part-of-speech tags and very quickly. The stems are not always real words, but a classifier never needs to read them, whereas lemmatization often leaves inflected forms apart.

## 2. Bag of Words, TF-IDF, class balance and tfidf_manual

Output of docs/outputs/text_features_output.txt: class balance (150 tickets per category), the two matrices, and the step-by-step TF-IDF arithmetic. `tfidf_manual` follows the stated formulas (TF = count / total terms, IDF = natural log of total documents / documents containing the term); the value it returns is printed under the arithmetic.

```
== Class balance ==
category
refund_status            150
wrong_or_missing_item    150
payment_failure          150
late_delivery            150
app_or_account           150
food_quality             150

== Stemming (Porter) vs lemmatization (WordNet) ==
distinct words: 179 | words where the two differ: 81
  application    stem=applic       lemma=application
  arrive         stem=arriv        lemma=arrive
  arrived        stem=arriv        lemma=arrived
  arrives        stem=arriv        lemma=arrives
  asked          stem=ask          lemma=asked
  awful          stem=aw           lemma=awful
  balance        stem=balanc       lemma=balance
  cancellation   stem=cancel       lemma=cancellation
  cancelled      stem=cancel       lemma=cancelled
  change         stem=chang        lemma=change
  charged        stem=charg        lemma=charged
  circling       stem=circl        lemma=circling
  coffee         stem=coffe        lemma=coffee
  confirmed      stem=confirm      lemma=confirmed
  continue       stem=continu      lemma=continue

== Bag of Words and TF-IDF ==
BoW: vocabulary=170, shape=(900, 170), zero cells=96.13%
TF-IDF: vocabulary=170, shape=(900, 170), zero cells=96.13%

== tfidf_manual worked example ==
ticket id: T0545 | original: I was promised a refund but nothing has come back to my account, very disappointed!!!
tokens: ['promis', 'refund', 'come', 'account', 'disappoint']
TF = 1 / 5 = 0.200000
IDF = ln(900 / 129) = 1.942582
TF*IDF = 0.200000 * 1.942582 = 0.388516
tfidf_manual returns: 0.388516
top 5 terms: [('come', 0.716704), ('promis', 0.562682), ('account', 0.522548), ('disappoint', 0.507943), ('refund', 0.388516)]
```

## 3. Classifier 1: TF-IDF + logistic regression

80/20 split stratified on category, random_state=42; the TF-IDF vectoriser is part of the pipeline and fitted on training tickets only. Test macro-F1 = **0.95**. Saved as models/ticket_tfidf_v1.pkl.

```
train: 720 test: 180
test class counts: {'app_or_account': 30, 'late_delivery': 30, 'payment_failure': 30, 'refund_status': 30, 'food_quality': 30, 'wrong_or_missing_item': 30}
                       precision    recall  f1-score   support

       app_or_account     0.9032    0.9333    0.9180        30
         food_quality     1.0000    0.9333    0.9655        30
        late_delivery     0.9355    0.9667    0.9508        30
      payment_failure     0.9375    1.0000    0.9677        30
        refund_status     1.0000    0.9000    0.9474        30
wrong_or_missing_item     0.9355    0.9667    0.9508        30

             accuracy                         0.9500       180
            macro avg     0.9519    0.9500    0.9500       180
         weighted avg     0.9519    0.9500    0.9500       180

Macro-F1: 0.95

Confusion matrix (rows = true, columns = predicted):

| true \ pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item | row total |
|---|---|---|---|---|---|---|---|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 | 30 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 | 30 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 | 30 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 | 30 |

Saved models/ticket_tfidf_v1.pkl and data/processed/ticket_preds_tfidf.csv
```

## 4. Classifier 2: MiniLM embeddings + PyTorch network

Lightly cleaned (not stemmed) tickets are encoded with all-MiniLM-L6-v2 (384 columns, asserted in code). Network: Linear(384,128), ReLU, Dropout(0.3), Linear(128,6); nn.CrossEntropyLoss on raw logits; AdamW, learning rate 0.01; 200 epochs with the five-step loop (zero_grad, forward, loss, backward, step). Regularization: dropout (stops hidden units co-adapting) and weight decay 1e-4 (keeps weights small). Evaluation uses model.eval() and torch.no_grad(). Test macro-F1 = **0.9779**. Weights saved as models/ticket_mlp_v1.pt.

```
embedding matrix shapes: (720, 384) (180, 384)

Optimiser AdamW, lr=0.01, weight_decay=0.0001, dropout=0.3, epochs=200

| Epoch | Training loss |
|---|---|
| 10 | 0.4352 |
| 20 | 0.1051 |
| 30 | 0.0450 |
| 40 | 0.0265 |
| 50 | 0.0143 |
| 60 | 0.0104 |
| 70 | 0.0056 |
| 80 | 0.0049 |
| 90 | 0.0050 |
| 100 | 0.0050 |
| 110 | 0.0041 |
| 120 | 0.0040 |
| 130 | 0.0027 |
| 140 | 0.0037 |
| 150 | 0.0028 |
| 160 | 0.0011 |
| 170 | 0.0018 |
| 180 | 0.0017 |
| 190 | 0.0014 |
| 200 | 0.0010 |

Train accuracy: 1.0000 | Test accuracy: 0.9778

                       precision    recall  f1-score   support

       app_or_account     0.9355    0.9667    0.9508        30
         food_quality     1.0000    0.9667    0.9831        30
        late_delivery     1.0000    0.9667    0.9831        30
      payment_failure     0.9677    1.0000    0.9836        30
        refund_status     0.9667    0.9667    0.9667        30
wrong_or_missing_item     1.0000    1.0000    1.0000        30

             accuracy                         0.9778       180
            macro avg     0.9783    0.9778    0.9779       180
         weighted avg     0.9783    0.9778    0.9779       180

Macro-F1: 0.9779

Confusion matrix (rows = true, columns = predicted):

| true \ pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item | row total |
|---|---|---|---|---|---|---|---|
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 | 30 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 | 30 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| refund_status | 1 | 0 | 0 | 0 | 29 | 0 | 30 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 | 30 |

Saved models/ticket_mlp_v1.pt, models/ticket_labels.json, data/processed/ticket_preds_mlp.csv
```

Overfitting: training loss falls from 0.4352 at epoch 10 to 0.0050 at epoch 100 and 0.0010 at epoch 200, and training accuracy is 1.0000 against 0.9778 on the test set. The network has essentially memorised the training tickets, but the small train-test gap shows the overfitting is mild, thanks to dropout, weight decay and the strong signal in the embeddings.

## 5. Comparison and error analysis

| Class | TF-IDF + LR F1 | MiniLM + MLP F1 |
|---|---|---|
| app_or_account | 0.9180 | 0.9508 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 0.9831 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9474 | 0.9667 |
| wrong_or_missing_item | 0.9508 | 1.0000 |
| **macro-F1** | 0.9500 | 0.9779 |

Wrong test predictions (the better classifier's errors first, then the other classifier's):

| Ticket | Text | True | Predicted | Made by | Likely cause |
|---|---|---|---|---|---|
| T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | MiniLM + MLP | The refund complaint is the main issue, but the second clause packs strong app vocabulary (app, crashes, cart, open) and outweighs it. |
| T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | MiniLM + MLP | The food complaint (cold, stale) is followed by a clause about a promised refund; refund words (refund, account, come back) dominate and 'urgent!!!' adds no signal. |
| T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | MiniLM + MLP | The late-delivery clause is outweighed by the promo-code and blank-screen clause; 'tracker is stuck' also sounds like an app fault, so the two categories overlap in vocabulary. |
| T0756 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | MiniLM + MLP | The real issue is updating the address in the application, but the second clause (wallet payment failed, money gone) is full of payment words. |
| T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | TF-IDF + LR | A cancellation refund complaint plus a second complaint about a wrong item and a forgotten side; TF-IDF counts words, and the item clause has the more distinctive ones. |
| T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | TF-IDF + LR | Words like transaction, balance and bank appear in both refund and payment tickets, so the vocabularies overlap and the second clause tipped it. |

**Choice for routing (Parts E and F): MiniLM + MLP**, because its test macro-F1 (0.9779) is higher than TF-IDF + logistic regression (0.95) and it makes fewer errors; it understands meaning ('late' and 'delayed') rather than only matching words. `classify_ticket(text)` in src/text.py returns (category, confidence) with this model.
Both classifiers fail mostly on tickets with a second complaint, which no single-label router can resolve; Part E handles this by using the order ID and tools, and by showing the confidence.
