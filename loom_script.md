# Freight rate walkthrough

Keep your camera on. Share the repository window and pre-open the PDF, preprocessing.py, outputs/model_comparison.csv, test.py, predict.py and the official chart. Zoom in so the numbers are easy to read.

### 0:00–0:25 · Open the report on page 1

Hi, I’m Vignesh. My goal was to predict what each of 12,000 freight loads would cost. The first thing that stood out was distance. Its correlation with posted rate was 0.91. But look at the different equipment lines here. Even at similar distances, refrigerated loads and dry vans can have different rates.

### 0:25–0:55 · Show preprocessing.py, then page 2

I found 300 missing weights and 292 nonpositive weights in the labeled data. I kept those shipments, flagged the missing weights and filled them using training medians.

I also found 736 new routes in the prediction data. That’s why I included coordinates alongside route names. I added calendar features and ton-miles, and kept the load ID just for matching predictions.

### 0:55–1:25 · Show the split table and model_comparison.csv

Since we’re predicting future rates, I trained on January through August, used September to choose the model and held October back for a final check.

Spotter doesn’t publish the scoring metric, so I chose mean absolute error. It tells me how many dollars I’m off per load on average. CatBoost came first among five models at about 124 dollars.

### 1:25–1:55 · Show page 3, then test.py and page 4

I tried three CatBoost configurations in optimize.py. Switching to absolute loss with 218 trees brought September error down to about 111 dollars.

In test.py, I loaded the frozen model for October. Error rose to about 127 dollars. More importantly, over 81 percent of estimates were low. I’d watch long trips closely because their dollar errors were the largest.

### 1:55–2:35 · Show predict.py, the CSV header and outputs/candidate_december.png

After that test, I refit the same configuration on all 48,000 labeled loads. Here’s where predict.py matches each rate to its load ID and preserves the template order.

Finally, this is the official chart from score.py. The route, equipment, distance and weight stay fixed. Only the date changes. The model predicts a repeating weekly pattern, roughly 815 to 839 dollars.

The scorer accepted all 12,000 predictions and all 31 December dates. Spotter calculates the final accuracy after submission. Thanks for watching.
