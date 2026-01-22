*******************************************************************
README.txt CSC523 Fall 2024 Assignment 2, ten 5-point questions.
Ideally answer these after "make test" passes so you understand
your code, but since most questions are based on handout reference files,
you could answer those questions before completing coding and "make test".
PLEASE put your answers in the STUDENT ANSWER: sections, adding
lines as needed, in README.txt. I will not accept Word, PDF, or
other non-text document formats or names. When a web URL appears in
a question, part of the answer may be in that page.
If you are not sure, guess. A blank answer is worth 0%.
*******************************************************************
STUDENT NAME:  Arek Gebka
*******************************************************************
Run "make links" to get access to the large reference files in Parson's
account. You can skip this step if "make test" was successful and you
have not yet run "make clean" after that. Questions below refer to these
reference files.
*******************************************************************
Q1: In CSC523f24Assn2Summary.txt.ref examine DATA 1 through DATA 6 results
    corresponding to the results of yield() calls in  PARSON 3
    in CSC523f24RegressAssn2_generator.py. Which models in DATA 1 through
    DATA 6 are ensemble models? In terms of kappa values, did running these
    ensemble models give any benefit over running the most accurate
    non-ensemble model? If so, what is the benefit?
    What was the most accurate non-ensemble model's kappa?

STUDENT ANSWER:

Ensamble models:    Random Forest (DATA 2), Bagging Classifier (DATA 4)
                    and AdaBoost Classifier (DATA 5)

Both Random Forest and Bagging Classifier achieved the same kappa value
of 1 as the Decision Tree. Therefore, for this case, there was no additional 
benefit in terms of kappa values from using these ensemble models compared 
to the most accurate non-ensemble model.

Most Accurate Non-Ensemble Model's Kappa:   1.000000.

*******************************************************************
Q2: In CSC523f24Assn2Summary.txt.ref examine the confusion matrix
for DATA 6:

class labels, Cn for Class, An for Actual, Pn for Predicted
[['C0: fallingsaw'],
['C1: square'],
['C2: sine'],
['C3: triangle'],
['C4: risingsaw'],
['C5: pulse']]

  P0  P1  P2  P3  P4  P5
 467   0   0   0   0   0  A0
   0 424   0   0   0   0  A1
   0   0 445   2   0   0  A2
   0   0  20 441   0   0  A3
   0   0   0   0 442   0  A4
   0   0   0   0   0 459  A5

How many actual instances of what wavetype are being incorrectly 
classified as what wavetype?

STUDENT ANSWER: 2 (Sine as Triangle) + 20 (Triangle as Sine) = 22 instances.

*******************************************************************
Q3: In CSC523f24Assn2Structured.txt.ref compare the decision tree
    structures using all attributes and no depth limit of DATA 1
    to this decision tree structure of DATA 9 with constrained depth
    and the full set of non-target attributes found in DATA 1:

DATA 9 wavetypeAll CLASSIFIER decisionTreeEntropy_maxdepth=3 TRAIN # 2700 TEST # 2700 kappa 0.973769 Correct 2641 %correct 0.978148
16 LINES IN CLASSIFIER TREE, DEPTH = 3
twavetype = 
|--- P100 <= -261.00
|   |--- ampl10 <= 0.06
|   |   |--- ampl10 <= 0.00
|   |   |   |--- class: sine
|   |   |--- ampl10 >  0.00
|   |   |   |--- class: triangle
|   |--- ampl10 >  0.06
|   |   |--- class: fallingsaw
|--- P100 >  -261.00
|   |--- P50 <= 2191.00
|   |   |--- freq11 <= 954.49
|   |   |   |--- class: risingsaw
|   |   |--- freq11 >  954.49
|   |   |   |--- class: pulse
|   |--- P50 >  2191.00
|   |   |--- class: square

Also compare DATA 1's tree to this one with more tightly constrained depth:

DATA 10 wavetypeAll CLASSIFIER decisionTreeEntropy_maxdepth=2 TRAIN # 2700 TEST # 2700 kappa 0.591985 Correct 1780 %correct 0.659259
10 LINES IN CLASSIFIER TREE, DEPTH = 2
twavetype = 
|--- P100 <= -261.00
|   |--- ampl10 <= 0.06
|   |   |--- class: sine
|   |--- ampl10 >  0.06
|   |   |--- class: fallingsaw
|--- P100 >  -261.00
|   |--- P50 <= 2191.00
|   |   |--- class: risingsaw
|   |--- P50 >  2191.00
|   |   |--- class: square

Using kappa as a measure of accuracy, does either (or both) of the DATA 9
and DATA 10 decision trees achieve Minimum Description Length (MDL)?
Explain why or why not each of these 2 trees achieves MDL.
STUDENT 3 comments and code in CSC523f24RegressAssn2_generator.py provide
information about MDL's relationship to decision tree depth.

STUDENT ANSWER:
Only DATA 9 achieves Minimum Description Length (MDL) due to its high kappa 
and reasonable depth.

DATA 9:

The high kappa value (0.973769) indicates that this model is very accurate in its predictions.
The depth of 3 suggests a reasonable complexity that contributes to its predictive power.
Result: DATA 9 achieves MDL because it demonstrates a good balance between depth and accuracy.

DATA 10:

The kappa value of 0.591985 indicates moderate accuracy but is significantly lower than that of DATA 9.
The depth of 2 suggests a simpler model, but its predictive accuracy does not justify this simplicity.
Result: DATA 10 does not achieve MDL due to its low kappa value, indicating that the model does not
perform well enough in terms of accuracy despite being simpler.
*******************************************************************
Q4: The isClassification code in CSC523f24RegressAssn2_generator.py's
    function getKappaCCsMAEsRMSEs(...) was my experiment
    to come up with a classification counterpart for regression's
    correlation coefficient (CC) measure of a linear relationship of
    each non-target attribute to the target attribute, one pair of
    such attributes at a time. The isClassification computes pairwise
    kappa between one non-target attribute column and the target attribute
    using the full set of column values. After experimenting with
    DecisionTreeClassifier and RandomForestClassifier I settled
    on BaggingClassifier, as can be seen by inspecting the code,
    because RandomForestClassifier with 100 trees took a long time
    to compute results that were consistent with the other 2 classifiers;
    and BaggingClassifier runs 10 DecisionTreeClassifiers by default.
    
    Compare the 4 non-target attributes appearing in DATA 9's
    DecisionTreeClassifier structure above with the sorted ranking of
    non-target attribute kappa values in CSC523f24Assn2Trace.txt.ref.

['twavetype',
 (0.949778, 'ampl4'), (0.944444, 'ampl7'), (0.944222, 'ampl9'),
 (0.943778, 'ampl10'), (0.942889, 'ampl6'), (0.942, 'ampl8'),
 (0.941111, 'ampl2'), (0.940667, 'ampl5'), (0.940667, 'ampl11'),
 (0.930444, 'P75'), (0.929556, 'ampl3'), (0.912889, 'rawampl1'),
 (0.912444, 'PSTDEV'), (0.896222, 'ampl12'), (0.865556, 'P25'),
 (0.856889, 'MEAN'), (0.815111, 'ampl13'), (0.792444, 'P50'),
 (0.777333, 'freq32'), (0.772444, 'freq31'), (0.772, 'freq29'),
 (0.769111, 'freq30'), (0.753556, 'freq9'), (0.752667, 'freq28'),
 (0.751556, 'freq11'), (0.742222, 'freq27'), (0.738444, 'freq12'),
 (0.738444, 'freq13'), (0.737778, 'freq25'), (0.736, 'ampl14'),
 (0.735778, 'freq26'), (0.734889, 'freq23'), (0.732444, 'freq24'),
 (0.730444, 'freq22'), (0.727778, 'freq7'), (0.726, 'MEDIAN'),
 (0.723333, 'freq17'), (0.719111, 'freq8'), (0.718667, 'freq21'),
 (0.715111, 'freq18'), (0.711556, 'freq19'), (0.710889, 'freq10'),
 (0.707778, 'freq15'), (0.707556, 'freq16'), (0.706444, 'freq5'),
 (0.698667, 'freq14'), (0.695556, 'freq20'), (0.690444, 'freq6'),
 (0.687556, 'ampl15'), (0.645333, 'ampl16'), (0.634222, 'freq2'),
 (0.621111, 'freq3'), (0.606, 'freq4'), (0.603111, 'ampl17'),
 (0.554222, 'ampl18'), (0.520667, 'ampl19'), (0.495556, 'P100'),
 (0.483111, 'ampl20'), (0.460444, 'ampl21'),

Given the kappa rankings in this 'twavetype' table compared to the
actual non-target attributes appearing in DATA 9's tree with its kappa
value, would you say that my experiment in apply pairwise kappa
in function getKappaCCsMAEsRMSEs(...) was a success or failure in
terms of determining the most important non-target attributes for
predicting target attribute twavetype? Explain your answer.

STUDENT ANSWER: The experiment in applying pairwise kappa in the unction 
can be considered a success in determining the most important non-target 
attributes for predicting the target attribute twavetype, particularly 
due to the strong performance of ampl10 and reasonable contributions 
from P50 and freq11.

*******************************************************************
Q5: Compare the full trees and kappas of these two classifiers:

DATA 11 wavetypeMinAttr CLASSIFIER decisionTreeEntropy_maxdepth=3 TRAIN # 2700 TEST # 2700 kappa 0.973769 Correct 2641 %correct 0.978148
16 LINES IN CLASSIFIER TREE, DEPTH = 3

DATA 12 wavetypeMinAttr CLASSIFIER randomForestClassifier_maxdepth=3 TRAIN # 2700 TEST # 2700 kappa 0.955983 Correct 2601 %correct 0.963333
19 LINES IN REGRESSOR TREE, TREE DEPTH = 3

given this model from CSC523f24RegressAssn2_generator.py
    with lastDtreeDepth == 3.

CLASSIFIERS[1] = (RandomForestClassifier(random_state=223523548,
            n_estimators=10, criterion='entropy', max_depth=lastDtreeDepth),
            'randomForestClassifier_maxdepth=' + str(lastDtreeDepth))

These two models classifying the same data; with decisionTreeEntropy_maxdepth=3
and randomForestClassifier_maxdepth=3, does one achieve greater accuracy in
terms of kappa while the other achieves greater intelligibility
(readability). Explain your answer.

STUDENT ANSWER: 
In terms of accuracy (kappa), DATA 11 (Decision Tree) achieves greater accuracy 
with a kappa of 0.973769 compared to 0.955983 for DATA 12 (Random Forest). 
In terms of intelligibility, the Decision Tree with 16 lines is more readable and easier to 
interpret due to its fewer lines (Random Forest consists of 19 lines) and simpler structure.

*******************************************************************
Q6: From the CPSC 558 handout
    https://faculty.kutztown.edu/parson/fall2024/CSC558F24Assn2Handout.html

THE FOLLOWING UP TO THE TAGGED ATTRIBUTES ARE FROM THE TIME DOMAIN,
WHICH HAS DISCRETE DIGITAL AUDIO SAMPLES 44100 TIMES PER SECOND.
P0                    is the leftmost sample value in this time-domain signal
        reading left-to-right, small for rising waveforms, large for falling.
P25                  is the sample value 25% of the way across the
        waveform going left-to-right.
P50                  is the sample value 50% of the way across the waveform
        going left-to-right.
P75 is the sample value 75% of the way across the waveform
        going left-to-right.
P100 is the rightmost sample value in this signal reading left-to-right.

reversals           the number of times an increasing time-domain wave's
                         samples reverses to decreasing or vice versa, i.e.,
                         direction reversals.
MIN, MAX, MEAN, PSTDEV (population standard deviation) and MEDIAN (value in
the middle) are those statistical measures for one cycle of the waveform.
Unlike Assignment 1, P50 is not the same as MEDIAN. In the current assignment,
P50 is the signal sample 50% of the way across the waveform going left-to-right
in one waveform cycle, whereas MEDIAN looks at all individual discrete level
samples in one waveform and picks the one in the center of these sample values.

The above are measures on the time-domain sample levels that I added into
the waveform data extraction only on my third pass over this assignment.
Considering these correlation coefficients for numeric gain from
CSC523f24Assn2Trace.txt.ref:

['tgain',   # (CC, MAE, RMSE, attrname) in each row:
 (1.0, 20669.108063, 21843.120738, 'MAX'),
 (-1.0, 20671.047678, 21845.177454, 'MIN'),
 (0.865301, 13436.981757, 14434.482858, 'PSTDEV'),
 (0.698804, 8308.492991, 9247.910381, 'rawampl1'),
 (-0.274421, 20670.722937, 21844.833585, 'P0'),
 (0.132234, 13331.43843, 16376.721621, 'P50'),
 (-0.06875, 17172.4062, 19207.685079, 'P100'),
 (0.062455, 13002.197974, 15462.071309, 'P75'),
 (-0.033571, 2605.377255, 6065.980409, 'freq14'),
 (-0.027227, 2708.295028, 6213.641229, 'freq12'),

Does it appear that adding these time-domain data extraction attributes
to the frequency-domain attributes of ampl1, freq1 through ampl32, freq32,
rawampl1 and rawfreq1, should be useful for determining signal gain,
roughly "volume" of the signal.

STUDENT ANSWER:
Adding the time-domain attributes (MAX, MIN, PSTDEV, P0, P50, P75, P100) 
to the existing frequency-domain attributes (ampl1, freq1 through ampl32, 
freq32, rawampl1, and rawfreq1) should be useful for determining signal gain. 
The strong correlations, especially with MAX ( CC = 1.0) and PSTDEV (CC = 0.865301), 
suggest that these attributes provide valuable information regarding the amplitude 
characteristics of the waveform, which is closely related to the perceived volume of 
the signal.

*******************************************************************
Q7: Do these 3 LinearRegression results confirm or disagree with
your answer of Q6, in terms of correlation coefficient (CC)?

DATA 21 gain0attr REGRESSOR linearRegression TRAIN # 2700 TEST # 2700 CC 1.000000 RMSQE 0.000008 MABSE 0.000007 AMN 0.25 PMN 0.25 AMX 1.00 PMX 1.00 AVG 0.63 PVG 0.63 AMD 0.64 PMD 0.64 ASD 0.22 PSD 0.22
linear formula length = 1
tgain = 
    0.000030518796 * MAX
    + 0.000010068805

DATA 22 gain0attrNorm REGRESSOR linearRegression TRAIN # 2700 TEST # 2700 CC 1.000000 RMSQE 0.000008 MABSE 0.000007 AMN 0.25 PMN 0.25 AMX 1.00 PMX 1.00 AVG 0.63 PVG 0.63 AMD 0.64 PMD 0.64 ASD 0.22 PSD 0.22
linear formula length = 1
tgain = 
    0.750029825289 * MAX
    + 0.249989582083

DATA 23 gain1attrNorm REGRESSOR linearRegression TRAIN # 2700 TEST # 2700 CC 1.000000 RMSQE 0.000009 MABSE 0.000008 AMN 0.25 PMN 0.25 AMX 1.00 PMX 1.00 AVG 0.63 PVG 0.63 AMD 0.64 PMD 0.64 ASD 0.22 PSD 0.22
linear formula length = 1
tgain = 
    -0.749971660313 * MIN
    + 0.999985488850

STUDENT ANSWER: The perfect correlation coefficients of 1.000000 for 
all three linear regression models indicate that the relationships 
previously established holds true, and the time-domain attributes 
effectively model the gain of the signal.

*******************************************************************
Q8: Tagged attribute tgain is the gain level scaling applied to a
signal as its final step in the range [0.25, 1.0]. Think of it like
turning the volume knob to its min of 0.25 or max of 1.0. Considering
that 0.25 is the lowest possible tgain value and 1.0 the highest,
discuss the error measures Mean Absolute Error (MABSE) and Root Mean
Squared Error (RMSQE) in the above DATA 21 through DATA 23 results.
Are these error measures good or bad? Also note the Actual and Predicted
minimum (MN) and maximum (MX) values for tgain in AMN, PMN, AMX, and PMX.
(The VG, MD, and SD are average (mean), median, and population standard
deviation for tgain.)

STUDENT ANSWER: The MABSE and RMSQE values are extremely low across all 
datasets, indicating that the models have excellent predictive accuracy. 
Given that tgain ranges from 0.25 to 1.0, the errors are negligible 
relative to the scale of the target variable.

*******************************************************************
Q9: In CSC523f24Assn2Structured.txt.ref compare the regression tree
    structures using all attributes and no depth limit of DATA 25
    with a CC of 0.994586 to the regression tree structure complexities
    and CC values of DATA 26 through DATA 40. Which of these regression
    trees attains Minimum Description Length (MDL) compared to
    DATA 25 in terms of model intelligibility with no more than a
    10% decrease in CC from DATA 25?

DATA 25 freqAllDataNorm REGRESSOR decisionTreeRegressor TRAIN # 2700 TEST # 2700 CC 0.994586 RMSQE 54.302811 MABSE 19.506111 AMN 200.00 PMN 200.00 AMX 2000.00 PMX 1999.00 AVG 1094.41 PVG 1093.75 AMD 1090.00 PMD 1091.00 ASD 521.60 PSD 522.00
6727 LINES IN REGRESSOR TREE, TREE DEPTH = 23

STUDENT ANSWER: The regression trees for DATA 26 through DATA 33 
demonstrate good performance in terms of accuracy (CC) while maintaining 
intelligibility as measured by tree complexity (lines and depth). 
All these trees meet the MDL criteria, showing that they are efficient 
models with a reasonable trade-off between complexity and predictive power.

*******************************************************************
Q10: How does the linearRegression model of DATA 24 in
CSC523f24Assn2Structured.txt.ref compare as a MDL model candidate
to your answer for Q9? Explain.

STUDENT ANSWER: DATA 24 can be considered a valid candidate for 
Minimum Description Length (MDL) due to its simplicity and acceptable 
predictive power, despite a slightly lower CC than DATA 25. 
However, it does not achieve the same predictive accuracy as some of 
the more complex models (e.g., DATA 26), which manage to combine high 
CC with complexity. In practical terms, DATA 24 offers a balance between 
intelligibility and predictive ability, making it useful in situations 
where understanding the model's decisions is crucial.

*******************************************************************
