*******************************************************************
README_558_Assn2.txt CSC558 Fall 2024 Assignment 2.
Each of Q1 through Q15 is worth 6.66% of the assignment.
Please answer all questions, even if you need to guess one.
It creates the opportunity for partial credit. A lack
of an answer = 0% for that one.
*******************************************************************
STUDENT NAME:           Arek Gebka
PREFERRED PRONOUNS:     -
*******************************************************************
Q1: In the Weka Select attributes tab, Choose CorrelationAttributeEval and
    click "Yes" if there is a pop-up. Start this correlation coefficent
    calculator and copy&paste all Ranked attributes with a CC
    (correlation coefficient) that is greater than 0.30 as displayed by Weka.
    Make sure to include the following header line.

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Attribute Evaluator (supervised, Class (nominal): 78 twavetype):
    Correlation Ranking Filter
Ranked attributes:
0.4021    71 P100
 0.3628    11 ampl6
 0.3538    15 ampl8
 0.3509    68 P25
 0.3501    13 ampl7
 0.35      17 ampl9
 0.3499    19 ampl10
 0.3487     9 ampl5
 0.3471    69 P50
 0.3456    70 P75
 0.3326    21 ampl11
 0.3064     7 ampl4
 0.3031    67 P0
 0.3016    23 ampl12

*******************************************************************
Q2: In the Classify tab run tree -> J48 with its default configuration
    parameters (a.k.a. hyperparameters) against the full dataset
    (78 attributes) and paste the following Weka output including
    the full decision tree. Do NOT paste Weka output that is not outlined
    here. What is the Landis and Koch rating for this kappa value?
    See https://faculty.kutztown.edu/parson/fall2019/Fall2019Kappa.html
    Inspect the confusion matrix. Instances of what class(es) per row
    were classified incorrectly as what (column attribute name)?

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Landis & Koch for kappa = 0.9998 = 'almost perfect'

Correct Class (row)     Classified As (column)      count on non-diagonal
fallingsaw (f)           risingsaw (e)               1

J48 pruned tree
------------------

P100 <= -1339
|   P0 <= -8192
|   |   ampl10 <= 0.003449: sine (780.0)
|   |   ampl10 > 0.003449
|   |   |   freq5 <= 3.998437
|   |   |   |   freq6 <= 6.997009
|   |   |   |   |   ampl12 <= 0.01163: sine (120.0)
|   |   |   |   |   ampl12 > 0.01163: triangle (8.0)
|   |   |   |   freq6 > 6.997009: triangle (57.0)
|   |   |   freq5 > 3.998437: triangle (835.0)
|   P0 > -8192: fallingsaw (900.0)
P100 > -1339
|   rawfreq1 <= 1: pulse (900.0)
|   rawfreq1 > 1
|   |   freq4 <= 3.998504: risingsaw (900.0)
|   |   freq4 > 3.998504: square (900.0)

Number of Leaves  : 	9

Size of the tree : 	17

=== Stratified cross-validation ===

Correctly Classified Instances        5399               99.9815 %
Incorrectly Classified Instances         1                0.0185 %
Kappa statistic                          0.9998
Mean absolute error                      0.0001
Root mean squared error                  0.0079
Relative absolute error                  0.0222 %
Root relative squared error              2.1082 %
Total Number of Instances             5400     

=== Confusion Matrix ===

   a   b   c   d   e   f   <-- classified as
 900   0   0   0   0   0 |   a = triangle
   0 900   0   0   0   0 |   b = sine
   0   0 900   0   0   0 |   c = square
   0   0   0 900   0   0 |   d = pulse
   0   0   0   0 900   0 |   e = risingsaw
   0   0   0   0   1 899 |   f = fallingsaw

*******************************************************************
Q3: Run the Preprocess unsupervised -> attribute filter RemoveUseless to get
    rid of the constant-valued attributes ampl1 and freq1, because
    constant-valued attributes do not distinguish between distinct values
    of a target attribute. Next, remove all attributes except the ones
    identified with a CC > 0.30 in Q1, making sure to keep twavetype along
    with these non-target attributes. Double check your removal to ensure that
    you have kept all of Q1's attributes and twavetype. Be careful that the
    character "l" (ELL) looks a lot like the digit "1" (ONE).
    You can UNDO if there are some missing or extras and try again.
    Save this dataset as CSC558Assn2Wavetype.arff.gz using the arff.gz
    file format. Run J48 as in Q2 and paste the same Weka output outlined below.
    What is the Landis and Koch rating for this kappa value?
    Did the kappa value decrease by more than 10%? (Related to Q4 re MDL).
    Inspect the confusion matrix. Instances of what class(es) per row
    were classified incorrectly as what (column attribute name)?

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Landis & Koch for kappa = 0.9991 = 'almost perfect'

Previous kappa value: 0.9998
Current kappa value: 0.9991
Decrease: 0.9998 - 0.9991 = 0.0007, which is not a decrease of more than 10%.

Correct Class (row)     Classified As (column)      count on non-diagonal
sine (b)                triangle (a)                3
fallingsaw (f)          risingsaw (e)               1

J48 pruned tree
------------------

P100 <= -1339
|   P0 <= -8192
|   |   ampl10 <= 0.003449: sine (780.0)
|   |   ampl10 > 0.003449
|   |   |   ampl5 <= 0.064144
|   |   |   |   ampl11 <= 0.004241
|   |   |   |   |   ampl6 <= 0.014666: triangle (201.0)
|   |   |   |   |   ampl6 > 0.014666: sine (63.0)
|   |   |   |   ampl11 > 0.004241: triangle (664.0)
|   |   |   ampl5 > 0.064144
|   |   |   |   ampl4 <= 0.262477: sine (57.0)
|   |   |   |   ampl4 > 0.262477: triangle (35.0)
|   P0 > -8192: fallingsaw (900.0)
P100 > -1339
|   P50 <= 2134
|   |   P75 <= -3175: pulse (900.0)
|   |   P75 > -3175: risingsaw (900.0)
|   P50 > 2134: square (900.0)

Number of Leaves  : 	10

Size of the tree : 	19

Correctly Classified Instances        5396               99.9259 %
Incorrectly Classified Instances         4                0.0741 %
Kappa statistic                          0.9991
Mean absolute error                      0.0002
Root mean squared error                  0.0157
Relative absolute error                  0.0889 %
Root relative squared error              4.2164 %
Total Number of Instances             5400 

=== Confusion Matrix ===

   a   b   c   d   e   f   <-- classified as
 900   0   0   0   0   0 |   a = triangle
   3 897   0   0   0   0 |   b = sine
   0   0 900   0   0   0 |   c = square
   0   0   0 900   0   0 |   d = pulse
   0   0   0   0 900   0 |   e = risingsaw
   0   0   1   0   0 899 |   f = fallingsaw

*******************************************************************
Q4: Is the depth of the decision tree of Q3 DEEPER, SHALLOWER, or SAME
    as the decision tree of Q2? Determine depth by counting the highest
    number of "|" characters in a single row of the display tree
    and ADD 1 for the attribute that sits at the left column at the top
    of the tree. It has no "|".
    The goal for Minimum Description Length in a decision tree is to
    create a simpler tree that is easier to read, LESS depth in this
    case, without degrading the accuracy measure by more than 10%
    (kappa in this case). Does the decision tree of Q3 improve that
    of Q2 in terms of tree depth and readability? Justify your answer.

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Although Q3 only decreases by a negligible amount compared to Q2, the 
increase in depth indicates that it is not an improvement in terms 
of tree depth and readability

Q2 Depth: 6 
= 5(from the longest branch under P0 <= -8192) + 1 (for the top attribute)

Q3
Depth: 7 
= 6(from the longest branch under P0 <= -8192) + 1 (for the top attribute)

The decision tree of Q3 is DEEPER than that of Q2 by 1 level.

In terms of change in kappa value we know that the decrease of 0.0007 
was not more than 10%. 

*******************************************************************
Q5: Begin removing attributes listed in your output for Q1, one at a time,
    starting with the remaining attribute with the LEAST CC to twavetype
    as indicated by Select attributes -> CorrelationAttributeEval.
    After each removal run J48 and inspect the decision tree. Stop when the
    tree either becomes more SHALLOW (fewer "|" characters on the deepest line)
    or DEEPER (more "|" characters in the deepest row of the displayed
    decision tree). How deep is the tree? Is it more or less intelligible
    (readable) than the preceding decision trees before this last attribute
    was removed? What attribute was the final one removed?
    What non-target attributes remain? Copy and paste the following Weka output.

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Final Attribute removed: ampl12

Depth of the tree: 6 (menaing its more shallow then 7)

Remaining Non-Target Attributes: P100, ampl6, ampl8, P25, ampl7, ampl9, 
ampl10, ampl5, P50, P75, ampl11, ampl4, P0

Kappa value didn't change, with a depth of 6, the tree is simpler and 
potentially easier to read.

Instances:    5400
Attributes:   14
              ampl4
              ampl5
              ampl6
              ampl7
              ampl8
              ampl9
              ampl10
              ampl11
              P0
              P25
              P50
              P75
              P100
              twavetype
Test mode:    10-fold cross-validation

J48 pruned tree
------------------

P100 <= -1339
|   P0 <= -8192
|   |   ampl10 <= 0.003449: sine (780.0)
|   |   ampl10 > 0.003449
|   |   |   ampl5 <= 0.064144
|   |   |   |   ampl11 <= 0.004241
|   |   |   |   |   ampl6 <= 0.014666: triangle (201.0)
|   |   |   |   |   ampl6 > 0.014666: sine (63.0)
|   |   |   |   ampl11 > 0.004241: triangle (664.0)
|   |   |   ampl5 > 0.064144
|   |   |   |   ampl4 <= 0.262477: sine (57.0)
|   |   |   |   ampl4 > 0.262477: triangle (35.0)
|   P0 > -8192: fallingsaw (900.0)
P100 > -1339
|   P50 <= 2134
|   |   P75 <= -3175: pulse (900.0)
|   |   P75 > -3175: risingsaw (900.0)
|   P50 > 2134: square (900.0)

Number of Leaves  : 	10

Size of the tree : 	19

Correctly Classified Instances        5396               99.9259 %
Incorrectly Classified Instances         4                0.0741 %
Kappa statistic                          0.9991
Mean absolute error                      0.0002
Root mean squared error                  0.0157
Relative absolute error                  0.0889 %
Root relative squared error              4.2164 %
Total Number of Instances             5400 

=== Confusion Matrix ===

   a   b   c   d   e   f   <-- classified as
 900   0   0   0   0   0 |   a = triangle
   3 897   0   0   0   0 |   b = sine
   0   0 900   0   0   0 |   c = square
   0   0   0 900   0   0 |   d = pulse
   0   0   0   0 900   0 |   e = risingsaw
   0   0   1   0   0 899 |   f = fallingsaw

*******************************************************************
Q6: Load CSC558Assn2Wavetype.arff.gz back into Weka, run J48, and verify
    to yourself that its kappa value matches that of Q3. Next run the
    following classifiers and record their kappa values here.
    Which ones, if any, improve the kappa value over J48 in Q3?
    How does the intelligibility (readability) of these kappa-improving
    models compare with J48's decision tree?

    Examine the RandomForest hyperparameters. How many trees does it run?
    (Use More to see definitions for the RandomForest hyperparameters.)

    Examine the RandomCommittee hyperparameters.
    What base classifier does it run?

STUDENT ANSWER, Answer specific questions before pasting Weka output::

RandomForest runs 100 RandomTrees.
RandomCommittee runs RandomTree.

RandomTree increases complexity (35) and decreases readability compared
to J48.
RandomForest, RandomCommittee, Bagging, and AdaBoostM1 (RandomTree Classfier)
generally sacrifice interpretability for improved accuracy, making them more 
complex, thus harder to understand and trace decision-making processes.
IBK doesn't use trees therefore we cant compare it with the other models.

Weka outputs:
J48 of Q3, kappa = 0.9991

tree -> RandomTree      kappa = 0.9996
tree -> RandomForest    kappa = 1
meta -> RandomCommittee kappa = 1 
meta -> Bagging         kappa = 1
meta -> AdaBoostM1 with default hyperparameters  kappa = 0.2
meta -> AdaBoostM1 with base learner (classifier) of RandomTree, kappa = 1
lazy -> IBk with a default K nearest neighbors (KNN) of 1,  kappa = 1

*******************************************************************
Q7: Load handout CSC223f24FRQDassn2.arff.gz into Weka and remove
    all tagged attributes except tduplication, leaving 78 attributes.
    Run filter unsupervised -> attribute -> NumericToNominal on tduplication's
    attribute index only. Check to ensure all other attributes remain
    numeric except for tduplication, which now consists of 3 discrete nominal
    bins. Save this dataset as CSC558Assn2Dupl.arff.gz. We are running
    NumericToNominal because tduplication's values are discrete values,
    not continuous floating-point values.
    In the Weka Select attributes tab, Choose CorrelationAttributeEval and
    click "Yes" if there is a pop-up. Start this correlation coefficent
    calculator and copy&paste the top 4 Ranked attributes as displayed by Weka.
    Make sure to include the following header line.

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Attribute Evaluator (supervised, Class (nominal): 78 tduplication):
	Correlation Ranking Filter
Ranked attributes:
 0.55749    77 reversals
 0.45452     3 ampl2
 0.45439     5 ampl3
 0.3361      7 ampl4

*******************************************************************
Q8: Remove all attributes except target nominal target attribute 
    tduplication and the top 4 non-target attributes of Q7. Report
    the kappa for the following classifiers with their default hyperparameters.
    Show the J48 and RandomTree decision trees in your answer.
    How does the reversal attribute appear to correlate with the 
    tduplication in the trees, in other words, as reversal increases,
    does tduplication tend to increase or decrease? Note that both reversal
    and tduplication have integer values; decision tree decisions showing
    a test with a .5 boundary is just separating adjacent integer values.
    Inspect Figures 1 through 18 may help thinking about this answer.

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Parson Answer:
Lower reversal attribute values correlate with lower tduplication values.

J48:                kappa = 0.9992
RandomTree:         kappa = 1

J48 pruned tree
------------------

reversals <= 1
|   ampl3 <= 0.217321: 1 (900.0)
|   ampl3 > 0.217321
|   |   ampl4 <= 0.233546: 2 (300.0)
|   |   ampl4 > 0.233546: 1 (900.0)
reversals > 1
|   reversals <= 3
|   |   ampl4 <= 0.262703
|   |   |   ampl4 <= 0.241155
|   |   |   |   ampl4 <= 0.153108: 2 (443.0)
|   |   |   |   ampl4 > 0.153108
|   |   |   |   |   ampl2 <= 0.674609: 2 (163.0)
|   |   |   |   |   ampl2 > 0.674609: 3 (24.0)
|   |   |   ampl4 > 0.241155
|   |   |   |   ampl2 <= 0.700804: 2 (65.0)
|   |   |   |   ampl2 > 0.700804: 3 (79.0)
|   |   ampl4 > 0.262703: 2 (672.0)
|   reversals > 3
|   |   ampl4 <= 0.116083: 2 (157.0)
|   |   ampl4 > 0.116083: 3 (1697.0)

Number of Leaves  : 	11

Size of the tree : 	21

RandomTree
==========

reversals < 1.5
|   ampl2 < 0.41 : 1 (900/0)
|   ampl2 >= 0.41
|   |   ampl4 < 0.23 : 2 (300/0)
|   |   ampl4 >= 0.23 : 1 (900/0)
reversals >= 1.5
|   reversals < 3.5
|   |   ampl2 < 0.92
|   |   |   ampl2 < 0.7 : 2 (539/0)
|   |   |   ampl2 >= 0.7
|   |   |   |   ampl4 < 0.15 : 2 (153/0)
|   |   |   |   ampl4 >= 0.15 : 3 (103/0)
|   |   ampl2 >= 0.92 : 2 (651/0)
|   reversals >= 3.5
|   |   ampl4 < 0.14 : 2 (157/0)
|   |   ampl4 >= 0.14 : 3 (1697/0)

Size of the tree : 17

*******************************************************************
Q9: Load handout CSC223f24FRQDassn2.arff.gz into Weka and remove
    all tagged attributes except tgain, which is the amount of amplification
    (overall amplitude) of the time-domain signal on a scale of [0.25, 1.0]
    as scaled by the signal generator code, leaving 78 attributes.
    Run regressor functions -> SimpleLinearRegression and record these
    results including the one-term linear formula. What non-target attribute
    does SimpleLinearRegression select as the most important for target
    attribute tgain? What does the multiplier coefficient in the linear
    formula APPEAR TO BE?

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Linear regression on MAX

0 * MAX + 0

Predicting 0 if attribute value is missing.

Correlation coefficient                  1     
Mean absolute error                      0     
Root mean squared error                  0     
Relative absolute error                  0.0037 %
Root relative squared error              0.0039 %
Total Number of Instances             5400      

*******************************************************************
Q10: In the Preprocess tab, inspect values ranges for ampl1, freq1,
     ampl2, freq2, and some of the other attributes. What do you notice
     about ampl1 and freq1 value ranges that is different from the others?
     Now run filter unsupervised -> attribute -> Normalize, which, for
     each attribute except the target attribute, applies the formula
     ((attributeValue - minValue) / (maxValue - minValue)), where
     minValue and maxValue are the minimum and maximum values respectively
     in that attribute column. This form of nomalization computes each
     non-target attribute value as the fraction of its distance from
     minValue to maxValue. The purpose to put all non-target attributes on
     a single [0.0, 1.0] scale so we can compare their importance.
     Again run regressor functions -> SimpleLinearRegression and record these
     results including the one-term linear formula. What has changed
     about the linear formula? What has changed about the Correlation
     coefficient, Mean absolute error, and Root mean squared error metrics
     compared to Q9? 

     Note that I added this non-target attribute extraction
     to the wave data after my first or second try on this project, to
     point out the effectiveness of analysis-based preparation of the data.
     I will discuss this when I go over the solution.

STUDENT ANSWER, Answer specific questions before pasting Weka output::

ampl1 and freq1 are normalized to a scale of [0.0, 1.0] across all instances
The new formula indicates a linear relationship between MAX and tgain, 
suggesting that as MAX increases, tgain also increases proportionally. 
Specifically, for every unit increase in MAX, tgain is expected to increase 
by 0.75 units. Nothing has changed about the Correlation coefficient,
Mean absolute error, and Root mean squared error metrics compared to Q9.


Linear regression on MAX

0.75 * MAX + 0.25

Predicting 0 if attribute value is missing.


Time taken to build model: 0 seconds

=== Cross-validation ===
=== Summary ===

Correlation coefficient                  1     
Mean absolute error                      0     
Root mean squared error                  0     
Relative absolute error                  0.0037 %
Root relative squared error              0.0039 %
Total Number of Instances             5400     

*******************************************************************
Q11: At this point all non-target attribute values are in the range
     [0.0, 1.0] except ampl1, freq1, which are in the constant range
     [0.0, 0.0]. What additional information would you need  to keep
     track of in order to get an individual non-target attribute value
     back to its original value.

STUDENT ANSWER:

1) We would need to retain the original minimum (minValue) 
and maximum (maxValue) values of each attribute before normalization. 
This allows us to use the normalization formula in reverse to recover 
the original values.

2) It would be helpful to maintain a record (like a data dictionary)
that lists each attribute along with its corresponding original min 
and max values. This makes it easier to reference when you need to 
revert values.

3) Documenting the specific method used for normalization is also important. 
While the common method is the min-max normalization shown above, knowing 
the exact procedure ensures clarity in how to reverse it.

4) For attributes like ampl1 and freq1, which are constant
(i.e., all values are the same, such as [0.0, 0.0]), you would also need to 
record that they do not have a meaningful range. Thus, if any attribute has 
a constant range, the normalized value will also be constant (e.g., 0.0), 
and this might affect how you interpret their significance in the analysis.

*******************************************************************
Q12: In the Weka Select attributes tab, Choose CorrelationAttributeEval and
     click "Yes" if there is a pop-up. Start this correlation coefficent
     calculator and copy&paste the top 4 attributes RANKED BY THEIR
     ABSOLUTE VALUES as displayed by Weka. The top 4 will include positive
     and negative CCs. Rank them by their magnitude (absolute value).
     Make sure to include the following header line.

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Attribute Evaluator (supervised, Class (numeric): 78 tgain):
    Correlation Ranking Filter
Ranked attributes:
 1           73 MAX
 0.865301    75 PSTDEV
 0.698804    65 rawampl1
-1           72 MIN

*******************************************************************
Q13: Remove the non-target attribute identified by SimpleLinearRegression in
     Q9 and Q10. Run SimpleLinearRegression and paste the Weka output
     similar to Q10. What has changed about the simple linear formula?
     Why? How does the correlation coefficient of Q10 compare with Q13's?

STUDENT ANSWER, Answer specific questions before pasting Weka output::

The new linear formula indicates a negative relationship between MIN and
tgain. As MIN increases, tgain is expected to decrease, starting from 1 
when MIN is at its lowest.
The correlation coefficient remains at 1 for both Q10 and Q13, indicating 
perfect accuracy in predictions. 

Linear regression on MIN

-0.75 * MIN + 1

Predicting 0 if attribute value is missing.

Correlation coefficient                  1     
Mean absolute error                      0     
Root mean squared error                  0     
Relative absolute error                  0.0041 %
Root relative squared error              0.0041 %
Total Number of Instances             5400      

*******************************************************************
Q14: Load handout CSC223f24FRQDassn2.arff.gz into Weka and remove
    all tagged attributes except tfreq, which is the actual frequency
    of the fundamental signal in the wave fore being normalized to 1.0
    as attribute freq1, leaving 78 attributes. Run filter
    unsupervised -> attribute -> Normalize as before. Run regressors
    SimpleLinearRegression, functions -> LinearRegression, and
    trees -> M5P and record the following CC and error measures.
    What are the "Number of Rules" for M5P?

STUDENT ANSWER, Answer specific questions before pasting Weka output::

M5P Number of Rules : 84
Correlation coefficient                  0.9979
Mean absolute error                     21.0654
Root mean squared error                 34.2024
Relative absolute error                  4.6602 %
Root relative squared error              6.5362 %
Total Number of Instances             5400

SimpleLinearRegression
Correlation coefficient                  0.5933
Mean absolute error                    351.3133
Root mean squared error                421.1134
Relative absolute error                 77.7192 %
Root relative squared error             80.4765 %
Total Number of Instances             5400  

LinearRegression
Correlation coefficient                  0.9179
Mean absolute error                    164.4387
Root mean squared error                207.5914
Relative absolute error                 36.3779 %
Root relative squared error             39.6716 %
Total Number of Instances             5400

*******************************************************************
Q15: Go into M5P's configuration panel and increase the minNumInstances
     from the default 4 to 2500, forcing more instances into each leaf in
     the decision tree, making the tree more shallow. Run M5P and copy
     and paste the entire tree including the linear formulas at the leaves,
     the CC, and the error measures. 
     What are the "Number of Rules"? Has the M5P model becoome more
     intelligible (readable) without losing more than 10% of its accuracy,
     compared to the M5P model of Q14? A < 10% reduction in model
     accuracy is my rough threshold for a Minimum Description Length (MDL)
     model. Explain your answer.  

STUDENT ANSWER, Answer specific questions before pasting Weka output::

Previous Correlation Coefficient (Q14): 0.9979
Current Correlation Coefficient (Q15): 0.9091
The decrease in correlation coefficient reflects a loss of accuracy. 
The new model's correlation coefficient is approximately a 9% reduction 
from the previous model. Thus, the M5P model has successfully become 
more intelligible without sacrificing more than 10% of its accuracy.


M5 pruned model tree:
(using smoothed linear models)

ampl21 <= 0 : 
|   ampl15 <= 0 : LM1 (1541/37.458%)
|   ampl15 >  0 : LM2 (1289/28.884%)
ampl21 >  0 : 
|   ampl32 <= 0 : LM3 (1101/22.863%)
|   ampl32 >  0 : LM4 (1469/27.307%)

LM num: 1
tfreq = 
	-8.5272 * ampl15 
	- 3.5947 * ampl21 
	- 3.6906 * ampl32 
	+ 1729.0865

LM num: 2
tfreq = 
	-9.9895 * ampl15 
	- 3.5947 * ampl21 
	- 3.6906 * ampl32 
	+ 1282.3244

LM num: 3
tfreq = 
	-1.057 * ampl15 
	- 3.9563 * ampl21 
	- 11.3079 * ampl32 
	+ 884.2165

LM num: 4
tfreq = 
	-1.057 * ampl15 
	- 3.9563 * ampl21 
	- 9.511 * ampl32 
	+ 450.5333

Number of Rules : 4

Correlation coefficient                  0.9091
Mean absolute error                    176.234 
Root mean squared error                217.991 
Relative absolute error                 38.9873 %
Root relative squared error             41.659  %
Total Number of Instances             5400      

*******************************************************************