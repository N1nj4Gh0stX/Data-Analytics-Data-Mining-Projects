*******************************************************************
README.txt CSC523 Fall 2024 Assignment 1, six 10-point questions.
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
Q1: DATA 1 in CSC523f24DistributionsSummary.txt(.ref) shows this:

DATA 1 CSC523F24Assn1Student1 CLASSIFIER DummyClassifier TRAIN # 2500 TEST # 250
0 kappa 0.000000 Correct 480 %correct 0.192000
ATTRIBUTES FOR DATA 1['Mean', 'Hmean', 'Median', 'Pstdev', 'Pvariance', 'P25', '
P50', 'P75'] -> Distribution
class labels, Cn for Class, An for Actual, Pn for Predicted
[['C0: uniform'],
['C1: bimodal'],
['C2: revexponential'],
['C3: normal'],
['C4: exponential']]

  P0  P1  P2  P3  P4
   0 520   0   0   0  A0
   0 480   0   0   0  A1
   0 512   0   0   0  A2
   0 501   0   0   0  A3
   0 487   0   0   0  A4

What level is this kappa value in the Landis and Koch scale? See:
https://faculty.kutztown.edu/parson/fall2019/Fall2019Kappa.html

Based on the above confusion matrix, all instances were classifed
as what Distribution?

How does DummyClassifier arrive at this result?
https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html

STUDENT ANSWER:

The kappa value is 0.000000, which falls under the "slight" level of agreement on the
Landis and Koch scale.
All instances were classified as the 'bimodal' distribution.
The DummyClassifier arrived at this result by using the "most_frequent" strategy,
predicting the most frequent class in the dataset, which was 'bimodal'.

*****************************************************************
Q2: What is the purpose of using DummyClassifier?

STUDENT ANSWER: It provides a simple, naive model that helps establish a baseline
performance, detect issues such as class imbalance or overfitting, and ensure that
more complex models are actually learning patterns in the data rather than just
guessing.

*****************************************************************
Q3: In CSC523f24ClassifyAssn1_generator.py, what does this code do:

leftovers = list(filter(lambda atr : not atr in targetAttrNames,
    headerList))    # maintain the original order

Note the Python interpreter doc:

In [1]: help(filter)
Help on class filter in module builtins:

class filter(object)
 |  filter(function or None, iterable) --> filter object
 |
 |  Return an iterator yielding those items of iterable for which function(item)
 |  is true. If function is None, return the items that are true.
...

STUDENT ANSWER: The code filters out attributes that are part of targetAttrNames
from the headerList. It creates a list called leftovers, which contains only the
non-target attributes from headerList.

*****************************************************************
Q4: In CSC523f24ClassifyAssn1_generator.py, what is the purpose
of the classLabels variable in function generate(traceFileName,
    listOfCSVfileNames)?

STUDENT ANSWER: The purpose of classLabels is to store the unique class labels
from the target attribute ('Distribution'). It helps ensure that the classifier 
makes predictions that are consistent with the actual classes in the dataset and 
is used in model evaluation. classLabels is populated in the extractForSklearn() 
function and is accessed globally throughout the script to facilitate classification 
tasks.

*****************************************************************
Q5: Given the fact that CSC523F24Assn1Student.csv contains the same
data rows as CSC523F24Assn1StudentShuffled.csv, why does DecisionTreeEntropy
on the shuffled data (shuffled before partitioning into training and
testing data):

DATA 2 CSC523F24Assn1Student1 CLASSIFIER DecisionTreeEntropy TRAIN # 2500 TEST # 2500 kappa 1.000000 Correct 2500 %correct 1.000000
ATTRIBUTES FOR DATA 2['Mean', 'Hmean', 'Median', 'Pstdev', 'Pvariance', 'P25', 'P50', 'P75'] -> Distribution
class labels, Cn for Class, An for Actual, Pn for Predicted
[['C0: uniform'],
['C1: bimodal'],
['C2: revexponential'],
['C3: normal'],
['C4: exponential']]

  P0  P1  P2  P3  P4
 520   0   0   0   0  A0
   0 480   0   0   0  A1
   0   0 512   0   0  A2
   0   0   0 501   0  A3
   0   0   0   0 487  A4

perform so much better than DecisionTreeEntropy on the unshuffled data?

DATA 8 CSC523F24Assn1Student2 CLASSIFIER DecisionTreeEntropy TRAIN # 2500 TEST # 2500 kappa 0.166667 Correct 500 %correct 0.200000
ATTRIBUTES FOR DATA 8['Mean', 'Hmean', 'Median', 'Pstdev', 'Pvariance', 'P25', 'P50', 'P75'] -> Distribution
class labels, Cn for Class, An for Actual, Pn for Predicted
[['C0: uniform'],
['C1: bimodal'],
['C2: revexponential'],
['C3: normal'],
['C4: exponential']]

   P0   P1   P2   P3   P4
    0    0    0    0    0   A0
    0  500    0    0    0   A1
    0    0    0 1000    0   A2
    0    0    0    0    0   A3
 1000    0    0    0    0   A4

Hint: Look at the sequential ordering of Distribution values in these files:

# THIS IS CSC523F24Assn1Student2's sequence, the unshuffled data:
$ grep -v Distribution CSC523F24Assn1Student.csv | cut -d, -f1 | uniq -c
   1000 uniform
   1000 normal
   1000 bimodal
   1000 exponential
   1000 revexponential

# THIS IS CSC523F24Assn1Student1's sequence, the shuffled data:
$ grep -v Distribution CSC523F24Assn1StudentShuffled.csv | cut -d, -f1 | uniq -c |less
      1 uniform
      1 bimodal
      2 revexponential
      1 normal
      1 exponential
      3 bimodal
      1 normal
      1 bimodal
      1 normal
      1 exponential
(There are 3936 locally grouped Distribution values out of 5000 rows.)

Understanding how function extractForSklearn() partitions training
and testing data in CSC523f24ClassifyAssn1_generator.py helps with
this answer.

STUDENT ANSWER:

In the unshuffled data, the classifier performs poorly because the training set contains
examples of only some classes, while the test set contains examples of different classes 
that the model never saw during training.
In the shuffled data, the training and test sets both contain a representative sample of 
all classes, allowing the DecisionTreeEntropy classifier to learn from all class labels 
and make accurate predictions.

*****************************************************************
Q6: Note the difference in kappa values and confusion matrices for
these two instance-based (a.k.a. "lazy") classifiers:

DATA 26 CSC523F24Assn1Tiny CLASSIFIER KNeighborsClassifier1 TRAIN # 10 TEST # 2500 kappa 1.000000 Correct 2500 %correct 1.000000
ATTRIBUTES FOR DATA 26['Median', 'Pstdev', 'P75'] -> Distribution
class labels, Cn for Class, An for Actual, Pn for Predicted
[['C0: uniform'],
['C1: bimodal'],
['C2: revexponential'],
['C3: normal'],
['C4: exponential']]

  P0  P1  P2  P3  P4
 520   0   0   0   0  A0
   0 480   0   0   0  A1
   0   0 512   0   0  A2
   0   0   0 501   0  A3
   0   0   0   0 487  A4

DATA 27 CSC523F24Assn1Tiny CLASSIFIER KNeighborsClassifier5 TRAIN # 10 TEST # 2500 kappa 0.000000 Correct 480 %correct 0.192000
ATTRIBUTES FOR DATA 27['Median', 'Pstdev', 'P75'] -> Distribution
class labels, Cn for Class, An for Actual, Pn for Predicted
[['C0: uniform'],
['C1: bimodal'],
['C2: revexponential'],
['C3: normal'],
['C4: exponential']]

  P0  P1  P2  P3  P4
   0 520   0   0   0  A0
   0 480   0   0   0  A1
   0 512   0   0   0  A2
   0 501   0   0   0  A3
   0 487   0   0   0  A4

Given these Distribtuion values in CSC523F24Assn1Tiny.csv:

$  cat CSC523F24Assn1Tiny.csv
Distribution,Median,Pstdev,P75
uniform,51.0,29.0,77.0
bimodal,50.0,19.0,68.0
revexponential,95.0,9.0,98.0
revexponential,94.0,10.0,98.0
normal,51.0,13.0,60.0
exponential,7.0,8.0,12.0
bimodal,53.0,18.0,69.0
bimodal,51.0,21.0,70.0
bimodal,53.0,20.0,71.0
normal,57.0,12.0,65.0

Why do you think using 5 nearest neighbors for each test instance
classification performs worse than using only 1 nearest neighbor?
# https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html

STUDENT ANSWER: Using 1-nearest neighbor (K=1) works better because each test instance finds the
closest matching training instance, leading to perfect accuracy.
Using 5-nearest neighbors (K=5) performs worse because, in a small and imbalanced dataset, 
the test instance's 5 nearest neighbors may belong to different classes, leading to 
incorrect predictions.
The small size of the training data (10 instances) makes K=1 a better choice, as it avoids
the risk of majority voting across different classes that happens with K=5.

*****************************************************************
