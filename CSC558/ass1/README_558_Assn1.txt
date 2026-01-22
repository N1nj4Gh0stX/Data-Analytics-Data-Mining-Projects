*******************************************************************
README_558_Assn1.txt CSC558 Fall 2024 Assignment 1.
Each of Q1 through Q15 is worth 6.66% of the assignment.
Please answer all questions, even if you need to guess one.
It creates the opportunity for partial credit. A lack
of an answer = 0% for that one. Also, the penalty for missing
or incorrect files for Q15 is scaled by severity.
*******************************************************************
STUDENT NAME:     Arek Gebka      
PREFERRED PRONOUNS:     
*******************************************************************
Q1: Which attributes did RemoveUseless remove? Why did it remove them?

STUDENT ANSWER: It removed Count, Max and Min attributes.
The filter identified these attributes as not contributing meaningful
variance to the dataset, by having a constant value across all instances
showing or no variability, which is why they were removed. 
This helps in reducing the dimensionality of the data and focusing 
on more informative attributes for classification.

*******************************************************************
Q2: In Weka's Classify tab run classifier rules -> ZeroR and paste ONLY
these output fields into your README file, substituting actual values
for the N and N.n placeholders. You must use control-C to copy Weka output
after sweeping the output to copy.

STUDENT ANSWER:

Correctly Classified Instances        1000               20      %
Incorrectly Classified Instances      4000               80      %
Kappa statistic                          0     
Mean absolute error                      0.32  
Root mean squared error                  0.4   
Relative absolute error                100      %
Root relative squared error            100      %
Total Number of Instances             5000         

=== Confusion Matrix ===

   a   b   c   d   e   <-- classified as
 1000   0   0   0   0 |   a = uniform
 1000   0   0   0   0 |   b = normal
 1000   0   0   0   0 |   c = bimodal
 1000   0   0   0   0 |   d = exponential
 1000   0   0   0   0 |   e = revexponential

*******************************************************************
Q3: What are the "Correctly Classified Instances" as a percentage and
the Kappa value? What accounts for this Kappa value in terms of how ZeroR
works for classification?
(Help: Clicking "More" on the ZeroR command line may help.)

STUDENT ANSWER:
Correctly Classified Instances: 20%
Kappa value: 0
This Kappa value of 0 reflects the fact that ZeroR does not perform any real 
classification; it only predicts the most common class, leading to a level 
of performance equivalent to random guessing when evaluated across all classes.

*******************************************************************
Q4: In Weka's Classify tab run classifier rules -> OneR and paste ONLY
these output fields into your README file, substituting actual values
for the N and N.n placeholders. In what "Landis and Koch" category
does this Kappa value fit? 
https://faculty.kutztown.edu/parson/fall2019/Fall2019Kappa.html

STUDENT ANSWER:

Landis and Koch category:

P75:
	< 35.5	-> exponential
	< 64.5	-> normal
	< 74.5	-> bimodal
	< 87.0	-> uniform
	>= 87.0	-> revexponential
(4935/5000 instances correct)

Correctly Classified Instances        4934               98.68   %
Incorrectly Classified Instances        66                1.32   %
Kappa statistic                          0.9835
Mean absolute error                      0.0053
Root mean squared error                  0.0727
Relative absolute error                  1.65   %
Root relative squared error             18.1659 %
Total Number of Instances             5000      

=== Confusion Matrix ===

   a   b   c   d   e   <-- classified as
 1000   0   0   0   0 |   a = uniform
   0 965  35   0   0 |   b = normal
   1  30 969   0   0 |   c = bimodal
   0   0   0 1000   0 |   d = exponential
   0   0   0   0 1000 |   e = revexponential
   
>In what "Landis and Koch" category does this Kappa value fit?
A: Almost perfect.

*******************************************************************
Q5: In Weka's Classify tab run classifier trees -> J48 and paste ONLY
these output fields into your README file, substituting actual values
for the N and N.n placeholders. In what "Landis and Koch" category
does this Kappa value fit? 
https://faculty.kutztown.edu/parson/fall2019/Fall2019Kappa.html

STUDENT ANSWER:

Landis and Koch category:

J48 pruned tree
------------------

Pstdev <= 15
|   Median <= 10: exponential (1000.0)
|   Median > 10
|   |   P75 <= 77: normal (1000.0)
|   |   P75 > 77: revexponential (1000.0)
Pstdev > 15
|   Pstdev <= 21: bimodal (1000.0)
|   Pstdev > 21: uniform (1000.0)

Number of Leaves  : 	5

Size of the tree : 	9

Correctly Classified Instances        5000              100      %
Incorrectly Classified Instances         0                0      %
Kappa statistic                          1     
Mean absolute error                      0     
Root mean squared error                  0     
Relative absolute error                  0      %
Root relative squared error              0      %
Total Number of Instances             5000    

=== Confusion Matrix ===

   a   b   c   d   e   <-- classified as
 1000   0   0   0   0 |   a = uniform
   0 1000   0   0   0 |   b = normal
   0   0 1000   0   0 |   c = bimodal
   0   0   0 1000   0 |   d = exponential
   0   0   0   0 1000 |   e = revexponential
   
>In what "Landis and Koch" category does this Kappa value fit?
A: Almost perfect.

*******************************************************************
Q6: In Weka's Classify tab run classifier trees -> J48 on this MinAttrs
dataset and paste ONLY these output fields into your README file,
substituting actual values for the N and N.n placeholders. In what
"Landis and Koch" category does this Kappa value fit?

STUDENT ANSWER:

Landis and Koch category:

J48 pruned tree
------------------

Pstdev <= 15
|   Median <= 10: exponential (1000.0)
|   Median > 10
|   |   P75 <= 77: normal (1000.0)
|   |   P75 > 77: revexponential (1000.0)
Pstdev > 15
|   Pstdev <= 21: bimodal (1000.0)
|   Pstdev > 21: uniform (1000.0)

Number of Leaves  : 	5

Size of the tree : 	9

Correctly Classified Instances        5000              100      %
Incorrectly Classified Instances         0                0      %
Kappa statistic                          1     
Mean absolute error                      0     
Root mean squared error                  0     
Relative absolute error                  0      %
Root relative squared error              0      %
Total Number of Instances             5000    

=== Confusion Matrix ===

   a   b   c   d   e   <-- classified as
 1000   0   0   0   0 |   a = uniform
   0 1000   0   0   0 |   b = normal
   0   0 1000   0   0 |   c = bimodal
   0   0   0 1000   0 |   d = exponential
   0   0   0   0 1000 |   e = revexponential
   
>In what "Landis and Koch" category does this Kappa value fit?
A: Almost perfect.

*******************************************************************
Q7: In Weka's Classify tab run classifier trees -> J48 on handouttest.arff.gz,
having trained on handouttrain.arff.gz, and paste ONLY the output fields that
you pasted for Q6 into your README file, substituting actual values
for the N and N.n placeholders. In what "Landis and Koch" category does this
Kappa value fit? Consider the distribution of Distribution values you inspected
in STEPS 7 and 8 and the J48 decision tree and the Confusion Matrix of Q7,
where only the counts on the diagonal represent correctly classified target
values. Why did Q7 lead to the Kappa value you recorded here in terms of
training versus testing data and possible over-fitting of the J48 model to
the training data?

STUDENT ANSWER:

J48 pruned tree
------------------

Pstdev <= 15: normal (1000.0)
Pstdev > 15
|   Pstdev <= 21: bimodal (500.0)
|   Pstdev > 21: uniform (1000.0)

Number of Leaves  : 	3

Size of the tree : 	5

Correctly Classified Instances         500               20      %
Incorrectly Classified Instances      2000               80      %
Kappa statistic                          0.1667
Mean absolute error                      0.32  
Root mean squared error                  0.5657
Relative absolute error                 83.3611 %
Root relative squared error            111.8592 %
Total Number of Instances             2500 

=== Confusion Matrix ===

   a   b   c   d   e   <-- classified as
   0   0   0   0   0 |   a = uniform
   0   0   0   0   0 |   b = normal
   0   0 500   0   0 |   c = bimodal
   0 1000   0   0   0 |   d = exponential
   0 1000   0   0   0 |   e = revexponential

Kappa = 0.1667
Landis and Koch category: slight
Remainder of answer:
This low Kappa value is due to overfitting of the J48 model to the training data, 
leading to poor generalization to the test data. The differences in class 
distribution between the training and test datasets further exacerbated 
the model's poor performance.

*******************************************************************
Q8: In Weka's Classify tab run classifier trees -> J48 on randomtest.arff.gz,
having trained on randomtrain.arff.gz, and paste ONLY the output fields that
you pasted for Q6 and Q7 into your README file, substituting actual values
for the N and N.n placeholders. In what "Landis and Koch" category does this
Kappa value fit? Consider the distribution of Distribution values you inspected
in STEP 10 and the J48 decision tree and the Confusion Matrix of Q8,
where only the counts on the diagonal represent correctly classified target
values. Why did Q8 lead to the Kappa value you recorded here in terms of
training versus testing data as compared with the Kappa value of Q7?

STUDENT ANSWER:

J48 pruned tree
------------------

Pstdev <= 15
|   Median <= 10: exponential (502.0)
|   Median > 10
|   |   P75 <= 77: normal (556.0)
|   |   P75 > 77: revexponential (476.0)
Pstdev > 15
|   Pstdev <= 21: bimodal (469.0)
|   Pstdev > 21: uniform (497.0)

Number of Leaves  : 	5

Size of the tree : 	9

Correctly Classified Instances        2500              100      %
Incorrectly Classified Instances         0                0      %
Kappa statistic                          1     
Mean absolute error                      0     
Root mean squared error                  0     
Relative absolute error                  0      %
Root relative squared error              0      %
Total Number of Instances             2500  

=== Confusion Matrix ===

   a   b   c   d   e   <-- classified as
 503   0   0   0   0 |   a = uniform
   0 444   0   0   0 |   b = normal
   0   0 531   0   0 |   c = bimodal
   0   0   0 498   0 |   d = exponential
   0   0   0   0 524 |   e = revexponential

Kappa = 1
Landis and Koch category: almost perfect
Remainder of answer:
The perfect Kappa value in Q8 is due to the similarity in the distribution
of the training and test sets after randomization, leading to better 
generalization by the J48 model compared to the overfitting observed in Q7.

*******************************************************************
Q9: In Weka's Classify tab run classifier trees -> J48 on randomtest.arff.gz,
having trained on tinytrain.arff.gz, and paste ONLY the output fields that
you pasted for Q6 and Q7 and Q8 into your README file, substituting actual
values for the N and N.n placeholders. In what "Landis and Koch" category
does this Kappa value fit? Consider the distribution of Distribution values
you inspected in STEP 13 and the J48 decision tree and the Confusion Matrix
of Q9, where only the counts on the diagonal represent correctly classified
target values. Why do you think Q9 leads to the Kappa value you recorded here
in terms of training versus testing data as compared with the Kappa value of Q8?

STUDENT ANSWER:


J48 pruned tree
------------------

Pstdev <= 14
|   Median <= 56
|   |   Median <= 10: exponential (125.0)
|   |   Median > 10: normal (129.0)
|   Median > 56: revexponential (126.0)
Pstdev > 14
|   Pstdev <= 21: bimodal (121.0)
|   Pstdev > 21: uniform (124.0)

Number of Leaves  : 	5

Size of the tree : 	9

=== Summary ===

Correctly Classified Instances        2488               99.52   %
Incorrectly Classified Instances        12                0.48   %
Kappa statistic                          0.994 
Mean absolute error                      0.0019
Root mean squared error                  0.0438
Relative absolute error                  0.5998 %
Root relative squared error             10.951  %
Total Number of Instances             2500   

=== Confusion Matrix ===

   a   b   c   d   e   <-- classified as
 503   0   0   0   0 |   a = uniform
   0 432   4   0   8 |   b = normal
   0   0 531   0   0 |   c = bimodal
   0   0   0 498   0 |   d = exponential
   0   0   0   0 524 |   e = revexponential

Kappa = 0.994
Landis and Koch category: "almost perfect"
Remainder of answer:

Despite the drastic reduction in training data, the model in Q9 still performed
exceptionally well due to the simplicity of the decision tree
and the representativeness of the small training set, though it did not achieve
the absolute perfection seen in Q8.

*******************************************************************
Q10: In Weka's Classify tab run instance-based classifier lazy -> IBk on
randomtest.arff.gz, having trained on tinytrain.arff.gz, and paste ONLY the
output fields that you pasted for Q9 (there is no tree) into your README file,
substituting actual values for the N and N.n placeholders. In what
"Landis and Koch" category does this Kappa value fit? Why do you think Q10
leads to the Kappa value you recorded here in terms of training versus testing
data as compared with the Kappa value of Q9?

STUDENT ANSWER:

=== Summary ===

Correctly Classified Instances        2500              100      %
Incorrectly Classified Instances         0                0      %
Kappa statistic                          1     
Mean absolute error                      0.0006
Root mean squared error                  0.0013
Relative absolute error                  0.2012 %
Root relative squared error              0.3152 %
Total Number of Instances             2500    

=== Confusion Matrix ===

   a   b   c   d   e   <-- classified as
 503   0   0   0   0 |   a = uniform
   0 444   0   0   0 |   b = normal
   0   0 531   0   0 |   c = bimodal
   0   0   0 498   0 |   d = exponential
   0   0   0   0 524 |   e = revexponential

Kappa = 1
Landis and Koch category: almost perfect
Remainder of answer:

The perfect Kappa value in Q10, as opposed to the slightly lower Kappa in Q9,
is due to the nature of the IBk classifier, which directly compares test instances
to training instances. This instance-based approach worked exceptionally well,
even with a very small training set, leading to perfect classification on the
test data.

*******************************************************************
Q11: In Weka's Classify tab run instance-based classifier lazy -> KStar on
randomtest.arff.gz, having trained on tinytrain.arff.gz, and paste ONLY the
output fields that you pasted for Q10 (there is no tree) into your README file,
substituting actual values for the N and N.n placeholders. Where IBk of Q10
uses K-nearest-neighbors (KNN) linear distance comparisons between each
test instance and individual training instances (K=1 nearest neightbor
by default), KStar uses a non-linear, entropy (distinguishability) distance
metric. In what "Landis and Koch" category does this Kappa value fit?
Inspect misclassified instance counts the Confusion Matrix, i.e., the
ones that are NOT on the diagonal. For each misclassified count, complete
the table showing PREDICTED (column), ACTUAL (row), and the misclassified
COUNT.

STUDENT ANSWER:

=== Summary ===

Correctly Classified Instances        2500              100      %
Incorrectly Classified Instances         0                0      %
Kappa statistic                          1     
Mean absolute error                      0.003 
Root mean squared error                  0.0103
Relative absolute error                  0.9428 %
Root relative squared error              2.5861 %
Total Number of Instances             2500     

=== Confusion Matrix ===

   a   b   c   d   e   <-- classified as
 503   0   0   0   0 |   a = uniform
   0 444   0   0   0 |   b = normal
   0   0 531   0   0 |   c = bimodal
   0   0   0 498   0 |   d = exponential
   0   0   0   0 524 |   e = revexponential
   
Kappa = 1
Landis and Koch category: almost perfect
PREDICTED (column)          ACTUAL (row)            COUNT
0							0						0

*******************************************************************
Q12: Inspect the J48 decision tree of your answer for Q5, Q6, or Q8.
(The trees should be identical). Look at Figure 10 in the handout.
What values of target attribute Distribution are unambiguously correlated
with Pstdev without referring to any other non-target attributes?

STUDENT ANSWER: 
Bimodal distribution is unambiguously correlated with Pstdev between 15 and 21.

*******************************************************************
Q13: Look at Figure 11 in the handout. What values of target attribute
Distribution are unambiguously correlated with Median without referring
to any other non-target attributes? Does your answer agree with those
Distributions as graphed in their subset of Figures 3 to 7?
(Note that Figures 3 to 7 correspond to only the first in the arff file
of 1000 instances for that Distribution class. It is an example, while
the scatter plots show all instances.)
Justify your answer.

STUDENT ANSWER:

Revexponential and Exponential distributions have unambiguous correlations
with Median values of 97 and 6, respectively. Normal, Bimodal, and Uniform 
distributions all have a median around 51.5 and cannot be distinguished 
by Median alone. This is the same case with Figures 3 to 7, where the examples 
provided align with the clustering observed in the scatter plot, 
thus supporting the conclusion that Revexponential and Exponential are 
unambiguously distinguishable by the Median attribute.

*******************************************************************
Q14: Look at Figure 12 in the handout. What values of target attribute
Distribution are AMBIGUOUSLY correlated with P75, i.e., these
Distribution values correlate with overlapping values of P75.
Does your answer agree with those Distributions as graphed in their subset
of Figures 3 to 7? (Note that Figures 3 to 7 correspond to only the first
in the arff file of 1000 instances for that Distribution class.
It is an example, while the scatter plots show all instances.)
Justify your answer.

STUDENT ANSWER:
The scatter plot in Figure 12 shows that Normal and Bimodal distributions
are ambiguous because they share overlapping P75 values. This observation 
aligns with the graphical representations in Figures 3 to 7, where the examples 
provided for Normal and Bimodal distributions show similar ranges of P75 values.

*******************************************************************
Q15: Includes these 7 files along with README_558_Assn1.txt when you
turn in your assignment. If at all possible, please create them in a
single directory (folder) and turn in a standard .zip file of that
folder to D2L. I can deal with turning in all individual files, but
grading goes a lot faster if you turn in a .zip file of the folder.
You can leave CSC558F24Assn1Handout.arff.gz in there if you want.

    CSC558F24Assn1Student.arff.gz
    CSC558F24Assn1MinAttrs.arff.gz
    handouttest.arff.gz
    handouttrain.arff.gz
    randomtest.arff.gz
    randomtrain.arff.gz
    tinytrain.arff.gz
*******************************************************************