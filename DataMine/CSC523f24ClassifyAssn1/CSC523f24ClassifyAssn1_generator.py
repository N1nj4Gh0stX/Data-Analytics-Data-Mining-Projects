# * /************************************************************/
# * Author:             Dale E. Parson and STUDENT NAME
# * Creation Date:      August 16, 2024
# * Due Date:           ???
# * Course:             CSC523 Advanced Scripting for Data Science
# * Professor Name:     Dr. Dale E. Parson
# * STUDENT Name:       
# * Assignment:         Introductory classification problem
# * Filename:           CSC523f24ClassifyAssn1_generator.py
# * Purpose:            Introduce students to classification in sklearn
# * See: CSC523 spec file TBD.
# * See: https://faculty.kutztown.edu/parson/fall2024/CSC558F24Assn1Handout.html
# * /************************************************************/
# STUDENT 1 (1%): Complete the above comment block. Fill in the blanks.

import sys
import sys
import os
import csv
import re
import copy
import subprocess
import gzip
from datetime import datetime   # needed for datetime.now() timing
from math import log, sqrt
# from copy import deepcopy, copy
from pprint import pformat, pprint
from statistics import mean
from arfflib_3_5 import wekaCorrelationCoefficent

# THESE IMPORTS NEEDED TO USE SCIKIT-LEARN
# WE ARE USING CLASSIFIERS FOR WHICH WE CAN EXAMINE INTERNAL STRUCTURE.
# SEE https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html
# SEE https://scikit-learn.org/stable/modules/classes.html
import numpy    # numpy.ravel to flatten the Class attribute value lists.
# https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
# https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html
import sklearn
from sklearn import __version__ as sklearn_version
from sklearn import tree     # for tree.plot_tree, tree.export_graphviz
# CLASSIFIERS:
# STUDENT: Use these documentation web pages to determine how to call
#   classifier constructors where required in STUDENT N requirements.
#   These links appear with STUDENT code requirements where you need them.
# https://scikit-learn.org/0.16/modules/generated/sklearn.dummy.DummyClassifier.html
# https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
# https://scikit-learn.org/stable/modules/neighbors.html#classification
# https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
# https://scikit-learn.org/stable/modules/ensemble.html
# https://scikit-learn.org/stable/api/sklearn.ensemble.html#module-sklearn.ensemble
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.BaggingRegressor.html#sklearn.ensemble.BaggingRegressor
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html#sklearn.ensemble.AdaBoostClassifier
# https://xgboost.readthedocs.io/en/stable/python/python_api.html#module-xgboost.sklearn
from sklearn.dummy import DummyClassifier   # User for ZeroR-like baselines
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, \
    AdaBoostClassifier
# from xgboost.sklearn import XGBClassifier
# REGRESSORS:
from sklearn.dummy import DummyRegressor   # User for ZeroR-like baselines
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor,    \
    BaggingRegressor
# from xgboost.sklearn import XGBClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB
# https://scikit-learn.org/stable/modules/naive_bayes.html#gaussian-naive-bayes
from sklearn.linear_model import BayesianRidge
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.BayesianRidge.html
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import cross_val_score
from sklearn.utils import shuffle  # randomize instance order
# https://scikit-learn.org/stable/modules/classes.html#module-sklearn.utils
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr # Continuous-valued correlation coefficient.
try:
    from scipy.stats import PearsonRConstantInputWarning
except:
    pass
# ERROR METRICS
# https://scikit-learn.org/stable/modules/classes.html#module-sklearn.metrics
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html
# https://docs.scipy.org/doc/scipy-0.15.1/reference/generated/scipy.stats.pearsonr.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.PearsonRConstantInputWarning.html

# REFERENCES:
# SOME BASELINE REGRESSORS
# https://scikit-learn.org/stable/auto_examples/classification/plot_regressor_comparison.html
# https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html
# https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html

# LINEAR REGRESSION
# https://scikit-learn.org/stable/modules/linear_model.html#
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
# regression.coef_[0], etc for the non-target attributes

# ENSEMBLE regressors
# https://scikit-learn.org/stable/modules/tree.html
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.BaggingRegressor.html
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostRegressor.html
#

# BAYES STATISTICAl REGRESSOR (conditional probabilities)
# https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html

# NEAREST NEIGHBOR
# https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsRegressor.html

# __MAE__ and __MSE__ needed in multiple functions, define them here.
# https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html:
# Criterion “mse” was deprecated in v1.0 and will be removed in
# version 1.2. Use criterion="squared_error" which is equivalent.
# squared_error is not in the version installed on mcgonagall.
# Criterion “mae” was deprecated in v1.0 and will be removed in
# version 1.2. Use criterion="absolute_error" which is equivalent.
__MAE__ = 'mae' if (sklearn_version.startswith('0')) else 'absolute_error'
__MSE__ = 'mse' if (sklearn_version.startswith('0')) else 'squared_error'
# START OF PARSON-SUPPLIED HELPERS:
# I am putting these at the module upper level for interactive classroom demo.
def convert(cell):
    # Helper function to convert string to float if possible
    # Use this as used in Assignment 3.
    try:
        return float(cell.strip())
    except: # when it is not a float
        s = cell.strip()    # discard leading & trailing white space
        if s == '':
            s = None
        return s
def readCSVfile(filename):
    '''
    Read a .csv or .csv.gz named file.
    Return a 2-tuple (headerRow, dataRows).
    '''
    if filename.endswith('.csv.gz'):
        infile = gzip.open(filename, mode='rt')
    elif filename.endswith('.csv'):
        infile = open(filename, 'r')
    else:
        raise ValueError('ERROR, invalid input file must be '
            + '.csv or .csv.gz: ' + filename)
    # infile must be closed after reading all input data
    csvReader = csv.reader(infile, delimiter=',', quotechar='"')
    headerRow = csvReader.__next__()  # reads one line as a list
    dataRows = []
    for inrow in csvReader:
        fixedRow = [convert(cell) for cell in inrow]
        dataRows.append(fixedRow)
    infile.close()
    return (headerRow, dataRows)

def writeCSVfile(filename, header, dataset):
    '''
    Create named file filename, write one list of header (column names)
    using csv writerow, and entire dataset using writerows. No changes
    to the data are made. Closes the .csv file after writing.
    '''
    ofile = open(filename, 'w', newline='') # avoid Windows \r
    ocsv = csv.writer(ofile, delimiter=',', quotechar='"')
    ocsv.writerow(header)
    ocsv.writerows(dataset)
    ofile.close()

def project(headerList, targetAttrNames, incomingRows):
    '''
    This is a helper function used to project target attributes
    out into a list of rows (nested lists) and to return
    that list and the list of remaining non-target rows (nested lists).
    It is useful for projecting out a single target attribute
    as required by sklearn's model learning & testing, and also
    for projecting away unwanted attributes.

    Parameter headerList is the full list of column names (attribute names)
        before calling project().

    targetAttrNames is a list of column names (attribute names) to remove,
        keeping the remaining attributes.

    incomingRows is the dataset of rows (list of nested lists, 1 per row).

    project() returns a 3-tuple consisting of:
        headerList without the attributes named in targetAttrNames;
            these are the "keepers"
        a list of rows (nested lists) of incomingRows with target
            attributes removed.
            When there is only one entry that is the target attribute,
            the caller must numpy.ravel to flatten this list of
            target attributes.
        a list of rows (nested lists) of incomingRows being kept, i.e.,
            not named in targetAttrNames.
    project() does not mutate incoming arguments.
    '''
    targetAttrNames = set(targetAttrNames)  # discard any duplicates
    leftovers = list(filter(lambda atr : not atr in targetAttrNames,
        headerList))    # maintain the original order
    targetIndices = set([headerList.index(name)
        for name in targetAttrNames])   # the positions of targetAttrNames
    targetRows = []
    nontargetRows = []
    for row in incomingRows:
        outTargetRow = []
        outNontargetRow = []
        for colix in range(0, len(row)):
            if colix in targetIndices:
                outTargetRow.append(row[colix])
            else:
                outNontargetRow.append(row[colix])
        targetRows.append(outTargetRow)
        nontargetRows.append(outNontargetRow)
    return(leftovers, targetRows, nontargetRows)

classLabels = None  # See extractForSklearn:
def extractForSklearn(allAttrsHeader, allAttrsData):
    '''
    sklearn machine learning models require the full dataset in
    allAttrsData to be partitioned into 4 subsets returned from
    extractForSklearn:
    
    targetTrain is training data for the target attribute only
        in a flat list (one target value per list element) with
        positional correspondence ("parallel arrays") with
        nontargetTrain
    targetTest is test data for the target attribute only
        in a flat list (one target value per list element) with
        positional correspondence ("parallel arrays") with
        nontargetTest
    nontargetTrain is training data for all non-target attributes,
        as a list of lists where each element list is a row of data,
        with positional correspondence ("parallel arrays") with targetTrain
    nontargetTest is training data for all non-target attributes,
        as a list of lists where each element list is a row of data,
        with positional correspondence ("parallel arrays") with targetTest
    The returned 5-tuple is
        (nontargetHdr, targetTrain, targetTest, nontargetTrain,
            nontargetTest)
        where nontargetHdr is allAttrsHeader without 'Distribution'.
    This function also extracts the set of classLabels the first time
    through. These are the distinct values for 'Distribution'.
    '''
    global classLabels
    print("minAttrsHeader (allAttrsHeader): ", allAttrsHeader)  # This should contain 'Distribution'
    print("First row of allAttrsData: ", allAttrsData[0])  # Check a sample row to ensure data looks good
    nontargetHdr, targetData, nontargetData        \
        = project(allAttrsHeader, ['Distribution'], allAttrsData)
    targetData = numpy.ravel(targetData) # unpack separate lists
    if classLabels == None:
        classLabels = []
        for label in targetData:
            if not label in classLabels:
                classLabels.append(label)
    trainLength = len(nontargetData) // 2
    targetTrain = targetData[0:trainLength]
    targetTest = targetData[trainLength:]
    nontargetTrain = nontargetData[0:trainLength]
    nontargetTest = nontargetData[trainLength:]
    return (nontargetHdr, targetTrain, targetTest,
        nontargetTrain, nontargetTest)

def generate(traceFileName, listOfCSVfileNames):
    '''
    generate is a Python generator that generates
    entries from a table of 12-tuple config parameters
    required by the main module that iterates over this generator's
    table enries, one 12-tuple entry at a time, to run regressions
    or classifications. One sample 12-tuple entry appears below.
    IN THE MAIN MODULE:
    for modelType, dataName, regressorName, regressor,                         \
        nontargetDATAtrain, targetDATAtrain,                        \
        nontargetDATAtest, targetDATAtest,                          \
        nontargetNames, targetATTR, classifierLabels, accuracyList \
            in generator:
    Model builders are classifiers and regressors.
    See configTable[] from previous assignmenst for classifier / regressors
    and datasets and labels. Dr. Parson is supplying helper functions below.

    1. Open the traceFileName for write into variable traceFile,
        newline='', for tracing this module's activities.
        (NOT USED IN ASSN1.)
    2. For each CSVfileName in listOfCSVfileNames (there is only 1 in assn1):
        2a. Open CSVfileName in 'r' mode and wrap it in a csv.reader().
        2b. Read the file row 0 into a temporary header variable and the
            remaining rows into a temporary dataset list of rows,
            converting all cell values to float() using my convert(cell).
            Make sure not to mutate the "golden copy" of the incoming
            row thereafter. You can do that by making each row be a
            tuple or by careful coding.
        2c. Do any application-specific data cleaning & formatting.
        2d. Close the file opened in step 2a.
        2e. Trigger analysis by populating global configTable[],
            see the bottom of this file.
    '''
    # START OF PARSON-SUPPLIED GENERATE() INITIAL CODE:
    if len(listOfCSVfileNames) != 1:
        raise ValueError('ERROR, this assignment takes only 1 input file, '
            + str(len(listOfCSVfileNames)) + ' found: '
            + str(listOfCSVfileNames))
    goldenHeader, goldenData = readCSVfile(listOfCSVfileNames[0])
    # NOT USED IN ASSN1 traceFile = open(traceFileName, 'w', newline='')
    # END OF PARSON-SUPPLIED HELPERS and INITIAL CODE.

    # PARSON: FIND & REMOVE USELESS AND UNWANTED ATTRIBUTES
    useless = set(goldenHeader)
    valueMap = {i : goldenData[0][i] for i in range(0,len(goldenHeader))}
    # ^^^ map each index in a row to its value in row[0]
    # vvv then if it ever differs in a different row, that attr is not useless
    for row in goldenData:
        for i in range(0, len(row)):
            if goldenHeader[i] in useless and row[i] != valueMap[i] :
                useless.remove(goldenHeader[i])
    useless.add('Param1') # These are tagged and not part of real data.
    useless.add('Param2') # Parameters to data generators, not generated data.
    student1Header, discardme, student1Data = project(goldenHeader, useless,
        goldenData)
    writeCSVfile('CSC523F24Assn1Student.csv', student1Header, student1Data)
    student1Data = shuffle(student1Data, random_state=223523548)
    writeCSVfile('CSC523F24Assn1StudentShuffled.csv',
        student1Header, student1Data)
    # unshuffled copy in ^^^^^ file CSC523F24Assn1Student.csv
    # STUDENT: We must maintain the positional correspondence of
    # target attribute 'Distribution' to the other non-target attributes in
    # each row, e.g., across row order shuffling, so later we project out
    # target attribute repeatedly after possible reordering of rows.
    nontargetHdrStudent1, targetTrainStudent1, targetTestStudent1,     \
        nontargetTrainStudent1, nontargetTestStudent1               \
            = extractForSklearn(student1Header, student1Data)

    # STUDENT 2 (4%) Read and extract CSC523F24Assn1Student.csv.
    # The writeCSVfile of CSC523F24Assn1Student.csv is before shuffle and
    # the writeCSVfile of CSC523F24Assn1StudentShuffled.csv is after the
    # shuffle that reorders the sequence of instances, a.k.a. rows.
    # Call readCSVfile on CSC523F24Assn1Student.csv and save its returned
    # pair in student2Header, student2Data, then call extractForSklearn as
    # above using arguments student2Header, student2Data and store the
    # returned 5-tuple in variables nontargetHdrStudent2, targetTrainStudent2,
    # targetTestStudent2, nontargetTrainStudent2, nontargetTestStudent2
    # similar to the extractForSklearn above for nontargetHdrStudent1 etc.
    # Replace the following 2 placeholder lines with the actual calls.
    #student2Header, student2Data = (None, None)
    #nontargetHdrStudent2, targetTrainStudent2, targetTestStudent2,     \
        #nontargetTrainStudent2, nontargetTestStudent2               \
           # = (None, None, None, None, None)
    # Step 1: Read the CSV file 'CSC523F24Assn1Student.csv'
    student2Header, student2Data = readCSVfile('CSC523F24Assn1Student.csv')

    # Step 2: Call extractForSklearn using the header and data from the CSV
    nontargetHdrStudent2, targetTrainStudent2, targetTestStudent2, \
        nontargetTrainStudent2, nontargetTestStudent2 = extractForSklearn(student2Header, student2Data)

    # DATA 2 CSC523F24Assn1Student1 CLASSIFIER DecisionTreeEntropy
    #   TRAIN # 2500 TEST # 2500 kappa 1.000000 Correct 2500 %correct 1.000000
    # 13 LINES IN CLASSIFIER TREE
    # 13 LINES IN CLASSIFIER TREE
    # Distribution =
    # |--- Pstdev <= 16.00
    # |   |--- P75 <= 35.50
    # |   |   |--- class: exponential
    # |   |--- P75 >  35.50
    # |   |   |--- P50 <= 75.50
    # |   |   |   |--- class: normal
    # |   |   |--- P50 >  75.50
    # |   |   |   |--- class: revexponential
    # |--- Pstdev >  16.00
    # |   |--- Pvariance <= 623.00
    # |   |   |--- class: bimodal
    # |   |--- Pvariance >  623.00
    # |   |   |--- class: uniform

    # STUDENT 3 (15%) Extract and save CSC523F24Assn1MinAttrs.csv:
    # Take a look above at your eventual results of applying sklearn's
    # DecisionTreeClassifier with the "entropy" tree-forming criterion
    # against the CSC523F24Assn1StudentShuffled.csv dataset, yielding
    # a perfect kappa score of 1.0. The goal in this STUDENT requirement
    # is to reduce student1Header, student1Data to a minimally sufficient
    # set of attributes based on the above decision tree. CAVEATS:
    # P50 (the 50th percentile) is identical to Median, and Pvariance
    # is a rounded squared attribute of Pstdev. Also, Mean and HMean are
    # close enough to Median to be redundant. Therefore, we need to create
    # a dataset with ONLY the above decision tree attributes, with
    # CAVEATS-specified substitutions (Median for substituted P50 and no
    # Pvariance). Here is how I did it:
    # 3a. Assign a set called useful consisting of the tree's
    #   CAVEATS-substituted attributes.
    # 3b. Assign a set called useless consisting of the set of student1Header
    #   values MINUS useful, using Python set subtraction.
    # 3c. project() student1Header, useless, student1Data into variables 
    #   minAttrsHeader, discardme, minAttrsData similar to
    #   project(goldenHeader, ...) above.
    # 3d. writeCSVfile minAttrsHeader, minAttrsData
    #   to CSC523F24Assn1MinAttrs.csv
    # 3e. Call extractForSklearn as
    # above using arguments minAttrsHeader, minAttrsData and store the
    # returned 5-tuple in variables nontargetHdrMinAttr, targetTrainMinAttr
    # targetTestMinAttr, nontargetTrainMinAttr, nontargetTestMinAttr
    # similar to the extractForSklearn above for nontargetHdrStudent1 etc.
    # Replace the following 5 placeholder lines with the actual calls.
    #useful = None
    #useless = None
    #minAttrsHeader, discardme, minAttrsData = (None, None, None)
    # writeCSVfile(...
    #nontargetHdrMinAttr, targetTrainMinAttr, targetTestMinAttr,     \
     #   nontargetTrainMinAttr, nontargetTestMinAttr               \
      #      = (None, None, None, None, None)
    # 3a. Assign a set called useful consisting of the tree's CAVEATS-substituted attributes.
    useful = {'Median', 'Pstdev', 'P75'}  # 'Median' is substituted for P50, no Pvariance

# 3b. Assign a set called useless consisting of the set of student1Header values MINUS useful.
    useless = set(student1Header) - useful - {'Distribution'}  

# 3c. Project student1Header, useless, student1Data into variables minAttrsHeader, discardme, minAttrsData.
    minAttrsHeader, discardme, minAttrsData = project(student1Header, useless, student1Data)

# 3d. Write the resulting minAttrsHeader and minAttrsData to CSC523F24Assn1MinAttrs.csv.
    writeCSVfile('CSC523F24Assn1MinAttrs.csv', minAttrsHeader, minAttrsData)

# 3e. Call extractForSklearn to extract the data for the minimal attributes dataset.
    nontargetHdrMinAttr, targetTrainMinAttr, targetTestMinAttr, \
        nontargetTrainMinAttr, nontargetTestMinAttr = extractForSklearn(minAttrsHeader, minAttrsData)



    # STUDENT 4 (10%): Select the first 10 instances of minAttrsData:
    # 4a. Use Python slicing or other to copy the first 10 rows of
    #   targetTrainMinAttr into targetTrainTiny.
    # 4b. Copy the first 10 rows of nontargetTrainMinAttr into
    #   nontargetTrainTiny.
    # 4c. writeCSVfile minAttrsHeader, minAttrsData[0:10] into file
    #   CSC523F24Assn1Tiny.csv
    # Replace the following 3 placeholder lines with the actual calls.
    # 4a. Use Python slicing to copy the first 10 rows of targetTrainMinAttr into targetTrainTiny.
    targetTrainTiny = targetTrainMinAttr[:10]

# 4b. Copy the first 10 rows of nontargetTrainMinAttr into nontargetTrainTiny.
    nontargetTrainTiny = nontargetTrainMinAttr[:10]

# 4c. Write the first 10 rows of minAttrsData into the file CSC523F24Assn1Tiny.csv.
    writeCSVfile('CSC523F24Assn1Tiny.csv', minAttrsHeader, minAttrsData[:10])


    # STUDENT 5 (10%): Construct 8 Classifier objects (1.25% each) spec'd below.
    # Replace the following 8 placeholder lines with the actual calls.
    # PARSON DOES DummyClassifier
# https://scikit-learn.org/0.16/modules/generated/sklearn.dummy.DummyClassifier.html
    dummyClassifier = DummyClassifier(random_state=223523548)

    # Gini Impurity is generally more computationally efficient than entropy...
    # the main reason for Gini Impurity’s computational advantage is that it
    # does not involve logarithmic functions, which are more computationally
    # intensive. Therefore, Gini Impurity is often considered more efficient
    # compared to entropy for selecting the best features.
    # It (Gini) is less robust than entropy.
    # It (entropy) is more robust than Gini index.
# https://www.geeksforgeeks.org/gini-impurity-and-entropy-in-decision-tree-ml/
# https://scikit-learn.org/stable/modules/tree.html#tree-mathematical-formulation
    # STUDENT 5a. Construct two DecisionTreeClassifier, one assigned into
    # variable decisionTreeEntropy that uses the entropy criterion,
    # and one assigned into variable decisionTreeGini that uses the
    # gigi criterion.
    # Use random_state=223523548 for each one.
    # Replace the following 2 placeholder lines with the actual calls.
# https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
    decisionTreeEntropy = DecisionTreeClassifier(criterion='entropy', random_state=223523548)
    decisionTreeGini = DecisionTreeClassifier(criterion='gini', random_state=223523548)

    # STUDENT 5b. Construct a GaussianNB() classifier with its defaul parameters,
    # a RandomForestClassifier with random_state=223523548, a BaggingClassifier
    # with random_state=223523548, and an AdaBoostClassifier with random_state=223523548
    # and algorithm='SAMME'. The default algorithm='SAMME.R'is deprecated
    # and gives a warning. algorithm='SAMME' performs better with these datasets.
    # Replace the following 4 placeholder lines while keeping these variable names.
# https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.BaggingClassifier.html
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html
    gaussianNB = GaussianNB()
    randomForestClassifier = RandomForestClassifier(random_state=223523548)
    baggingClassifier = BaggingClassifier(random_state=223523548)
    adaBoostClassifier = AdaBoostClassifier(algorithm='SAMME', random_state=223523548)

    # STUDENT 5c. Construct two KNeighborsClassifier objects,
    # the first with parameter n_neighbors=1 and the second with
    # n_neighbors=5.
    # Replace the following 2 placeholder lines while keeping these variable names.
# https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
    knnClassifier1 = KNeighborsClassifier(n_neighbors=1)
    knnClassifier5 = KNeighborsClassifier(n_neighbors=5)

    # THIS configTable IS COMPLETED AS HANDED OUT. DO NOT CHANGE IT.
#   configTable = [ # list of 12-tuples per CSC523f24TimeSeriesAssn4_main.py:
#       [modelType, dataName, classifierName, classifier,
#       nontargetDATAtrain, targetDATAtrain,
#       nontargetDATAtest, targetDATAtest,
#       nontargetNames, targetATTR, classifierLabels, accuracyList]
#   ]
    feedbackList = []
    feedbackItem = []
    # STUDENT: CHANGE '#' to ' ' in configTable as your code constructs
    # the named datasets like nontargetTrainStudent2 and the classifiers
    # like decisionTreeEntropy. You can do them one at a time or all
    # at once, after you construct datasets and classifier objects
    # assigned into those name variables.
    configTable = [
        ['classifier', 'CSC523F24Assn1Student1', 'DummyClassifier',
            dummyClassifier, nontargetTrainStudent1, targetTrainStudent1,
            nontargetTestStudent1, targetTestStudent1, 
            nontargetHdrStudent1, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student1', 'DecisionTreeEntropy',
           decisionTreeEntropy, nontargetTrainStudent1, targetTrainStudent1,
           nontargetTestStudent1, targetTestStudent1, 
           nontargetHdrStudent1, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student1', 'DecisionTreeGini',
           decisionTreeGini, nontargetTrainStudent1, targetTrainStudent1,
           nontargetTestStudent1, targetTestStudent1, 
           nontargetHdrStudent1, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student1', 'GaussianNB',
           gaussianNB, nontargetTrainStudent1, targetTrainStudent1,
           nontargetTestStudent1, targetTestStudent1, 
           nontargetHdrStudent1, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student1', 'RandomForestClassifier',
           randomForestClassifier, nontargetTrainStudent1, targetTrainStudent1,
           nontargetTestStudent1, targetTestStudent1, 
           nontargetHdrStudent1, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student1', 'BaggingClassifier',
           baggingClassifier, nontargetTrainStudent1, targetTrainStudent1,
           nontargetTestStudent1, targetTestStudent1, 
           nontargetHdrStudent1, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student1', 'AdaBoostClassifier',
           adaBoostClassifier, nontargetTrainStudent1, targetTrainStudent1,
           nontargetTestStudent1, targetTestStudent1, 
           nontargetHdrStudent1, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student2', 'DecisionTreeEntropy',
           decisionTreeEntropy, nontargetTrainStudent2, targetTrainStudent2,
           nontargetTestStudent2, targetTestStudent2, 
           nontargetHdrStudent2, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student2', 'DecisionTreeGini',
           decisionTreeGini, nontargetTrainStudent2, targetTrainStudent2,
           nontargetTestStudent2, targetTestStudent2, 
           nontargetHdrStudent2, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student2', 'GaussianNB',
           gaussianNB, nontargetTrainStudent2, targetTrainStudent2,
           nontargetTestStudent2, targetTestStudent2, 
           nontargetHdrStudent2, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student2', 'RandomForestClassifier',
           randomForestClassifier, nontargetTrainStudent2, targetTrainStudent2,
           nontargetTestStudent2, targetTestStudent2, 
           nontargetHdrStudent2, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student2', 'BaggingClassifier',
           baggingClassifier, nontargetTrainStudent2, targetTrainStudent2,
           nontargetTestStudent2, targetTestStudent2, 
           nontargetHdrStudent2, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Student2', 'AdaBoostClassifier',
           adaBoostClassifier, nontargetTrainStudent2, targetTrainStudent2,
           nontargetTestStudent2, targetTestStudent2, 
           nontargetHdrStudent2, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1MinAttr', 'DecisionTreeEntropy',
           decisionTreeEntropy, nontargetTrainMinAttr, targetTrainMinAttr,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1MinAttr', 'DecisionTreeGini',
           decisionTreeGini, nontargetTrainMinAttr, targetTrainMinAttr,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1MinAttr', 'GaussianNB',
           gaussianNB, nontargetTrainMinAttr, targetTrainMinAttr,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1MinAttr', 'RandomForestClassifier',
           randomForestClassifier, nontargetTrainMinAttr, targetTrainMinAttr,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1MinAttr', 'BaggingClassifier',
           baggingClassifier, nontargetTrainMinAttr, targetTrainMinAttr,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1MinAttr', 'AdaBoostClassifier',
           adaBoostClassifier, nontargetTrainMinAttr, targetTrainMinAttr,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Tiny', 'DecisionTreeEntropy',
           decisionTreeEntropy, nontargetTrainTiny, targetTrainTiny,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Tiny', 'DecisionTreeGini',
           decisionTreeGini, nontargetTrainTiny, targetTrainTiny,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Tiny', 'GaussianNB',
           gaussianNB, nontargetTrainTiny, targetTrainTiny,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Tiny', 'RandomForestClassifier',
           randomForestClassifier, nontargetTrainTiny, targetTrainTiny,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Tiny', 'BaggingClassifier',
           baggingClassifier, nontargetTrainTiny, targetTrainTiny,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Tiny', 'AdaBoostClassifier',
           adaBoostClassifier, nontargetTrainTiny, targetTrainTiny,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Tiny', 'KNeighborsClassifier1',
           knnClassifier1, nontargetTrainTiny, targetTrainTiny,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
       ['classifier', 'CSC523F24Assn1Tiny', 'KNeighborsClassifier5',
           knnClassifier5, nontargetTrainTiny, targetTrainTiny,
           nontargetTestMinAttr, targetTestMinAttr, 
           nontargetHdrMinAttr, 'Distribution', classLabels, feedbackItem],
    ]
    for entry in configTable:
        yield entry

    # NOT USED IN ASSN1 traceFile.close()
