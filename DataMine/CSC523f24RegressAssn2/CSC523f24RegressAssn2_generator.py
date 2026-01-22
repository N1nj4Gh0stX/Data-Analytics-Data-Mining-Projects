# * /************************************************************/
# * Author:             Dale E. Parson and Arek Gebka
# * Creation Date:      September 13, 2024
# * Due Date:           October 13, 2024
# * Course:             CSC523 Advanced Scripting for Data Science
# * Professor Name:     Dr. Dale E. Parson
# * STUDENT Name:       Arek Gebka
# * Assignment:         Classification and first regression problem
# * Filename:           CSC523f24RegressAssn2_generator.py
# * Purpose:            Classification and regression with feedback from
# *                     the model's fit / predict results in _main.py.
# * See: https://faculty.kutztown.edu/parson/fall2024/CSC558F24Assn2Handout.html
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
from sklearn.naive_bayes import GaussianNB, MultinomialNB, CategoricalNB
# https://scikit-learn.org/stable/modules/naive_bayes.html#gaussian-naive-bayes
from sklearn.linear_model import BayesianRidge
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.BayesianRidge.html
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import cross_val_score
from sklearn.utils import shuffle  # randomize instance order
# https://scikit-learn.org/stable/modules/classes.html#module-sklearn.utils
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics import cohen_kappa_score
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

__TMP__ = '/home/kutztown.edu/parson/tmp/' + os.getlogin() + '_'
# Storing big outfiles in ~parson/tmp/ to save student account space.
# Make sure to "make clean" after you turn it in and then test.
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
        a list of rows (nested lists) of incomingRows named in targetAttrNames.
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

def extractForSklearn(allAttrsHeader, allAttrsData, targetAttrName,
        isClassification):
    '''
    targetAttrName added 9/13/2024 to supplant hard-coded value.

    isClassification parameter added 9/13/2024, pass as True if
        doing classification for classlabels extraction,
        else False for regression.
    Target data should be str when isClassification is True.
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
    The returned 6-tuple is
        (nontargetHdr, targetTrain, targetTest, nontargetTrain,
            nontargetTest, classLabels)
        where nontargetHdr is allAttrsHeader without targetAttrName,
        and classLabels is the ordered list of class labels when
        isClassification is True, else returned as None.
    This function also extracts the set of classLabels every time through.
    These are the distinct values for targetAttrName.
    '''
    classLabels = None  # See extractForSklearn, recompute & return every time.
    nontargetHdr, targetData, nontargetData        \
        = project(allAttrsHeader, [targetAttrName], allAttrsData)
    targetData = numpy.ravel(targetData) # unpack separate lists
    if isClassification:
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
        nontargetTrain, nontargetTest, classLabels)

# __KappaGenerator__ = DecisionTreeClassifier(criterion='entropy',
    # random_state=227528549)
# __KappaGenerator__ = RandomForestClassifier(criterion='entropy',
    # random_state=227528549)
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.BaggingRegressor.html
__KappaGenerator__ = BaggingClassifier(random_state=227528549)
def getKappaCCsMAEsRMSEs(attributesHeader, dataRows, targetAttrName,
        isClassification):
    '''
    Retrieve one-to=one correlation measures for each non-target attribute
    column in attributesHeader, dataRows, where targetAttrName is the
    target attribute name, and isClassification is True for classification,
    False for regression. 

    Return value is a list of (kappa, attributeName) sorted in descending
    order on kappa for classification; for regression it is
    (CC, -MAE, -RMSE, attributeName), where CC is correlation coefficient,
    MAE is Mean Absolute Error, and RMSE is Root Mean Squared Error.
    The regression array of 4-tuples is sorted in descending order, with
    the "-" minus sign for MAE and RMSE because lower error values
    are preferrable and sort higher. All numbers in the returned tuples
    are Python float types rounded to 6 places.

    The first element in the return list is the string targetAttrName,
    followed by the sorted list of tuples.
    '''
    result = []
    nontargetsHeader, targetDataRows, nonTargetData =               \
        project(attributesHeader, [targetAttrName], dataRows)
    targetDataOnly = numpy.ravel(targetDataRows)
    for col in range(0, len(nontargetsHeader)):
        attrname = nontargetsHeader[col]
        ignoreNonAttrHeader, otherAttrDataRows, ignoreNonAttrData =        \
            project(nontargetsHeader, [attrname], nonTargetData)
        otherAttrDataOnly = numpy.ravel(otherAttrDataRows)
        if isClassification:
            __KappaGenerator__.fit(otherAttrDataRows, targetDataOnly)
            prediction = __KappaGenerator__.predict(otherAttrDataRows)
            kapp = round(float(cohen_kappa_score(targetDataOnly, prediction)),6)
            result.append((kapp, attrname))
        else:   # regression
            # Debugging outputs
            #print(f"Calculating for attribute: {attrname}")
            #print(f"Target Data: {targetDataOnly}")
            #print(f"Other Attribute Data: {otherAttrDataOnly}")
            # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html
            # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html
            # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html
            # STUDENT 2 (9%): Complete regression in getKappaCCsMAEsRMSEs.
            # See import statements above for these.
            # 2a. Call pearsonr on targetDataOnly and otherAttrDataOnly,
            #   in that order, to get back a 2-tuple in which correlation
            #   coefficient (CC) is the first element. The second element is
            #   an error measure. Store this pair in a local variable.
            # 2b. Cast 2a's CC value to a float, round to 6 places, store in CC.
            # 2c. Call mean_absolute_error on targetDataOnly and
            #   otherAttrDataOnly, cast to float, round to 6 places, then
            #   store in variable MAE.
            # 2d. Call mean_squared_error on targetDataOnly and
            #   otherAttrDataOnly, cast to float, take its square root
            #   (imported as math.sqrt above), round to 6 places,
            #   then store in variable RMSE.
            # 2e. Append the 4-tuple (CC, MAE, RMSE, attrname) into result.
            #pass    # Add your code within this block.
            
            # 2a. Calculate Pearson correlation coefficient.
            pearson_result = pearsonr(targetDataOnly, otherAttrDataOnly)
            # 2b. Round CC to 6 places.
            CC = round(float(pearson_result[0]), 6)
            # 2c. Calculate Mean Absolute Error (MAE).
            MAE = round(float(mean_absolute_error(targetDataOnly, otherAttrDataOnly)), 6)
            # 2d. Calculate Root Mean Squared Error (RMSE).
            RMSE = round(float(sqrt(mean_squared_error(targetDataOnly, otherAttrDataOnly))), 6)
            # 2e. Append results as a tuple.
            result.append((CC, MAE, RMSE, attrname))
    if isClassification:
        result.sort(key=lambda row : abs(row[0]), reverse=True)
    else:
        # I am negating MAE and RMSE using "-" for sorting purposes.
        # CC high values are good; MAE and RMSE high values are bad.
        result.sort(key=lambda row : (abs(row[0]), -row[1], -row[2]),
                reverse=True)
    result.insert(0, targetAttrName)
    return result

def normalize(allAttrHdr, allData, targetName):
    '''
    normalize normalizes all attribute values in allData EXCEPT
    for the targetName's column, using the formula:
     (value - minAttributeValue) / (maxAttributeValue - minAttributeValue)
    giving the percentage of the way each non-target attribute value is in
    the range [minAttributeValue, maxAttributeValue] mapped to the
    range [0.0, 1.0]. This is useful for scaling all non-target attributes
    in regression to an identical range for comparison of multipliers.
    Parameter allAttrHdr is the header list of strings for allData.
    This function mutates parameter allData's data and returns None.
    '''
    targetCol = allAttrHdr.index(targetName)
    maxmap = {col : -numpy.inf for col in range(0,len(allAttrHdr))}
    minmap = {col : numpy.inf for col in range(0,len(allAttrHdr))}
    for row in allData:
        for col in range(0,len(row)):
            if col == targetCol:
                continue
            maxmap[col] = max(maxmap[col], row[col])
            minmap[col] = min(minmap[col], row[col])
    for row in allData:
        for col in range(0,len(row)):
            if col == targetCol:
                continue
            row[col] = round((row[col]-minmap[col])
                / (maxmap[col]-minmap[col]),6)
                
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
        Used for diagnostics and reporting individual non-attribute
        feature-to-target pearsonr CC (regression) or kappa (classification)
        in assn2.
    2. For each CSVfileName in listOfCSVfileNames (there is only 1 in assn2):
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
    if len(listOfCSVfileNames) != 1:
        raise ValueError('ERROR, this assignment takes only 1 input file, '
            + str(len(listOfCSVfileNames)) + ' found: '
            + str(listOfCSVfileNames))
    goldenHeader, goldenData = readCSVfile(listOfCSVfileNames[0])
    traceFile = open(traceFileName, 'w', newline='')

    # PARSON 1 (0%): FIND & REMOVE USELESS (CONSTANT_VALUE) ATTRIBUTES
    useless = set(goldenHeader)
    valueMap = {col : goldenData[0][col] for col in range(0,len(goldenHeader))}
    # ^^^ map each index in a row to its value in row[0]
    # vvv then if it ever differs in a different row, that attr is not useless
    for row in goldenData:
        for col in range(0, len(row)):
            if goldenHeader[col] in useless and row[col] != valueMap[col] :
                useless.remove(goldenHeader[col])
    usefulHeader, discardUseless, usefulData = project(goldenHeader, useless,
        goldenData)
    usefulData = shuffle(usefulData, random_state=223523548)
    writeCSVfile(__TMP__ + 'CSC523F24Assn2Useful.csv',usefulHeader,usefulData)
    # We are only keeping shuffled data in this assn2, not unshuffled data.
    # STUDENT: We must maintain the positional correspondence of
    # target attribute to the other non-target attributes in
    # each row, e.g., across row order shuffling, so later we project out
    # target attribute repeatedly after possible reordering of rows.
    # STUDENT: usefulHeader and usefulData are like goldenHeader and
    # goldenData in that we must not mutate or reassign them, because
    # they are the starting data for numerous subsequent projections
    # and extractions. Additional variables assigned by the following
    # call to extractForSklearn are used for our first round of
    # classification, after building some classfiers.
    nontargetUsefulHdr, targetTrainUseful, targetTestUseful,     \
        nontargetTrainUseful, nontargetTestUseful, usefulLabels =   \
            extractForSklearn(usefulHeader, usefulData,
                targetAttrName='twavetype', isClassification=True)
    # End of PARSON 1

    # PARSON 2 (0%): Build our primary set of classfiers.
    decisionTreeEntropy = DecisionTreeClassifier(criterion='entropy',
        random_state=223523548)
    randomForestClassifier = RandomForestClassifier(random_state=223523548,
        n_estimators=10, criterion='entropy')
    baggingClassifier = BaggingClassifier(random_state=223523548)
    adaBoostClassifier = AdaBoostClassifier(algorithm='SAMME',
        random_state=223523548)
    gaussianNB = GaussianNB()
    knnClassifier1 = KNeighborsClassifier(n_neighbors=1)
    CLASSIFIERS = [
        (decisionTreeEntropy, 'decisionTreeEntropy'),
        (randomForestClassifier, 'randomForestClassifier'),
        (gaussianNB, 'gaussianNB'),
        (baggingClassifier, 'baggingClassifier'),
        (adaBoostClassifier, 'adaBoostClassifier'),
        (knnClassifier1, 'knnClassifier1'),
    ]
    # End of PARSON 2

    # PARSON 3 (0%) project & extract data needed to apply above
    # CLASSIFIERS to the data with only target attribute 'twavetype'
    # remaining in the PARSON 3 dataset.
    # STUDENT: In some of these blocks of code we compute set useless first
    # and then use set subtraction from the full header to compute
    # useful. That is usually when we want to keep most attributes.
    # When we want to keep a limited set of attributes, on the other hand,
    # we assignment an explicit useful set of attribute names first,
    # then use set subtraction from the full header to compute useless.
    # The latter case was the case in student step 3 of assignment 1.
    useless = set(filter(lambda attr : attr.startswith('t')
            and attr != 'twavetype', usefulHeader))
    # Weed out only other tagged attributes ^^^.
    useful = set(usefulHeader) - useless
    wavetypeAllHdr, discardme, wavetypeAllData = project(usefulHeader, useless,
        usefulData)
    # Get our one-to-one, nontarget-to-target kappas, save in traceFile.
    kappaList = getKappaCCsMAEsRMSEs(wavetypeAllHdr, wavetypeAllData,
        'twavetype', isClassification=True)
    traceFile.write(pformat(kappaList) + '\n')
    # Extract training & testing data and apply classifiers in a loop.
    # I have (almost?) always reused these same variable names for return
    # values from extractForSklearn below, because by then the earlier
    # uses of them have been completed by classification or regression.
    nontargetHdr, targetTrain, targetTest, nontargetTrain,              \
            nontargetTest, classLabels                                  \
        = extractForSklearn(wavetypeAllHdr, wavetypeAllData, 'twavetype',
            isClassification=True)
    feedbackList = []   # We are using feedback from model.fit() model.predict()
                        # testing for the first time this semester.
    dtreeKappa = None ; dtreeDepth = None
    for classifier, classname in CLASSIFIERS:
        # FORMAT FOR CONFIG LIST TO yield TO _main:
        # configTable = [ # list of 12-tuples
        #       [modelType, dataName, classifierName, classifier,
        #       nontargetDATAtrain, targetDATAtrain,
        #       nontargetDATAtest, targetDATAtest,
        #       nontargetNames, targetATTR, classifierLabels, accuracyList]
        #   ]
        yield(['classifier', 'wavetypeAll', classname, classifier,
            nontargetTrain, targetTrain, nontargetTest, targetTest,
            nontargetHdr, 'twavetype', classLabels, feedbackList])
        if classname == 'decisionTreeEntropy' and dtreeKappa == None:
            # Save feedback from _main module for model tuning.
            #  function analyzeClassification(...) in the _main.py module:
            #       return (round(kapp,6), matrix, treedepth)
            dtreeKappa = feedbackList[0][0]
            dtreeDepth = feedbackList[0][2]
        feedbackList.clear()
    lastDtreeKappa = dtreeKappa
    lastDtreeDepth = dtreeDepth
    lastHighKappa = dtreeKappa
    boundaryKappa = round(0.9 * dtreeKappa,6) # Parson's threshold for MDL
    # End of PARSON 3.

    # STUDENT 3 (10%): Find the MDL DecisionTreeClassifier per tree depth.
    # The goal is to iterate DecisionTreeClassifier down from that built
    # by the unconstrained tree of PARSON 3 until we find the most shallow
    # tree that maintains a kappa >= boundaryKappa, which is 90% of
    # the deepest tree's kappa in PARSON 3. This is my working definition of
    # Minimum Description Length (MDL) by reducing the model complexity
    # without losing more the 10% of the most accurate model's accuracy.
    # Following feedbackList.clear() and before lastDtreeDepth += 1
    # below (keep them as they are coded), implement the following code:
    # 3a. While lastDtreeKappa is greater than or equal to boundaryKappa.
    #     Note that the final iteration will drop lastDtreeKappa below
    #     boundaryKappa, kicking out of the loop header.
    # 3b.       Assign lastDtreeKappa into lastHighKappa, lastHighKappa = ...
    # 3c.       Decrement lastDtreeDepth by 1.
    # 3d.       Construct a DecisionTreeClassifier object with criterion
    #           and random_state as the constructor call in PARSON 2,
    #           and max_depth=lastDtreeDepth. We are decreasing the
    #           tree depth by 1 and checking the resulting kappa change.
    # 3e.       yield() a config table entry identical to the yield in
    #           PARSON 3 except with a classifier name of
    #           decisionTreeEntropy_maxdepth=' + str(lastDtreeDepth),
    #           and the classifier object constructed in step 3d.
    #           We are using the same data but a different tree model object,
    #           then collecting the resulting change in kappa.
    # 3f.       After the yield statement, assign feedbackList[0][0]
    #           into variable lastDtreeKappa. Each feedbackList entry for
    #           classification contains the following 3-tuple
    #               (kappa, confusion_matrix, treedepth) per the return
    #           statement at the bottom of CSC523f24RegressAssn2_main.py's
    #           function analyzeClassification(...):
    #               return (round(kapp,6), matrix, treedepth)
    # 3g.       Call feedbackList.clear() within the bottom of the loop.
    
    #3a. While loop
    while lastDtreeKappa >= boundaryKappa:
        # 3b. Assign lastDtreeKappa to lastHighKappa.
        lastHighKappa = lastDtreeKappa
        # 3c. Decrement lastDtreeDepth by 1.
        lastDtreeDepth -= 1
        # 3d. Construct a DecisionTreeClassifier with max_depth=lastDtreeDepth.
        shallowTree = DecisionTreeClassifier(criterion='entropy', random_state=223523548, max_depth=lastDtreeDepth)
        # 3e. Yield the config entry with the new tree model and max depth.
        yield ([
            'classifier', 'wavetypeAll', f'decisionTreeEntropy_maxdepth={lastDtreeDepth}',
            shallowTree, nontargetTrain, targetTrain, nontargetTest,
            targetTest, nontargetHdr, 'twavetype', classLabels, feedbackList])
        # 3f. Assign feedbackList[0][0] to lastDtreeKappa.
        lastDtreeKappa = feedbackList[0][0]
        # 3g. Call feedbackList.clear() within the bottom of the loop.
        feedbackList.clear()
    feedbackList.clear()        # STUDENT: Keep this line intact.
    
    lastDtreeDepth += 1     # STUDENT: Keep this line intact.
    # End of STUDENT 3

    CLASSIFIERS[0] = (DecisionTreeClassifier(criterion='entropy',
                random_state=223523548, max_depth=lastDtreeDepth),
                'decisionTreeEntropy_maxdepth=' + str(lastDtreeDepth))
    CLASSIFIERS[1] = (RandomForestClassifier(random_state=223523548,
                n_estimators=10, criterion='entropy', max_depth=lastDtreeDepth),
                'randomForestClassifier_maxdepth=' + str(lastDtreeDepth))

    # *******************************************************
    # DATA 9 wavetypeAll CLASSIFIER decisionTreeEntropy_maxdepth=3
    # TRAIN # 2700 TEST # 2700 kappa 0.973769 Correct 2641 %correct 0.978148
    # 16 LINES IN CLASSIFIER TREE, DEPTH = 3
    # twavetype = 
    # |--- P100 <= -261.00
    # |   |--- ampl10 <= 0.06
    # |   |   |--- ampl10 <= 0.00
    # |   |   |   |--- class: sine
    # |   |   |--- ampl10 >  0.00
    # |   |   |   |--- class: triangle
    # |   |--- ampl10 >  0.06
    # |   |   |--- class: fallingsaw
    # |--- P100 >  -261.00
    # |   |--- P50 <= 2191.00
    # |   |   |--- freq11 <= 954.49
    # |   |   |   |--- class: risingsaw
    # |   |   |--- freq11 >  954.49
    # |   |   |   |--- class: pulse
    # |   |--- P50 >  2191.00
    # |   |   |--- class: square
    # *******************************************************
    # STUDENT 4 (10%): Reduce number of non-target attributes to the essential.
    # We are taking 3 approaches to model simplication for intelligibility
    # in this assignment: a) reduce the depth of the tree to approach MDL;
    # b) reduce the number of non-target attributes to understand
    # data relationships better; c) increase the number of values in the
    # leaves of a decision tree in a later step, thereby also reducing depth.
    # 4a. Construct a set in variable useful consisting exactly of the
    #   attributes in the above DATA 9 model including 'twavetype'.
    # 4b. Use set subtraction from wavetypeAllHdr to compute useless.
    # 4c. Call project on wavetypeAllHdr, useless, and wavetypeAllData,
    #   storing its result in wavetypeMinAttrHdr, discardme, and
    #   wavetypeMinAttrData.
    # 4d. Call extractForSklearn on wavetypeMinAttrHdr, wavetypeMinAttrData
    #   for target class 'twavetype', storing results in local variables
    #   nontargetHdr, targetTrain, targetTest, nontargetTrain, nontargetTest,
    #   classLabels
    #   I reused the result variables from previous calls to extractForSklearn.
    # 4e. For each classifier, classname pair in CLASSIFIERS
    # 4f.       Invoke yield() as in PARSON 3 using the data extracted in
    #           step 4d and the data name 'wavetypeMinAttr'.
    
    # 4a. Define the set of essential attributes, including 'twavetype'.
    useful = {'twavetype', 'P100', 'ampl10', 'P50', 'freq11'}
    # 4b. Calculate the set of useless attributes.
    useless = set(wavetypeAllHdr) - useful
    # 4c. Project data to remove useless attributes.
    wavetypeMinAttrHdr, discardme, wavetypeMinAttrData = project(wavetypeAllHdr, useless, wavetypeAllData)
    # 4d. Extract data for scikit-learn using the reduced attribute set.
    nontargetHdr, targetTrain, targetTest, nontargetTrain, nontargetTest, classLabels = \
        extractForSklearn(wavetypeMinAttrHdr, wavetypeMinAttrData, 'twavetype', isClassification=True)
    # 4e & 4f. Yield the configurations for each classifier with the reduced dataset.
    for classifier, classname in CLASSIFIERS:
        yield ([
            'classifier', 'wavetypeMinAttr', classname, classifier,
            nontargetTrain, targetTrain, nontargetTest, targetTest,
            nontargetHdr, 'twavetype', classLabels, feedbackList
        ])
        feedbackList.clear()
    # End of STUDENT 4

    tduplicate_col = usefulHeader.index('tduplication')
    # STUDENT 5 (10%): Select distinct values of attribute tduplication
    # for modeling.
    # 5a. Within the dupval in (1, 2, 3) loop below:
    #       Apply Python's filter function on the full set of data in
    #       usefulData to retain only those rows whose tduplication == dupval.
    #       Convert the result of the filter(...) call to a list; see calls to
    #       filter(...) above. Store result rows in variable filteredData.
    # 5b.   Set useless to discard target attributes starting with 't' except
    #       for 'twavetype' in usefulHeader as in PARSON 3.
    # 5c.   Use set subtraction from usefulHeader to compute useful.
    # 5d.   Call project on usefulHeader, useless, and filteredData,
    #       storing its result in wavetypeMinAttrHdr, discardme, and
    #       wavetypeMinAttrData.
    # 5e.   Call extractForSklearn on wavetypeMinAttrHdr, wavetypeMinAttrData
    #       for target class 'twavetype', storing results in local variables --
    #       nontargetHdr, targetTrain, targetTest, nontargetTrain,
    #       nontargetTest, classLabels 
    # 5f.   For each classifier, classname pair in (CLASSIFIERS[0],) only,
    # 5g.       Invoke yield() as in PARSON 3 using the data extracted in
    #           step 5e and the data name 'wavetypeFilter_' + str(dupval).
    
    for dupval in (1, 2, 3):
        # 5a. Filter rows based on `tduplication` value.
        filteredData = list(filter(lambda row: row[tduplicate_col] == dupval, usefulData))
        # 5b & 5c. Calculate useless attributes.
        useless = set(filter(lambda attr: attr.startswith('t') and attr != 'twavetype', usefulHeader))
        useful = set(usefulHeader) - useless
        # 5d. Project to retain useful attributes only.
        wavetypeMinAttrHdr, discardme, wavetypeMinAttrData = project(usefulHeader, useless, filteredData)
        # 5e. Extract data for scikit-learn.
        nontargetHdr, targetTrain, targetTest, nontargetTrain, nontargetTest, classLabels = \
            extractForSklearn(wavetypeMinAttrHdr, wavetypeMinAttrData, 'twavetype', isClassification=True)
        # 5f & 5g. Yield the classifier configuration for the filtered dataset.
        for classifier, classname in (CLASSIFIERS[0],):  # Only use the first classifier (decisionTreeEntropy).
            yield ([
                'classifier', f'wavetypeFilter_{dupval}', classname, classifier,
                nontargetTrain, targetTrain, nontargetTest, targetTest,
                nontargetHdr, 'twavetype', classLabels, feedbackList
            ])
            feedbackList.clear()
    # End of STUDENT 5

    # PARSON 4 (0%): Make a dataset with target tduplication converted from
    # numeric to nominal as in Weka's NumericToNominal filter because
    # tduplication is a discrete (non-continuous) categorical tagged value
    # driving signal synthesis, and run a decision tree against tduplication.
    useless = set(filter(lambda attr : attr.startswith('t')
            and attr != 'tduplication', usefulHeader))
    useful = set(usefulHeader) - useless
    duplicateAllHdr, discardme, duplicateAllData = project(usefulHeader,
        useless, usefulData)
    tduplicationCol = duplicateAllHdr.index('tduplication')
    for row in duplicateAllData:
        row[tduplicationCol] = str(int(row[tduplicationCol]))
    kappaList = getKappaCCsMAEsRMSEs(duplicateAllHdr, duplicateAllData,
        'tduplication', isClassification=True)
    traceFile.write(pformat(kappaList) + '\n')
    nontargetHdr, targetTrain, targetTest, nontargetTrain,              \
            nontargetTest, classLabels                                  \
        = extractForSklearn(duplicateAllHdr, duplicateAllData, 'tduplication',
            isClassification=True)
    feedbackList.clear()
    for classifier, classname in (CLASSIFIERS[0],):
        yield(['classifier', 'duplicateAllAttr', classname, classifier,
            nontargetTrain, targetTrain, nontargetTest, targetTest,
            nontargetHdr, 'tduplication', classLabels, feedbackList])
        feedbackList.clear()
    # End of PARSON 4

    # REGRESSION:

    #  PARSON 5 (0%) Run a series of regressions to predict tgain.
    # We will go over these in class.
    useless = set(filter(lambda attr : attr.startswith('t')
            and attr != 'tgain', usefulHeader))
    useful = set(usefulHeader) - useless
    gainAllHdr, discardme, gainAllData = project(usefulHeader, useless,
        usefulData)

    # Write ordered CC list to traceFile.
    CClist = getKappaCCsMAEsRMSEs(gainAllHdr, gainAllData,
        'tgain', isClassification=False)
    traceFile.write(pformat(CClist) + '\n')

    useful = {'tgain', CClist[1][-1]}   # non-target attr for highest CC
    useless = set(gainAllHdr) - useful
    gain0Hdr, discardme, gain0Data = project(gainAllHdr, useless,
        gainAllData)
    nontargetHdr, targetTrain, targetTest, nontargetTrain,              \
            nontargetTest, classLabels                                  \
        = extractForSklearn(gain0Hdr, gain0Data, 'tgain',
            isClassification=False)

    # Apply linearRegression without value normalization.
    linearRegression = LinearRegression()
    feedbackList.clear()
    yield(['regressor', 'gain0attr', 'linearRegression', linearRegression,
        nontargetTrain, targetTrain, nontargetTest, targetTest,
        nontargetHdr, 'tgain', classLabels, feedbackList])

    normalize(gainAllHdr, gainAllData, 'tgain')
    # Check if normalization affects CCs:
    CClist = getKappaCCsMAEsRMSEs(gainAllHdr, gainAllData,
        'tgain', isClassification=False)
    traceFile.write(pformat(CClist) + '\n')

    useful = {'tgain', CClist[1][-1]}   # non-target attr for highest CC
    useless = set(gainAllHdr) - useful
    gain0Hdr, discardme, gain0Data = project(gainAllHdr, useless,
        gainAllData)
    nontargetHdr, targetTrain, targetTest, nontargetTrain,              \
            nontargetTest, classLabels                                  \
        = extractForSklearn(gain0Hdr, gain0Data, 'tgain',
            isClassification=False)
    feedbackList.clear()
    yield(['regressor', 'gain0attrNorm', 'linearRegression', linearRegression,
        nontargetTrain, targetTrain, nontargetTest, targetTest,
        nontargetHdr, 'tgain', classLabels, feedbackList])

    useful = {'tgain', CClist[2][-1]}   # non-target attr for second highest CC
    useless = set(gainAllHdr) - useful
    gain1Hdr, discardme, gain1Data = project(gainAllHdr, useless,
        gainAllData)
    nontargetHdr, targetTrain, targetTest, nontargetTrain,              \
            nontargetTest, classLabels                                  \
        = extractForSklearn(gain1Hdr, gain1Data, 'tgain',
            isClassification=False)
    feedbackList.clear()
    yield(['regressor', 'gain1attrNorm', 'linearRegression', linearRegression,
        nontargetTrain, targetTrain, nontargetTest, targetTest,
        nontargetHdr, 'tgain', classLabels, feedbackList])
    # End of  PARSON 5

    REGRESSORS = [      # Used in STUDENT 6 below.
        (linearRegression, 'linearRegression'),
        (DecisionTreeRegressor(random_state=223523548),
            'decisionTreeRegressor')
    ]

    # PARSON 6 (0%) Run initial regressions for 'tfreq'
    useless = set(filter(lambda attr : attr.startswith('t')
            and attr != 'tfreq', usefulHeader))
    useful = set(usefulHeader) - useless
    freqAllHdr, discardme, freqAllData = project(usefulHeader, useless,
        usefulData)
    normalize(freqAllHdr, freqAllData, 'tfreq')
    CClist = getKappaCCsMAEsRMSEs(freqAllHdr, freqAllData,
        'tfreq', isClassification=False)
    traceFile.write(pformat(CClist) + '\n')
    nontargetHdr, targetTrain, targetTest, nontargetTrain,              \
            nontargetTest, classLabels                                  \
        = extractForSklearn(freqAllHdr, freqAllData, 'tfreq',
            isClassification=False)
    decisionTreeRegressorMaxCC = 0
    feedbackList.clear()
    for regressor, regressorname in REGRESSORS:
        yield(['regressor', 'freqAllDataNorm', regressorname, regressor,
            nontargetTrain, targetTrain, nontargetTest, targetTest,
            nontargetHdr, 'tfreq', classLabels, feedbackList])
        if regressorname == 'decisionTreeRegressor':
            decisionTreeRegressorMaxCC = feedbackList[0][0]
            # analyzeRegression in CSC523f24RegressAssn2_main.py returns the
            # following into feedbacklist[0]:
            #   (round(CC,6), round(MAE,6), round(math.sqrt(MSE),6),
                        # modeldepth)
        feedbackList.clear()
    # End PARSON 6

    # STUDENT 6 (10%): Appoximate MDL for 'tfreq' by tree leaf size.
    # Increase number of instances in DecisionTreeRegressor leaf nodes
    # until dropping below 90% of the highest CC for a tfreq model.
    # This is like STUDENT 4 for approaching MDL except that we
    # increase the number of values in the leaves of a decision tree
    # instead of explicitly constraining tree depth; increasing the
    # number of values in the leaves does reduce the depth.
    boundaryCC = round(decisionTreeRegressorMaxCC * 0.9,6)
    lastCC = decisionTreeRegressorMaxCC
    lastCount = 0
    # 6a. While lastCC is greater than or equal to boundaryCC:
    # 6b.       Add 50 to lastCount.
    # 6c.       Construct a DecisionTreeRegressor with random_state=223523548
    #           and min_samples_leaf=lastCount
    # 6d.       Clear the feedbackList. NOTE: analyzeRegression in
    #           CSC523f24RegressAssn2_main.py returns the following into
    #           feedbacklist[0]:
    #           (round(CC,6), round(MAE,6), round(math.sqrt(MSE),6),
    #               modeldepth)
    # 6e.       yield() a config 12-tuple for a regressor with data name
    #           'freqAllDataNorm', the untrained regressor constructed in 6c.
    #           a regressor name
    #               'decisionTreeEntropy_min_samples_leaf=' + str(lastCount)
    #           and target tfreq. See yield calls in PARSON 6.
    # 6f        Assign feedbackList[0][0] into lastCC.
    
    # 6a. While loop to adjust the minimum number of samples per leaf.
    while lastCC >= boundaryCC:
        # 6b. Increase lastCount by 50.
        lastCount += 50
        
        # 6c. Construct a DecisionTreeRegressor with min_samples_leaf=lastCount.
        treeRegressor = DecisionTreeRegressor(random_state=223523548, min_samples_leaf=lastCount)
        
        # 6d. Clear the feedback list.
        feedbackList.clear()
        
        # 6e. Yield the regressor configuration for `tfreq` with increased leaf size.
        yield ([
            'regressor', 'freqAllDataNorm', f'decisionTreeEntropy_min_samples_leaf={lastCount}',
            treeRegressor, nontargetTrain, targetTrain, nontargetTest, targetTest,
            nontargetHdr, 'tfreq', classLabels, feedbackList
        ])
        
        # 6f. Assign feedbackList[0][0] into lastCC.
        lastCC = feedbackList[0][0]
    # End of STUDENT 6

    traceFile.close()