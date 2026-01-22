# * /************************************************************/
# * Author:             Dale E. Parson and Arek Gebka
# * Creation Date:      October 13, 2024
# * Course:             CSC523 Advanced Scripting for Data Science
# * Professor Name:     Dr. Dale E. Parson
# * STUDENT Name:       Arek Gebka
# * Assignment:         3
# * Filename:           CSC523Fall2024TimeMIDI_main.py
# * Purpose:            Time series & clustering.
# * See: https://faculty.kutztown.edu/parson/fall2024/CSC558F24Assn2Handout.html
# * CLASSIFICATION:
# *     [kappa confusion_matrix depth]
# * https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
# * /************************************************************/

from arfflib_3_6 import wekaCorrelationCoefficent, kappa
import sys
import os
import math     # math.sqrt
from datetime import datetime   # needed for datetime.now() timing
import numpy as np
import copy
from pprint import pformat, pprint
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics import confusion_matrix
from scipy.stats import pearsonr # Continuous-valued correlation coefficient.
try:
    from scipy.stats import PearsonRConstantInputWarning
except:
    pass
from statistics import mean, median, pstdev, mode
from sklearn.tree import export_text # These 3 needed for printing trees
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB, CategoricalNB
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
# ERROR METRICS
# https://scikit-learn.org/stable/modules/classes.html#module-sklearn.metrics
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html
# https://docs.scipy.org/doc/scipy-0.15.1/reference/generated/scipy.stats.pearsonr.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.PearsonRConstantInputWarning.html

structureOutputFile = None  # opened in __main__ for ML model structures
summaryOutputFile = None  # opened in __main__ for ML timed model structures

__printSequenceNumber__ = 0
def printRegressionResults(dataName, regressorName,
    numberTrainingInstances, numberTestInstances, analyzeTimeDelta,
    correlationCoefficient, meanSquaredError, meanAbsoluteError,
    targetAttributeName, nontargetNames, regressor, model,
    tagStats, modelStats):
    '''
    Parson supplied this function, with calls supplying
    the parameters:
    1. dataName is the unique name of the training dataset that
        encodes any attribute derivation as a mnemonic string that
        identifies this data from any other data in the current run.
    2. regressorName example is like 'DummyRegressor(YOURARGS)',
       'DecisionTreeRegressor(YOURARGS'), etc., defined in 
       the generator module.
    3&4. numberTrainingInstances and numberTestInstances are self-
       explanatory.
    5. analyzeTimeDelta is found by saving datetime.now()'s return
       value in a local variable start at the start of analyzeRegression(),
       and then passing (datetime.now() - that variable) as this
       argument. It is used only to report search times to global
       structureOutputFile.
    6. correlationCoefficient is the arfflib_3_3.'s
       wekaCorrelationCoefficent(tagged tnoign, predicted)
       within analyzeRegression. scipy.stats.pearsonr() chokes
       on constant-valued targets from DummyRegressor.
    7. meanSquaredError is the metrics.mean_squared_error().
    8. meanAbsoluteError is the metrics.mean_absolute_error().
    9. targetAttributeName is the name of the target attribute.
    10. nontargetNames are the non-target labels from analyzeClassification()'s
       nontargetNames parameters.
    11. regressor is the actual regressor for it has been trained
       (regressor.fit() has completed), used to print regressor structure
       where appropriate.
    12. model is the learned model returned by regressor.fit(...).
    13 & 14. tagStats and modelStats are each a list of
        [min, max, mean, median, pstdev] for the tagged target attributes
        and predicted target attributes contriburing to correlationCoefficient,
        meanSquaredError, and meanAbsoluteError.
    9/13/2024 added return of either a 3-tuple:
        Return value of classification is (kappa, confusion_matrix, treedepth),
            kappa is rounded to 6 places, confusion_matrix from sklearn,
            treedepth is depth of a decision tree or None for non-tree model.
            sklearn.metrics import confusion_matrix
      OR
        Return value is the 4-tuple (CC, MAE, RMSE, modeldepth)
            CC is correlation coefficient rounded to 6 places
            MAE is Mean Absolure Error rounded to 6 places
            RMSE is root mean squared error rounded to 6 places
            modeldepth is depth for a decision tree, number of coefficients
            for a linear expression with positional correspondence to non-target
            attribute names, or None when not a tree or linear expression.
    '''
    global __printSequenceNumber__
    __printSequenceNumber__ += 1
    if '/' in dataName:         # Path to an ARFF or CSV file name.
        dataName = dataName.split('/')
        dataName = dataName[-1].strip() # basename
    modeldepth = None
    border = '*******************************************************'
    # print(border)
    summaryOutputFile.write(border + '\n')
    CC = (("%.6f" % correlationCoefficient)
        if (isinstance(correlationCoefficient,float)
            or isinstance(correlationCoefficient,int)) else "None")
    rootMeanSquaredError = math.sqrt(meanSquaredError) # reported by Weka
    # print("DATA " + str(__printSequenceNumber__),
    summaryOutputFile.write(  # "TIME " + str(analyzeTimeDelta) + ' ' +
        "DATA " + str(__printSequenceNumber__)
        + " " + dataName + " REGRESSOR "
        + regressorName + " TRAIN # " + str(numberTrainingInstances)
        + " TEST # " + str(numberTestInstances) 
        + " CC " + str(CC)
        + " RMSQE " + ("%.6f" % rootMeanSquaredError)
        + " MABSE " + ("%.6f" % meanAbsoluteError)
        + " AMN " + ("%.2f" % tagStats[0])
        + " PMN " + ("%.2f" % modelStats[0])
        + " AMX " + ("%.2f" % tagStats[1])
        + " PMX " + ("%.2f" % modelStats[1])
        + " AVG " + ("%.2f" % tagStats[2])
        + " PVG " + ("%.2f" % modelStats[2])
        + " AMD " + ("%.2f" % tagStats[3])
        + " PMD " + ("%.2f" % modelStats[3])
        + " ASD " + ("%.2f" % tagStats[4])
        + " PSD " + ("%.2f" % modelStats[4])
        + '\n')
    summaryOutputFile.write("ATTRIBUTES FOR DATA "
        + str(__printSequenceNumber__) + ' ' + str(nontargetNames)
        + " -> " + str(targetAttributeName) + '\n') 
    structureOutputFile.write(border + '\n')
    structureOutputFile.write("TIME " + str(analyzeTimeDelta)
        + " DATA " + str(__printSequenceNumber__)
        + " " + dataName + " REGRESSOR "
        + regressorName + " TRAIN # " + str(numberTrainingInstances)
        + " TEST # " + str(numberTestInstances) 
        + " CC " + str(CC)
        + " RMSQE " + ("%.6f" % rootMeanSquaredError)
        + " MABSE " + ("%.6f" % meanAbsoluteError)
        + " AMN " + ("%.2f" % tagStats[0])
        + " PMN " + ("%.2f" % modelStats[0])
        + " AMX " + ("%.2f" % tagStats[1])
        + " PMX " + ("%.2f" % modelStats[1])
        + " AVG " + ("%.2f" % tagStats[2])
        + " PVG " + ("%.2f" % modelStats[2])
        + " AMD " + ("%.2f" % tagStats[3])
        + " PMD " + ("%.2f" % modelStats[3])
        + " ASD " + ("%.2f" % tagStats[4])
        + " PSD " + ("%.2f" % modelStats[4])
        + '\n')
    summaryOutputFile.write(border + '\n')
    # The rest is coefficient & tree plotting that works only for
    # LinearRegression and trees.
    try:
        coef = model.coef_
        modeldepth = len(coef)
        structureOutputFile.write('linear formula length = '
            + str(modeldepth) + '\n')
        structureOutputFile.write(targetAttributeName + ' = \n')
        for i in range(0, len(coef)):
            structureOutputFile.write('    ')
            if i > 0:
                structureOutputFile.write('+ ')
            if i < len(nontargetNames):
                structureOutputFile.write(("%.12f" % coef[i]) + ' * '
                    + nontargetNames[i] + '\n')
            else:
                structureOutputFile.write(("%.12f" % coef[i]) + '\n')
        structureOutputFile.write('    + ' + ("%.12f" % regressor.intercept_)
            + '\n')
    except Exception as nocoef:   # not a LinearRegression
        # print("DEBUG nocoef", nocoef)
        pass
    try:
        treestructure = export_text(model,feature_names=nontargetNames,
            show_weights=False, max_depth=1000)
        modeldepth = 0
        for line in treestructure.split('\n'):
            modeldepth = max(modeldepth, line.count('|'))
        modeldepth -=  1 # sklearn doesn't count the leaves.
        # sklearn.tree.export_text
        structureOutputFile.write(str(treestructure.count('\n'))
            + ' LINES IN REGRESSOR TREE, TREE DEPTH = '
            + str(modeldepth) + '\n')
        structureOutputFile.write(targetAttributeName + ' = \n')
        structureOutputFile.write(treestructure)
    except Exception as notree:
        if isinstance(model, DecisionTreeRegressor): # flaky data
            print("ERROR IN PRINTING TREE", notree)
        pass
    try:
        if isinstance(model, RandomForestRegressor):
            treelist = model.estimators_
            if len(treelist) <= 10:
                for t in treelist:
                    treestructure = export_text(t,feature_names=nontargetNames,
                        show_weights=False, max_depth=1000)
                    modeldepth = 0
                    for line in treestructure.split('\n'):
                        modeldepth = max(modeldepth, line.count('|'))
                    modeldepth -=  1 # sklearn doesn't count the leaves.
                    # sklearn.tree.export_text
                    structureOutputFile.write(str(treestructure.count('\n'))
                        + ' LINES IN REGRESSOR TREE, TREE DEPTH = '
                        + str(modeldepth) + '\n')
                    structureOutputFile.write(targetAttributeName + ' = \n')
                    structureOutputFile.write(treestructure)
    except Exception as notree:
        if isinstance(model, RandomForestRegressor): # flaky data
            print("ERROR IN PRINTING TREE", notree)
        pass
#   try:
#       probtable = model.class_prior_
#       structureOutputFile.write(targetName + ' = \n')
#       structureOutputFile.write(str(probtable) + '\n')
#   except Exception as noprior:
#       if isinstance(model, GaussianNB):
#           print("ERROR IN PRINTING GaussianNB table", noprior)
#       pass
    return modeldepth

def analyzeRegression(dataName, regressorName, regressor,
    nontargetDATAtrain, targetDATAtrain,
    nontargetDATAtest, targetDATAtest,
    nontargetNames, targetName):
    '''
    The workhorse of machine learning that takes a dataset + regressor
    combination, learns & tests the correlations, and calls
    printRegressionResults() to output results to sys.stdout (standard output)
    and structureOutputFile in a predefined order for text diffing.
    dataName is the unique name of the training dataset that
        encodes any attribute derivation as a mnemonic string that
        identifies this data from any other data in the current run.
    regressorName example is like 'DummyRegressor(YOURARGS)',
        'DecisionTreeRegressor(YOURARGS)', etc., defined in global
        list REGRESSORLIST, which is set above function analyze().
    regressor is the actual regressor object that has been .fit().
    nontargetDATAtrain is the training data without the target attribute.
    targetDATAtrain is the raveled training column with only the target
        attribute, as a list positionally parallel to nontargetDATAtrain.
    nontargetDATAtest is the test data without the target attribute.
    targetDATAtest is the raveled test column with only the target
        attribute, as a list positionally parallel to nontargetDATAtest.
    nontargetNames give the names for all attributes in
        the dataset except targetName.
    targetName is the parameter bound to 'tnoign' target attribute name.
    Return value is the 4-tuple (CC, MAE, RMSE, modeldepth)
        CC is correlation coefficient rounded to 6 places
        MAE is Mean Absolure Error rounded to 6 places
        RMSE is root mean squared error rounded to 6 places
        modeldepth is depth for a decision tree, number of coefficients
        for a linear expression with positional correspondence to non-target
        attribute names, or None when not a tree or linear expression.
    '''
    startTime = datetime.now()

    # Train (fit()) the regressor to the training data
    # and training tags.
    model = regressor.fit(nontargetDATAtrain, targetDATAtrain)

    # TEST (.predict()) THE TEST DATASET
    # AGAINST THE TRAINED MODEL.
    predictTargetValues = regressor.predict(nontargetDATAtest) # TESTING!

    # Invoke, on separate command lines,
    # mean_squared_error() and mean_absolute_error() from sklearn.metrics,
    # and wekaCorrelationCoefficent(), as imported from arfflib_3_3,
    # each returning its result as a float value.
    # Each takes two arguments, the expected test data target values as
    # passed in an argument to analyzeRegression(), and the predicted
    # target values as returned by predict().

    # Then call printRegressionResults() with the correct
    # arguments, to print the results for this data-regressor pair.
    # printRegressionResults's analyzeTimeDelta parameter is
    # (datetime.now() - startTime).
    # https://scikit-learn.org/stable/modules/classes.html#module-sklearn.metrics
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html
    MSE = mean_squared_error(targetDATAtest, predictTargetValues)
    MAE = mean_absolute_error(targetDATAtest, predictTargetValues)
    CC = wekaCorrelationCoefficent(targetDATAtest,
            predictTargetValues)
    targetDATAtestStats = [
        round(min(targetDATAtest),2),
        round(max(targetDATAtest),2),
        round(mean(targetDATAtest),2),
        round(median(targetDATAtest),2),
        round(pstdev(targetDATAtest),2)
    ]
    predictTargetValuesStats = [
        round(min(predictTargetValues),2),
        round(max(predictTargetValues),2),
        round(mean(predictTargetValues),2),
        round(median(predictTargetValues),2),
        round(pstdev(predictTargetValues),2)
    ]
    # print("DEBUG CC", CC, type(CC)) # , type(targetDATAtest), type(predictTargetValues), targetDATAtest, predictTargetValues) ; # sys.stdout.flush()

    modeldepth = printRegressionResults(dataName, regressorName,
        len(nontargetDATAtrain), len(nontargetDATAtest),
        (datetime.now() - startTime),
        CC, MSE, MAE, targetName, nontargetNames, regressor, model,
            targetDATAtestStats, predictTargetValuesStats)
    return (round(CC,6), round(MAE,6), round(math.sqrt(MSE),6), modeldepth)

def printClassificationResults(dataName, classifierName,
    numberTrainingInstances, numberTestInstances,
    numberCorrect, percentCorrect, kappaValue,
    classLabels, nonclassNames, confusionMatrix, classifier, targetName,
    model):
    '''
    Parameters:
    1. dataName is unique name for dataset.
    2. classifierName example is like 'DummyClassifier(YOURARGS)',
       'DecisionTreeClassifier(YOURARGS', etc., defined in global
       list CLASSIFIERLIST, which is set above function analyze().
    3. numberTrainingInstances and numberTestInstances are self-
       explanatory.
    4. numberCorrect, percentCorrect, kappaValue are values
       returned by module arfflib_3_3 function kappa(),
       see your assignment 2.
    5. classLabels are the target-attribute labels from analyzeClassification()'s
       classValueSet parameter.
    6. nonclassNames are the non-target-attribute labels from
       analyzeClassification()'s nonTargetNames parameters.
    7. confusionMatrix is the confusion matrix from this test,
       see ~parson/DataMine/CSC523f23TimeSeriesAssn4_main.py's
       call to sklearn.metric's confusion_matrix function, see
       ~parson/DataMine/CSC523f23TimeSeriesAssn4_main.py.
    8. classifier is the actual classifier for it has been trainined
       (classifier.fit() has completed), used to print a JPEG
       decision Tree where appropriate.
    9. targetName is the target attribute's name
    10. model is the learned model returned by classifier.fit(...).
    9/13/2024: Returns treedepth or None when model is not a tree.
    '''
    global __printSequenceNumber__
    __printSequenceNumber__ += 1
    if '/' in dataName:
        dataName = dataName.split('/')
        dataName = dataName[-1].strip() # basename
    border = '*******************************************************'
    # print(border)
    summaryOutputFile.write(border + '\n')
    # Do the single line print, then labels & confusion matrix.
    # A single line, while long, makes sorting on kappa & egrep better.
#   print("DATA " + str(__printSequenceNumber__),
#       dataName, "CLASSIFIER", classifierName,
#       "TRAIN #", numberTrainingInstances, "TEST #", numberTestInstances,
#       "Correct", numberCorrect, "%correct", "%.6f" % percentCorrect,
#       "kappa", "%.6f" % kappaValue)
    summaryOutputFile.write("DATA " + str(__printSequenceNumber__)
        + " " + dataName + " " + "CLASSIFIER "
        + classifierName + " TRAIN # " + str(numberTrainingInstances)
        + " TEST # " + str(numberTestInstances) 
        + " kappa " + ("%.6f" % kappaValue)
        + " Correct " + str(numberCorrect)
        + " %correct " + ("%.6f" % percentCorrect) + '\n')
    summaryOutputFile.write("ATTRIBUTES FOR DATA "
        + str(__printSequenceNumber__) + str(nonclassNames)
        + " -> " + str(targetName) + '\n') 
    structureOutputFile.write(border + '\n')
    structureOutputFile.write("DATA " + str(__printSequenceNumber__)
        + " " + dataName + " " + "CLASSIFIER "
        + classifierName + " TRAIN # " + str(numberTrainingInstances)
        + " TEST # " + str(numberTestInstances) 
        + " kappa " + ("%.6f" % kappaValue) 
        + " Correct " + str(numberCorrect)
        + " %correct " + ("%.6f" % percentCorrect) + '\n')
    # TODO: confusionMatrix output inspired by R. Elwards formatting
    # np.arrays do not work well with pformat so: microsurgery
    # Parson's tweaks are to restrict output width as much as possible
    # Added 9/13/2024 return treedepth, None when not a tree
    treedepth = None
    if classLabels!= None:
        labels = [['C' + str(i) + ': '+ str(classLabels[i])] # C is class
            for i in range(0,len(classLabels))]
        summaryOutputFile.write(
            "class labels, Cn for Class, An for Actual, Pn for Predicted\n"
            + pformat(labels,indent=0) + '\n\n')
        matrix = [['P' + str(i) for i in range(0,len(classLabels))]]
        strlen = len('P' + str(len(classLabels)-1))
        for i in range(0, len(confusionMatrix)):
            row = []
            for j in range(0, len(confusionMatrix[i])):
                row.append(str(confusionMatrix[i][j]))
                strlen = max(strlen, len(row[-1]))
            row.append('A' + str(i))
            matrix.append(row)
        strlen += 1 # Add a space in front of the longest entries.
        for i in range(0, len(matrix)):
            for j in range(0, len(matrix[i])):
                prefixlen = strlen - len(matrix[i][j])
                matrix[i][j] = (' ' * prefixlen) + matrix[i][j]
        for row in matrix:
            for col in row:
                summaryOutputFile.write(col)
            summaryOutputFile.write('\n')
    else:
        summaryOutputFile.write("class labels=None" + '\n')
    try:
        treestructure = export_text(model,feature_names=nonclassNames,
            show_weights=False, max_depth=1000)
        # sklearn.tree.export_text
        treedepth = 0
        for line in treestructure.split('\n'):
            treedepth = max(treedepth, line.count('|'))
        treedepth -=  1 # sklearn doesn't count the leaves.
        structureOutputFile.write(str(treestructure.count('\n'))
            + ' LINES IN CLASSIFIER TREE, DEPTH = ' + str(treedepth) + '\n')
        structureOutputFile.write(targetName + ' = \n')
        structureOutputFile.write(treestructure)
        # print("DEBUG SOMETREE")
        # structureOutputFile.write('DEBUG SOMETREE\n')
    except Exception as notree:
        if isinstance(model, DecisionTreeClassifier): # flaky data
            print("ERROR IN PRINTING TREE", notree)
        pass
    try:
        if isinstance(model, RandomForestClassifier):
            treelist = model.estimators_
            if len(treelist) <= 10:
                for t in treelist:
                    treestructure = export_text(t,feature_names=nontargetNames,
                        show_weights=False, max_depth=1000)
                    modeldepth = 0
                    for line in treestructure.split('\n'):
                        modeldepth = max(modeldepth, line.count('|'))
                    modeldepth -=  1 # sklearn doesn't count the leaves.
                    # sklearn.tree.export_text
                    structureOutputFile.write(str(treestructure.count('\n'))
                        + ' LINES IN REGRESSOR TREE, TREE DEPTH = '
                        + str(modeldepth) + '\n')
                    fixlabels = [(ix, str(classLabels[ix]))
                        for ix in range(0, len(classLabels))]
                    # fixlabels = [(ix, str(model.classes_))
                        # for ix in range(0, len(model.classes_))]
                    # structureOutputFile.write(targetName + ' [labels= '
                        # + str(fixlabels) + ']\n')
                    structureOutputFile.write(targetName + ' =\n')
                    structureOutputFile.write(treestructure)
    except Exception as notree:
        if isinstance(model, RandomForestClassifier): # flaky data
            print("ERROR IN PRINTING TREE", notree)
        pass
#   try:
#       probtable = model.class_prior_
#       structureOutputFile.write(targetName + ' = \n')
#       structureOutputFile.write(str(probtable) + '\n')
#   except Exception as noprior:
#       if isinstance(model, GaussianNB):
#           print("ERROR IN PRINTING GaussianNB table", noprior)
#       pass
    return treedepth

def analyzeClassification(dataName, classifierName, classifier,
    nontargetDATAtrain, targetDATAtrain,
    nontargetDATAtest, targetDATAtest, nontargetNames, targetName,
    targetValues=None):
    '''
    The workhorse of machine learning that takes a dataset + regressor
    combination, learns & tests the correlations, and calls
    printClassificationResults() to output results to sys.stdout
    and structureOutputFile in a predefined order for text diffing.
    dataName is the unique name of the training dataset that
        encodes any attribute derivation as a mnemonic string that
        identifies this data from any other data in the current run.
    classifierName example is like 'DummyClassifier(YOURARGS)',
        'DecisionTreeClassifier(YOURARGS)', etc.
    classifier is the actual classifier object that has been .fit().
    nontargetDATAtrain is the training data without the target attribute.
    targetDATAtrain is the raveled training column with only the target
        attribute, as a list positionally parallel to nontargetDATAtrain.
    nontargetDATAtest is the test data without the target attribute.
    targetDATAtest is the raveled test column with only the target
        attribute, as a list positionally parallel to nontargetDATAtest.
    nontargetNames give the names for all attributes in
        the dataset except targetName.
    targetName is the parameter bound to 'tnoign' target attribute name.
    targetValues is the option list of the nominal values for the target
        attribute for ordering the confustion matrix, None for default order.
    Return value is (kappa, confusion_matrix, treedepth),
        kappa is rounded to 6 places, confusion_matrix from sklearn,
        treedepth is depth of a decision tree or None for non-tree model.
        sklearn.metrics import confusion_matrix
    '''
    # Train (fit()) the classifier to the training data
    # and tags per assignment 2's call to regressor.fit using classfier.
    model = classifier.fit(nontargetDATAtrain, targetDATAtrain)

    # Per assignment 2 call to classifier.predict,
    # TEST (.predict()) THE TEST DATASET AGAINST THE TRAINED MODEL
    predictTargetValues = classifier.predict(nontargetDATAtest) # TESTING!

    # print("DEBUG Class targetDATAtrain", pformat(targetDATAtrain))
    # print("DEBUG Class predictTargetValues", pformat([v for v in predictTargetValues]))
    # sys.stdout.flush()

    # Extract confusion_matrix() and kappa():
    # EXTRACT ACCURACY (KAPPA) FOR NOMINAL CLASS PREDICTION
    # First call confusion_matrix() with the correct 3 arguments
    # to get the confusion matrix. For confusion_matrix()'s third,
    # label argument use: labels=classValueSet
    # Then use arfflib_3_3 kappa function to also get %correct, etc.

    # Then call printClassificationResults(), with the correct
    # arguments, to print the results for this data-classifier pair.
    matrix = confusion_matrix(targetDATAtest, predictTargetValues,
        labels=targetValues)

    kapp, percentcorrect, numberCorrect, percentincorrect, numberIncorrect = \
        kappa(matrix)

    treedepth = printClassificationResults(dataName, classifierName,
        len(targetDATAtrain), len(targetDATAtest), numberCorrect,
        percentcorrect, kapp, targetValues, nontargetNames, matrix,
        classifier, targetName, model)
    return (round(kapp,6), matrix, treedepth)

def analyzeCluster(dataName, clustererName, clusterer,
        allDataRows, 
        attributeNamesInOrderofDataRowsHeader,
        attributeNamesInOrderofPresentation,
        attributeReducersInOrderofPresentation):
    '''
    dataName is the caller's name of the dataset.
    clustererName is the string name of this clusterer.
    clusterer is the object from scikit-learn, e.g., a KMeans(...) object.
    allDataRows are rows of values in column order of their header:
    attributeNamesInOrderofDataRowsHeader holds the header for allDataRows.
    attributeNamesInOrderofPresentation gives their reordered names for
        presentation. If attributeNamesInOrderofDataRowsHeader ==
            attributeNamesInOrderofPresentation, there is no reordering.
    attributeReducersInOrderofPresentation is in same order as
        attributeNamesInOrderofPresentation, contains unary functions
        such as mean, median, mode, pstdev, or a custom function that
        takes a sequence of values and returns a scalar; mode works
        for strings; if you need rounding, pass a custom function.
    Return value is TwoDNestedTable that holds:
        ['CL'] + attributeNamesInOrderofPresentation in row[0] as header
        [clusterNumber] + DataRows in attributeNamesInOrderofPresentation
        Arguments into yield:
            attributeNamesInOrderofDataRowsHeader is header for allDataRows
            attributeNamesInOrderofPresentation is reorder of those ^^^
            attributeReducersInOrderofPresentation are unary functions such as
                mean, mode, median, etc. to be applied positionally
                according to attributeNamesInOrderofPresentation.
                These can be custom functions to select some type of centroid.
                They are for presentation.
    '''
    def mean6(values):
        return round(mean(values),6)

    if (attributeNamesInOrderofDataRowsHeader
            == attributeNamesInOrderofPresentation) or (
                attributeNamesInOrderofPresentation == None):
        newHeader = copy.deepcopy(attributeNamesInOrderofDataRowsHeader)
        newData = copy.deepcopy(allDataRows)
    else:
        if attributeNamesInOrderofPresentation and (
                len(attributeNamesInOrderofPresentation)
                    < len(attributeNamesInOrderofDataRowsHeader)):
            tail = list(filter(lambda attr
                : not attr in attributeNamesInOrderofPresentation,
                    attributeNamesInOrderofDataRowsHeader))
            attributeNamesInOrderofPresentation = copy.deepcopy(
                attributeNamesInOrderofPresentation) + tail
        newHeader = copy.deepcopy(attributeNamesInOrderofPresentation)
        outColumns = [attributeNamesInOrderofDataRowsHeader.index(colTitle)
            for colTitle in attributeNamesInOrderofPresentation]
        newData = []
        for oldrow in allDataRows:
            newrow = [oldrow[col] for col in outColumns]
            newData.append(newrow)
    newColumns = list(range(0, len(newHeader)))
    # scikit clusters choke on strings, so we need a reversable enumerator
    # print('DEBUG type', [type(cell) for cell in newData[0]])
    stringers = set(filter(lambda col : isinstance(newData[0][col],str), 
        newColumns))
    stringers = set([])
    for col in range(0,len(newData[0])):
        if isinstance(newData[0][col],str):
            stringers.add(col)
    # print('DEBUG stringers', stringers)
    # If input data mixes strings and numbers in a column, hell breaks loose.
    mapColStrToNum = {}
    mapColNumToStr = {}
    for col in stringers:
        setOfValues = set([])
        for row in newData:
            setOfValues.add(row[col])
        values = sorted(setOfValues)
        index = 0
        for v in values:
            mapColStrToNum[(col, v)] = index
            mapColNumToStr[(col, index)] = v
            index += 1
        for row in newData:
            row[col] = mapColStrToNum[(col, row[col])]
    # print('DEBUG len newData in main:', len(newData))
    clusterResult = clusterer.fit_predict(X=newData, y=None)
    # clusterResult[ix] has cluster number for each newData[ix].
    # Patch nominal strings back in before reducing.
    for row in newData:
        for col in stringers:
            key = (col, row[col])
            row[col] = mapColNumToStr[key]
    clusterNums = sorted(set([num for num in clusterResult]))
    outTable = [[[] for col in newColumns] for row in clusterNums]
    # ^^^ starts off collecting values into cell lists before reducing
    # unknown cluster of -1 messes up indexing, so map them:
    clusterToOutRowix = {}
    outrowix = 0
    for cn in clusterNums:
        clusterToOutRowix[cn] = outrowix
        outrowix += 1
    for clix in range(0, len(clusterResult)):
        cn = clusterResult[clix]
        outrowix = clusterToOutRowix[cn]
        for col in range(0, len(newData[clix])):
            outTable[outrowix][col].append(newData[clix][col])
    # REDUCE TABLE LISTS OF VALUES TO SCALARS:
    if attributeReducersInOrderofPresentation and (
        len(attributeReducersInOrderofPresentation) == len(newHeader)):
        newReducers = copy.copy(attributeReducersInOrderofPresentation)
    else:
        if attributeReducersInOrderofPresentation and (
            len(attributeReducersInOrderofPresentation) == 2):
            #  2-tuple (reduceNums, reduceText)
            tmpReducers = [attributeReducersInOrderofPresentation[0]
                for i in range(0, len(newHeader))]
            for col in stringers:
                tmpReducers[col] = attributeReducersInOrderofPresentation[1]
        else:
            tmpReducers = [mean6 for i in range(0, len(newHeader))]
            for col in stringers:
                tmpReducers[col] = mode
        newReducers = tmpReducers
    for cn in clusterNums:
        outrowix = clusterToOutRowix[cn]
        for col in range(0, len(newHeader)):
            outTable[outrowix][col] = newReducers[col](outTable[outrowix][col])
    if 'CL' in newHeader:
        newHeader.insert(0, '_')
    else:
        newHeader.insert(0, 'CL')
    for cn in clusterNums:
        outrowix = clusterToOutRowix[cn]
        outTable[outrowix].insert(0, int(cn))
    printClusterResults(dataName, clustererName,
        len(newData), newHeader, outTable)
    return outTable

def printClusterResults(dataName, clustererName,
            numberDataInstances, attrNames, outTable):
    '''
    Parameters:
    1. dataName is unique name for dataset.
    2. clustererName example is like 'Kmeans(YOURARGS)',
    3. numberDataInstances is number of instances being clustered.
    4. attrNames is holds names of attributes.
    5. outTable is:
        ['CL'] + attributeNamesInOrderofPresentation in row[0] as header
        [clusterNumber] + DataRows in attributeNamesInOrderofPresentation

    '''
    global __printSequenceNumber__
    __printSequenceNumber__ += 1
    if '/' in dataName:
        dataName = dataName.split('/')
        dataName = dataName[-1].strip() # basename
    border = '*******************************************************'
    # print(border)
    summaryOutputFile.write(border + '\n')
    summaryOutputFile.write("DATA " + str(__printSequenceNumber__)
        + " " + dataName + " " + "CLUSTERER "
        + clustererName + " INSTANCES # " + str(numberDataInstances)
        + '\n')
    summaryOutputFile.write(str(attrNames) + '\n')
    summaryOutputFile.write(pformat(outTable) + '\n')
    structureOutputFile.write(border + '\n')
    structureOutputFile.write("DATA " + str(__printSequenceNumber__)
        + " " + dataName + " " + "CLUSTERER "
        + clustererName + " INSTANCES # " + str(numberDataInstances)
        + '\n')
    structureOutputFile.write(str(attrNames) + '\n')
    structureOutputFile.write(pformat(outTable) + '\n')

__usage__ =     \
    "USAGE: python CSC523Fall2024TimeMIDI_main.py TRACEFILE.txt MODELDETAILED.txt MODELSUMMARY.txt GENERATOR_MODULENAME INFILE0 INFILE1 OUTFILE0 OUTFILE1"
if __name__ == '__main__':
    '''
    1. Verify command line arguments.
    2. Exec import the generate function from MODULENAME.
    3. Open MODELPRINTOUT.txt into structureOutputFile for detailed trace.
    4. Iterate of generator's 12-tuple returned from it by yield.
    4a. Test that dataName + '_' + classifierName composite key is unique.
    4b. Call analyzeRegression or analyzeClassification
        with generator's arguments.
    4c. Save returned accuracy in generator's accuracyList
        if it is non-None.
FORMAT FOR CONFIG LIST TO yield() TO _main,
  extract_stack() passed via yield for error messages:

CLASSFIERS:
configTable = [ # list of 13-tuples
      ['classifier', dataName, classifierName, classifierObject,
      nontargetDATAtrain, targetDATAtrain,
      nontargetDATAtest, targetDATAtest,
      nontargetNames, targetATTRname, classifierLabels,
      feedbackList, extract_stack()]
  ]
  feedbackList comes back as [(kappa, confusion_matrix, treedepth)]

      after being cleared.
REGRESSORS:
configTable = [ # list of 13-tuples
      ['regressor', dataName, regressorName, regressorObject,
      nontargetDATAtrain, targetDATAtrain,
      nontargetDATAtest, targetDATAtest,
      nontargetNames, targetATTRname, IGNORED,
      feedbackList, extract_stack()]
  ]
  feedbackList comes back as [(CC, MAE, RMSE, modeldepth)]
      after being cleared.
      CC is correlation coefficient rounded to 6 places
      MAE is Mean Absolure Error rounded to 6 places
      RMSE is root mean squared error rounded to 6 places
      modeldepth is depth for a decision tree, number of coefficients
      for a linear expression with positional correspondence to non-target
      attribute names, or None when not a tree or linear expression.

CLUSTERERS:
configTable = [ # list of 13-tuples
      ['cluster', dataName, clustererName, clusterObject,
      allDataRows, attributeNamesInOrderofDataRowsHeader,
      attributeNamesInOrderofPresentation, IGNORED,
      attributeReducersInOrderofPresentation, IGNORED, IGNORED,
      feedbackList, extract_stack()]
  ]
  feedbackList comes back as [TwoDNestedTable]
      after being cleared.
  TwoDNestedTable holds:
      ['CL'] + attributeNamesInOrderofPresentation in row[0] as header
      [clusterNumber] + DataRows in attributeNamesInOrderofPresentation
      Arguments into yield:
          attributeNamesInOrderofDataRowsHeader is header for allDataRows
          attributeNamesInOrderofPresentation is reorder of those ^^^
            ^^^^^ None defaults to attributeNamesInOrderofDataRowsHeader.
            ^^^^^ A subset of attribute names puts them first.
          attributeReducersInOrderofPresentation are unary functions such as
              mean, mode, median, etc. to be applied positionally
              according to attributeNamesInOrderofPresentation.
              These can be custom functions to select some type of centroid.
              They are for presentation.
                An argument of 2-tuple (reduceNums, reduceText) applies
                    reduceNums to numeric columns and reduceText to nominals.
                None signifies (round(mean(),6, mode) for numbers and text.
    '''
    if len(sys.argv) != 9:
        sys.stderr.write(__usage__ + '\n')
        sys.exit(1)
    command = 'from ' + sys.argv[4] + ' import generate'
    exec(command)
    generator = generate(sys.argv[1], sys.argv[5:])
    structureOutputFile = open(sys.argv[2], 'w', newline='');
    summaryOutputFile = open(sys.argv[3], 'w', newline='')
    dataModelKeyCheck = {}
    dataModelKeyPosition = -1
    for modelType, dataName, regressorName, regressor,                         \
        nontargetDATAtrain, targetDATAtrain,                        \
        nontargetDATAtest, targetDATAtest,                          \
        nontargetNames, targetATTR, classifierLabels, accuracyList,\
            stackTrace in generator:
        try:    # STUDENT ADDED THIS AS A DEBUGGING AID
            # print(dataName)
            if isinstance(accuracyList,list):
                accuracyList.clear()
            dataModelKeyPosition += 1
            compositeKey = dataName + '_' + regressorName
            if compositeKey in dataModelKeyCheck.keys():
                # Retain unique ID for debugging & result simplication.
                raise ValueError('ERROR, duplicate dataName_regressorName: '
                    + compositeKey + '\n' + str(stackTrace))
            dataModelKeyCheck[compositeKey] = dataModelKeyPosition
            if modelType == 'regressor':
                if not (isinstance(targetDATAtrain[0],float)
                    or isinstance(targetDATAtrain[0],int)):
                    raise ValueError('ERROR, target training data not numeric '
                        + str(targetDATAtrain[0]) + ' '
                        + str(type(targetDATAtrain[0])) + '\n'
                        + str(stackTrace))
                if not (isinstance(targetDATAtest[0],float)
                    or isinstance(targetDATAtest[0],int)):
                    raise ValueError('ERROR, target testing data not numeric '
                        + str(targetDATAtest[0]) + ' '
                        + str(type(targetDATAtest[0])) + '\n'
                        + str(stackTrace))
                accuracy = analyzeRegression(
                    dataName, regressorName, regressor,
                    nontargetDATAtrain, targetDATAtrain,
                    nontargetDATAtest, targetDATAtest,
                    nontargetNames, targetATTR)
            elif modelType == 'classifier':
                if not (isinstance(targetDATAtrain[0],str)):
                    raise ValueError('ERROR, target training data not string '
                        + str(targetDATAtrain[0]) + ' '
                        + str(type(targetDATAtrain[0])) + '\n'
                        + str(stackTrace))
                if not (isinstance(targetDATAtest[0],str)):
                    raise ValueError('ERROR, target testing data not string '
                        + str(targetDATAtest[0]) + ' '
                        + str(type(targetDATAtest[0])) + '\n'
                        + str(stackTrace))
                accuracy = analyzeClassification(
                    dataName, regressorName, regressor,
                    nontargetDATAtrain, targetDATAtrain,
                    nontargetDATAtest, targetDATAtest,
                    nontargetNames, targetATTR, classifierLabels)
            elif modelType == 'cluster':
                accuracy = analyzeCluster(dataName, regressorName, regressor,
                    allDataRows=nontargetDATAtrain, 
                    attributeNamesInOrderofDataRowsHeader=targetDATAtrain,
                    attributeNamesInOrderofPresentation=nontargetDATAtest,
                    attributeReducersInOrderofPresentation=nontargetNames)
            else:
                raise ValueError('ERROR, Unknown modelType: '
                    + str(modelType))
            if accuracyList != None:
                accuracyList.append(accuracy)
        except Exception as oops:
            sys.stderr.write("\nERROR TYPE " + str(type(oops)) + '\n'
                + str(oops)
                + '\n     modelType: ' + str(modelType)
                + '\n     dataName: ' + str(dataName)
                + '\n     regressorName: ' + str(regressorName)
                + '\n     regressor: ' + str(regressor)
                + '\n     len(nontargetDATAtrain): '
                    + str(len(nontargetDATAtrain))
                + '\n     len(targetDATAtrain): '
                    + str(len(targetDATAtrain))
                + '\n     len(nontargetDATAtest): '
                    + str(len(nontargetDATAtest))
                + '\n     len(targetDATAtest): '
                    + str(len(targetDATAtest))
                + '\n     targetATTR: ' + str(targetATTR)
                + '\n     classifierLabels:\n'
                + pformat(classifierLabels,indent=8)
                + '\n     nontargetNames:\n'
                + pformat(nontargetNames,indent=8) + '\n'
                + str(stackTrace) + '\n')
            sys.stderr.flush()
            sys.exit(1)
    structureOutputFile.close()
    summaryOutputFile.close()
