# /************************************************************/
# * Author:             Dale E. Parson
# * Student coauthor:   Arek Gebka
# * Major:              Computer Science
# * Creation Date:      November 12-26, 2024
# * Due Date:           Sunday December 15 11:59 PM via "make turnitin"
# * Course:             CSC523 Scripting for Data Science
# * Professor Name:     Dr. Dale E. Parson
# * Assignment:         5
# * Filename:           CSC523F24Regexp5.py
# * Purpose:            
# * Automates the classification and regression of data subsets
# * using WEKA machine learning models. It processes WEKA output files to
# * parse and generate metrics, supporting tasks like decision tree modeling,
# * linear regression, and clustering.
# /************************************************************/

# STUDENT 1 (4%)    Complete the above comment block.

# CSC523F24Regexp5.py derived from
# CSC558F24Assn2_Automated.py Automate classification and regression
# of CSC558 Fall 2024 Assignment 2 using command-line invocation of
# Weka 3.8.6 downloaded into Dr. Parson's ~parson account years ago.
# D. Parson 2024, uses arfflib_3_6.py most recent version as of 10/28/2024
# because why not?

# This is is a parallel implementation that uses coroutines to manage
# multiple children processes running in parallel instead of
# running children processes in sequence. For a given data subset it runs
# multiple different Weka ML models in parallel. Data subsets run sequentially,
# but Regressors for a given data subset run in parallel in separate processes.
#
# CLASSIFICATION: OneR, J48
# REGRESSION:
# Using LinearRegression, SimpleLinearRegression, and
# M5P with 500 node minimum per decision # keyed as "m5pNode10",
# also DecisionTable.
#
# Links to simple Unix command line invocation are broken.
# Maybe this is OK?
# https://waikato.github.io/weka-wiki/making_predictions/

# IMPORTS
import sys
import subprocess
import time
import csv
import os
import copy
import numpy as np
import re
from collections import namedtuple
from pprint import pprint, pformat
from arfflib_3_6 import readARFF, writeARFF, projectARFF, Normalize

__CONCURRENT_PROCESSES__ = 6        # Adjusted per platform or cmd line.

__usage__ =                                             \
    'python day_climate2raptor.py [ arff=ARFFFILE ] [ threads=THREADOUNT ] [ years=FIRST:LAST'

# Try to make this work at least on arya & Parson's home machines
p = subprocess.Popen('uname -n', shell=True, stdout=subprocess.PIPE,
    stderr=sys.stderr)
__HOSTNAME__ = p.stdout.readlines()[0].decode().strip()
p = subprocess.Popen('uname', shell=True, stdout=subprocess.PIPE,
    stderr=sys.stderr)
__OS__ = p.stdout.readlines()[0].decode().strip()
if __HOSTNAME__ == 'DESKTOP-14DQ9MR':   # Parson's home windows machine
    # WEKA_JAR = r'"c:\Program Files\Weka-3-8-5\weka.jar"'
    # Parson's home Windows PC
    # WEKA_JAR = r'"c:\Program Files\Weka-3-8-6\weka.jar"'
    WEKA_JAR = r'"c:\Program Files\Weka-3-8-6\weka.jar;c:\Users\parson\arpack_combined.jar;c:\Users\parson\mtj.jar;c:\Users\parson\core.jar"'
    # WEKA_JAR = r'"c:\Program Files\Weka-3-8-5\weka.jar;c:\Program Files\Weka-3-8-5\core.jar;c:\Program Files\Weka-3-8-5\mtj.jar;c:\Program Files\Weka-3-8-5\arpack_combined.jar"'  # Parson's home Windows PC
    # JVM = r'"c:\Program Files\Weka-3-8-6\jre\zulu17.32.13-ca-fx-jre17.0.2-win_x64\bin\java.exe"'
    JVM = 'java'
elif (__HOSTNAME__ == 'K120023GEMS'
    or __HOSTNAME__ == 'K120023GEMS.kutztown.edu'):     # arya new in 2024
    WEKA_JAR = '/home/kutztown.edu/parson/weka-3-8-6/weka.jar:/home/kutztown.edu/parson/weka-3-8-6/arpack_combined.jar:/home/kutztown.edu/parson/weka-3-8-6/mtj.jar:/home/kutztown.edu/parson/weka-3-8-6/core.jar'
    JVM = '/usr/bin/java'
    __CONCURRENT_PROCESSES__ = 12
elif __HOSTNAME__ == 'kupapcsit01':     # mcgonagall
    WEKA_JAR = '/home/kutztown.edu/parson/weka-3-8-6/weka.jar:/home/kutztown.edu/parson/weka-3-8-6/arpack_combined.jar:/home/kutztown.edu/parson/weka-3-8-6/mtj.jar:/home/kutztown.edu/parson/weka-3-8-6/core.jar'
    JVM = '/usr/bin/java'
    __CONCURRENT_PROCESSES__ = 12
elif __HOSTNAME__ == 'K120023GEMS.kutztown.edu':     # arya
    WEKA_JAR = '/home/kutztown.edu/parson/weka-3-8-6/weka.jar:/home/kutztown.edu/parson/weka-3-8-6/arpack_combined.jar:/home/kutztown.edu/parson/weka-3-8-6/mtj.jar:/home/kutztown.edu/parson/weka-3-8-6/core.jar'
    JVM = '/usr/bin/java'
    __CONCURRENT_PROCESSES__ = 12
elif __HOSTNAME__ == 'ku135515parson':
    WEKA_JAR = '/Applications/weka-3-8-5/weka.jar' # Parson's home Mac
    JVM = '/usr/bin/java'
elif __OS__ == 'Windows_NT' or __OS__ == 'CYGWIN_NT-10.0':
    # WEKA_JAR = r'"c:\Program Files\Weka-3-8-5\weka.jar"'
    WEKA_JAR = r'"c:\Program Files\Weka-3-8-6\weka.jar;c:\Users\parson\arpack_combined.jar;c:\Users\parson\mtj.jar;c:\Users\parson\core.jar"'
    JVM = 'java'
elif __OS__ == 'Linux' or __OS__ == 'linux':
    JVM = '/usr/bin/java'
    # WEKA_JAR = '/home/kutztown.edu/parson/weka-3-8-5/weka.jar' # mcgonagall
    WEKA_JAR = '/home/kutztown.edu/parson/weka-3-8-6/weka.jar:/home/kutztown.edu/parson/weka-3-8-6/arpack_combined.jar:/home/kutztown.edu/parson/weka-3-8-6/mtj.jar:/home/kutztown.edu/parson/weka-3-8-6/core.jar'
    __CONCURRENT_PROCESSES__ = 12
elif __OS__ == 'Darwin':    # old Mac
    WEKA_JAR = '/Applications/weka-3-8-5/weka.jar' # Parson's home Mac
    JVM = '/usr/bin/java'
else:
    WEKA_JAR = 'weka.jar'
    JVM = 'java'
WEKA_MEMORY = '-Xmx4000M' # 4 gig for this run, RandomForest exceeds 2 gig

__classifiers_regressors__ = ( # Each entry is a 2-tuple of 
    # (codename, WekaScheme), where Scheme is at top of classifier output, e.g.
    ('LinearRegression', 'weka.classifiers.functions.LinearRegression -S 0 -R 1.0E-8 -num-decimal-places 4', '-t', 'regress'),
    ('SimpleLinearRegression', 'weka.classifiers.functions.SimpleLinearRegression', '-t', 'regress'),
    ('M5P', 'weka.classifiers.trees.M5P -M 4.0 -num-decimal-places 4', '-t', 'regress'),
    ('M5PNode2500', 'weka.classifiers.trees.M5P -M 2500.0 -num-decimal-places 4', '-t', 'regress'),
    ('DecisionTableR', 'weka.classifiers.rules.DecisionTable -X 1 -R -S "weka.attributeSelection.BestFirst -D 1 -N 5"', '-t', 'regress'),
    ('DecisionTableC', 'weka.classifiers.rules.DecisionTable -X 1 -R -S "weka.attributeSelection.BestFirst -D 1 -N 5"', '-t', 'classify'),
    ('OneR', 'weka.classifiers.rules.OneR -B 6', '-t', 'classify'),
    ('J48', 'weka.classifiers.trees.J48 -C 0.25 -M 2', '-t', 'classify'),
    ('CfsSubsetEval', 'weka.attributeSelection.CfsSubsetEval -P 1 -E 1 -s "weka.attributeSelection.BestFirst -D 1 -N 5"', '-i', 'correlate'),
    ('CorrelationAttributeEval', 'weka.attributeSelection.CorrelationAttributeEval -s "weka.attributeSelection.Ranker -T -1.7976931348623157E308 -N -1"', '-i',
        'correlate'),
    ('KMeans_4', 'weka.clusterers.SimpleKMeans -init 0 -max-candidates 100 -periodic-pruning 10000 -min-density 2.0 -t1 -1.25 -t2 -1.0 -N 4 -A "weka.core.EuclideanDistance -R first-last" -I 500 -num-slots 1 -S 10', '-t', 'cluster'),
)

__classifiers_regressors_map__ = {}
for k, v, t, mdltype in __classifiers_regressors__:
    __classifiers_regressors_map__[k] = (v, t, mdltype)

__rawAnalysis__ = './rawAnalysis/'
__parsedAnalysis__ = './parsedAnalysis/'
__tempDataFiles__ = './tempDataFiles/'

__AbstractSyntaxTree__ = namedtuple('AST', ['ModelKey', 'ModelType',
    'TargetAttr', 'TrainingFile', 'TestingFile', 'NumTrain', 'NumTest',
    'ModelResults'])
__ClassifyResults__ = namedtuple('Classify', ['Target',
    'correct', 'incorrect',
    'kappa', 'MAE', 'RMSE', 'RAE', 'RRSE', 'Instances',
    'NumberLeavesRules', 'TreeSize', 'TreeDepth',
    'cmatrix', 'ModelText'])
# STUDENT 2 (16%) construct namedtuple __RegressResults__ using key
# 'Regress' and replacing 'correct' through 'kappa' in __ClassifyResults__
# with 'pearsonr'. Remaining fields same as __ClassifyResults__.
# See reffiles/t_inFreqType_tfreq_M5P.txt
__RegressResults__ = namedtuple('Regress', [
    'Target',
    'pearsonr',
    'MAE', 'RMSE', 'RAE', 'RRSE',
    'Instances',
    'NumberLeavesRules', 'TreeSize', 'TreeDepth',
    'ModelText'
])


# Making these module-global so as to compile them only once.
# Starts with ( or [, one or more not a ) or ], closing ) or ]:
__DecisionTableRuleLinePattern__ = re.compile(r'[(\[][^)\]]+[)\]]')
__numstring__ = r'(\d+\.?\d*)'
# Correctly Classified Instances        5399               99.9815 %
__CCIPattern__ = re.compile(
        r'Correctly Classified Instances\s+(\d+\.?\d*)\s+(\d+\.?\d*)\s+%')
# Incorrectly Classified Instances         1                0.0185 %
__ICIPattern__ = re.compile(
        r'Incorrectly Classified Instances\s+(\d+\.?\d*)\s+(\d+\.?\d*)\s+%')
# Kappa statistic                          0.9998
__kappaPattern__ = re.compile(r'Kappa statistic\s+(\d+\.?\d*)')
# Mean absolute error                      0.0001
__maePattern__ = re.compile(r'Mean absolute error\s+(\d+\.?\d*)')
# Root mean squared error                  0.0079
__rmsePattern__ = re.compile(r'Root mean squared error\s+(\d+\.?\d*)')
# Relative absolute error                  0.0222 %
__raePattern__ = re.compile(r'Relative absolute error\s+(\d+\.?\d*)\s+%')
# Root relative squared error              2.1082 %
__rrsePattern__ = re.compile(r'Root relative squared error\s+(\d+\.?\d*)\s+%')
# Total Number of Instances             5400     
__tniPattern__ = re.compile(r'Total Number of Instances\s+(\d+\.?\d*)')
# "Number of Leaves  :     9" OR "Number of rules: 212)"
__NumberLeavesRules__ = re.compile(r'Number of ((Leaves)|(Rules))[^\d]+(\d+)')
# Size of the tree :  17
__TreeSize__ = re.compile(r'Size of the tree[^\d]+(\d+)')
# Depth of tree: 5)
__TreeDepth__ = re.compile(r'Depth of tree[^\d]+(\d+)')

# STUDENT 3 (16%) Complete the following 2 regexps per example data lines.
# Use re.compile() similar to above, retain these variable names.
# Try them in https://pythex.org/ uasing these strings.
# Correlation coefficient                  0.9979
__PearsonrCC__ = re.compile(r'Correlation coefficient\s+(-?\d+\.?\d*)')
#      -0.0279 * freq13 +
#       0.0396 * ampl10 +
__LinRegTerm__ = re.compile(r'([+-]?\d+\.?\d*)\s*\*\s*[a-zA-Z_]\w*')

def __parseResults__(rawfilename, Target,
        ModelKey, ModelType, TrainingFile, TestingFile):
    # helper functions are nested to get access to above parameters and locals.
    # ModelType= 'classify' 'cluster' 'correlate' 'regress'
    rawfile = open(rawfilename, 'r')
    rawfiledata = rawfile.readlines()
    rawfile.close()
    index = -1  # index into rawfiledata
    line = None # line from rawfiledata
    modelDetails = '' # typically multi-line string holding parsed model text
    def advanceLine():
        nonlocal index
        nonlocal line
        index += 1
        if index >= len(rawfiledata):
            line = None
        else:
            line = rawfiledata[index]
    # Each of the following acts as a state machine that looks for
    # keywords at the Weka results output boundaries.
    def classify():
        # STUDENT: We are also running regress() through classify() because
        # those regression output files look a lot like classification files.
        nonlocal modelDetails
        NumberLeavesRules = 1 if ('LinearRegression' in ModelKey) else  0
        # ^^^ SimpleLinearRegression has 1.
        # LinearRegression adds this 1 for the constant at the bottom.
        TreeSize = None
        TreeDepth = None
        advanceLine()
        while not (('Options' in line) or ('Classifier model' in line)):
            advanceLine()
        modelDetails = line
        advanceLine()
        while (index < len(rawfiledata)) and not (line.startswith('Time')):
            # print('DEBUG classify loop 1') ; sys.stdout.flush()
            if line.strip():    # Not blank
                # STUDENT 4 (16%) Integrate ModelKey M5P, M5PNode2500,
                # LinearRegression,
                # SimpleLinearRegression, and DecisionTableR into here,
                # setting TreeDepth similar to J48 for M5P...,
                # NumberLeavesRules for all of those.
                # SimpleLinearRegression has NumberLeavesRules = 1,
                # LinearRegression uses __LinRegTerm__.search to
                # increment NumberLeavesRules similar to OneR.
                modelDetails += line
                if ModelKey == 'J48':
                    lc = line.count('|')
                    if lc:
                        if TreeDepth == None:
                            TreeDepth = lc
                        else:
                            TreeDepth = max(TreeDepth, lc)
                    else:
                        m = __NumberLeavesRules__.search(line)
                        if m:
                            NumberLeavesRules = int(m.group(4))
                        else:
                            m = __TreeSize__.search(line)
                            if m:
                                TreeSize = int(m.group(1))
                elif ModelKey == 'OneR' and ('->' in line):
                    NumberLeavesRules += 1
                elif (ModelKey == 'DecisionTableC'):
                    m = __NumberLeavesRules__.search(line)
                    if m:
                        NumberLeavesRules = int(m.group(4))
                elif ModelKey in ['M5P', 'M5PNode2500']:
                    lc = line.count('|')
                    if lc:
                        if TreeDepth is None:
                            TreeDepth = lc
                        else:
                            TreeDepth = max(TreeDepth, lc)
                    m = __NumberLeavesRules__.search(line)
                    if m:
                        NumberLeavesRules = int(m.group(4))
                elif ModelKey == 'LinearRegression':
                    match = __LinRegTerm__.findall(line)
                    if match:
                        NumberLeavesRules += len(match)
                elif ModelKey == 'SimpleLinearRegression':
                    NumberLeavesRules = 1
                elif ModelKey == 'DecisionTableR':
                    m = __NumberLeavesRules__.search(line)
                    if m:
                        NumberLeavesRules = int(m.group(4))
            advanceLine()
        correct = None ; incorrect = 0 ; kappa = None
        MAE = None          # mean absolute error
        RMSE = None         # root mean-squared error
        RAE = None          # root absolute error
        RRSE = None         # root relative squared error
        TNI = None          # total number of instances
        cmatrix = '\n'
        PearsonrCC = None   # correlation coeffcient
        while (index < len(rawfiledata)):
            # print('DEBUG classify loop 2') ; sys.stdout.flush()
            # may have 2 rounds for accuracy measures & confusion matrix
            # STUDENT 5 (16%) Also exit this while on 'Correlation coefficient'.
            while not ((index >= len(rawfiledata))
                    or ('Correctly Classified Instances' in line)
                    or ('Correlation coefficient' in line)):
                # print('DEBUG classify loop 3') ; sys.stdout.flush()
                advanceLine()
            wasMatch = False
            # STUDENT 6 (16%) Use __PearsonrCC__.search below to set PearsonrCC:
            while not ((index >= len(rawfiledata))
                    or ('Confusion Matrix' in line)):
                # print('DEBUG classify loop 4') ; sys.stdout.flush()
                m = __CCIPattern__.search(line)
                if m:
                    correct = int(m.group(1))
                    advanceLine()
                    wasMatch = True
                m = __ICIPattern__.search(line)
                if m:
                    incorrect = int(m.group(1))
                    advanceLine()
                    wasMatch = True
                m = __kappaPattern__.search(line)
                if m:
                    kappa = float(m.group(1))
                    advanceLine()
                    wasMatch = True
                m = __PearsonrCC__.search(line)
                if m:
                    PearsonrCC = float(m.group(1))  # Capture the correlation coefficient
                    advanceLine()
                    wasMatch = True
                m =  __maePattern__.search(line)
                if m:
                    MAE = float(m.group(1))
                    advanceLine()
                    wasMatch = True
                m = __rmsePattern__.search(line)
                if m:
                    RMSE = float(m.group(1))
                    advanceLine()
                    wasMatch = True
                m = __maePattern__.search(line)
                if m:
                    MAE = float(m.group(1))
                    advanceLine()
                    wasMatch = True
                m = __raePattern__.search(line)
                if m:
                    RAE = float(m.group(1))
                    advanceLine()
                    wasMatch = True
                m = __rrsePattern__.search(line)
                if m:
                    RRSE = float(m.group(1))
                    advanceLine()
                    wasMatch = True
                m = __tniPattern__.search(line)
                if m:
                    TNI = int(m.group(1))
                    advanceLine()
                    wasMatch = True
                if not wasMatch:
                    advanceLine()
                else:
                    wasMatch = False    # for the next round
            cmatrix = '\n'
            if line and 'Confusion Matrix' in line:
                # Fall out of inner while, should be at the confusion matrix.
                while ((index < len(rawfiledata))
                        and not line.startswith('Time')):
                    # print('DEBUG classify loop 5') ; sys.stdout.flush()
                    if line.strip():
                        cmatrix += line
                    advanceLine()
        if ModelType == 'classify':
            result = __ClassifyResults__(Target=Target,
                correct=correct, incorrect=incorrect,
                kappa=kappa, MAE=MAE, RMSE=RMSE, RAE=RAE, RRSE=RRSE,
                NumberLeavesRules=NumberLeavesRules,
                TreeSize=TreeSize, TreeDepth=TreeDepth,
                Instances=TNI, cmatrix=(cmatrix),
                ModelText=(modelDetails))
        # STUDENT 7 (16%) Set result by calling __RegressResults__(...)
        elif ModelType == 'regress':
            result = __RegressResults__(
                Target=Target,
                pearsonr=PearsonrCC,
                MAE=MAE,
                RMSE=RMSE,
                RAE=RAE,
                RRSE=RRSE,
                NumberLeavesRules=NumberLeavesRules,
                TreeSize=TreeSize,
                TreeDepth=TreeDepth,
                Instances=TNI,
                ModelText=(modelDetails)
            )
        else:
            raise ValueError('Invalid ModelType: ' + str(ModelType))
        return result
        # END OF classify()
    def cluster():
        return None
    def correlate():
        return None
    def regress():
        return classify()
    result = eval(ModelType + '()')
    return result


def runWeka(key, targetattr, feedbackList, nameOfTrainingDataFile,
        nameOfTestingDataFile=None):
    '''
    runWeka is a coroutine that configures a Weka command line
    using a classifier, regressor, or attribute evaluator
    and tests data in nameOfTrainingDataFile, with an optional
    external test data file nameOfTestingDataFile, starts a Weka process
    to run that train-test-printResults, and then yields back its caller
    to start anoter runWeka. When the caller invokes send(...) back
    into this coroutine, runWeka collects the results from the
    Weka output file.

    key is like 'LinearRegression' or 'REPTree' in above
    __classifiers_regressors__ table. key maps to a Weka
    classifier, regressor, or attribute evaluator command line.

    targetattr is the target attribute like HMtempC in attr

    feedbackList is a Python list that runWeka clears and later
    inserts-into the abstract syntax tree of parsing Weka's output results

    nameOfTrainingDataFile path to training .arff[.gz] or .csv[.gz] file.

    nameOfTestingDataFile optional testing .arff[.gz] or .csv[.gz] file.
    
    Starts Weka running and yields value of False.
    __next__() back into this completes the tail end of collecting &
    reporting results. Weka now writes into a tmp file "TARGETATTR_CLASSIFIERKEY.txt'
    in the current directory, instead of a pipe, to avoid pipe size
    blocking.

    scheme is Weka classifier e.g., 'weka.classifiers.trees.M5P -M 4.0 -num-decimal-places 4'
    wekaInputKey is "-t" for regressors and "-i" for attributeSelection
    '''
    scheme, wekaInputKey, modelType = __classifiers_regressors_map__[key]
    # Update -- some classifiers require the -t and -T file options to
    # appear just after the classifier path but before its arguments,
    # so am adding some surgery for that 4/23/2021. Parson
    # -t is for training file, -T for test file if there is one,
    # else 10-fold cross-validation
    lastdot = nameOfTrainingDataFile.rindex('.')
    nameOfTrainingDataFilePrefix = nameOfTrainingDataFile[0:lastdot]
    scheme = scheme.strip()
    wekaInputKey = ' ' + wekaInputKey + ' '
    schemeIndex = scheme.find(' ')
    if schemeIndex > -1:
        schemePrefix = scheme[0:schemeIndex].strip()
        schemeSuffix = scheme[schemeIndex:].strip()
        scheme = schemePrefix + wekaInputKey + nameOfTrainingDataFile + ' '
        if nameOfTestingDataFile:
            scheme += ' -T ' + nameOfTestingDataFile + ' '
        scheme += schemeSuffix
    elif nameOfTestingDataFile:
        scheme += wekaInputKey + nameOfTrainingDataFile + ' -T '        \
            + nameOfTestingDataFile + ' '
    else:
        scheme += wekaInputKey + nameOfTrainingDataFile
    cmdline = JVM + " " + WEKA_MEMORY + " -cp " + WEKA_JAR + " " + scheme
    startc = time.process_time()
    startr = time.time()
    textfile = nameOfTrainingDataFilePrefix + '_' + targetattr          \
        + '_' + key + '.txt'
    if '/' in textfile:
        dropSubdir = textfile.rindex('/')
        textfile = textfile[dropSubdir+1:]
    if nameOfTestingDataFile:
        if '/' in nameOfTestingDataFile:
            suffix = nameOfTestingDataFile.rfind('/')
            suffix = nameOfTestingDataFile[suffix+1:]
        else:
            suffix = nameOfTestingDataFile
        textfile = textfile.replace('.txt','') + '_T_'   \
            + suffix.replace('.gz','').replace(
                '.csv','').replace('.arff','') + '.txt'
    textfile = wekaInputKey.replace(' ','').replace('-','')     \
        + '_' + textfile    # Put t_ or i_ at the front.
    outfilename = __rawAnalysis__ + textfile
    # textfile for Weka output
    # Use file >, not pipe, to avoid pipe size limit and to avoid sync reads.
    # Use time for real & CPU times because start and end are discontinuous..
    cmdline = cmdline + ' >> '  + outfilename
    of = open(outfilename, 'w', newline='')
    of.write('ModelKey: ' + key + '\n')
    of.write('ModelType: ' + modelType + '\n')
    of.write('TargetAttr: ' + targetattr + '\n')
    of.write('TrainingFile: ' + str(nameOfTrainingDataFile) + '\n')
    of.write('TestingFile: ' + str(nameOfTestingDataFile) + '\n')
    of.write('CMD: ' + cmdline + '\n')
    of.close()
    p = subprocess.Popen(cmdline, shell=True)
        # stderr=sys.stderr)
    print("\nDEBUG cmdline started", cmdline)
    sys.stdout.flush()
    # Output to file instead  output = (p.stdout.read().decode('utf-8'))
    NumTrain = 0
    NumTest = 0
    # readARFF might be avoided in call to runWeka, skip for now
    tmpattrs, tmpdata = readARFF(str(nameOfTrainingDataFile))
    NumTrain = len(tmpdata)
    # print("DEBUG LEN ", nameOfTrainingDataFile, NumTrain)
    if nameOfTestingDataFile:
        tmpattrs, tmpdata = readARFF(str(nameOfTestingDataFile))
        NumTest = len(tmpdata)
    tmpattrs, tmpdata = (None, None)    # recover memory
    yield False             # Come back here when polled by __main__
    p.wait()
    print("DEBUG cmdline exited", cmdline, '\n\tabout to parse',
        outfilename, '\n')
    sys.stdout.flush()
    parsedResults = __parseResults__(outfilename, Target=targetattr,
         ModelKey=key, ModelType=modelType,
         TrainingFile=str(nameOfTrainingDataFile),
         TestingFile=str(nameOfTestingDataFile))
    print('DEBUG type(parsedResults)', type(parsedResults));sys.stdout.flush()
    ast = __AbstractSyntaxTree__(ModelKey=key, ModelType=modelType,
         TargetAttr=targetattr,
         TrainingFile=str(nameOfTrainingDataFile),
         TestingFile=str(nameOfTestingDataFile),
         NumTrain=NumTrain, NumTest=NumTest, ModelResults=parsedResults)
    # print('DEBUG ast', ast)
    sys.stdout.flush()
    feedbackList.clear()
    feedbackList.append(ast)
    cookedfilename = outfilename.replace(__rawAnalysis__, __parsedAnalysis__)
    cookedfile = open(cookedfilename, 'w', newline='')
    # cookedfile.write(pformat(ast))    # does not expand newlines :-(
    astdict = ast._asdict()
    for key in astdict.keys():
        cookedfile.write(str(key) + ':\n')
        values = str(astdict[key]).replace(r'\n','\n').replace(
                r'\t','\t').replace("'",'').split('\n')
        for line in values:
            cookedfile.write('\t' + str(line) + '\n')
    cookedfile.close()

if __name__ == '__main__':
    gblstartc = time.process_time()
    gblstartr = time.time()
    infilename = 'CSC223f24FRQDassn2.arff.gz' # STEP 1 in handout
    inAllAttrs, inAllData = readARFF('CSC223f24FRQDassn2.arff.gz') # ste
    # STEP 2:
    keepTargets = list(filter(lambda attrname : ((attrname == 'twavetype')
        or (not attrname.startswith('t'))), inAllAttrs.keys()))
    inWaveTypeAttrs, inWaveTypedata = projectARFF(inAllAttrs, inAllData,
        keepTargets, True)
    writeARFF(__tempDataFiles__ + 'inWaveType.arff', 'inWaveType',
        inWaveTypeAttrs, inWaveTypedata, clobber=True)

    # Start of Q7:
    keepTargets = list(filter(lambda attrname : ((attrname == 'tduplication')
        or (not attrname.startswith('t'))), inAllAttrs.keys()))
    inDuplAttrs, inDupldata = projectARFF(inAllAttrs, inAllData,
        keepTargets, True)
    # NumericToNominal on tduplication's attribute index only.
    tduplication_col = inDuplAttrs['tduplication'][0]
    setOfDuplValues = set([])
    for row in inDupldata:
        row[tduplication_col] = str(row[tduplication_col])
        setOfDuplValues.add(row[tduplication_col])
    # from arfflib's readARFF the type tag is:
    # ('nominal', {NOMINAL_LIST_IN_STRING_FORM}, PYTHON_LIST_OF_NOMINAL_SYMBOLS),
    setOfDuplValues = sorted(setOfDuplValues)
    bracketed = '{'
    for s in setOfDuplValues:
        bracketed += s + ','
    bracketed = bracketed[0:-1] + '}'     # drop trailing comma
    inDuplAttrs['tduplication'] = (tduplication_col,
        ('nominal', bracketed, setOfDuplValues))
    writeARFF(__tempDataFiles__ + 'CSC558Assn2Dupl.arff', 'CSC558Assn2Dupl',
        inDuplAttrs, inDupldata, clobber=True)

    # Q14 and Q15 steps are doable without performance feedback / parsing
    keepTargets = list(filter(lambda attrname : ((attrname == 'tfreq')
        or (not attrname.startswith('t'))), inAllAttrs.keys()))
    inFreqTypeAttrs, inFreqTypedata = projectARFF(inAllAttrs, inAllData,
        keepTargets, True)
    inFreqTypeAttrs, inFreqTypedata = Normalize(inFreqTypeAttrs, inFreqTypedata) # Q14
    writeARFF(__tempDataFiles__ + 'inFreqType.arff', 'inFreqType',
        inFreqTypeAttrs, inFreqTypedata, clobber=True)

    feedbackList = []
    coroutines = [
        runWeka('CorrelationAttributeEval', 'twavetype', feedbackList,
            __tempDataFiles__ + 'inWaveType.arff'), # Q1
        # ^^^ Parsed result of CorrelationAttributeEval needed for Q3 through Q6
        runWeka('CfsSubsetEval', 'twavetype', feedbackList,
            __tempDataFiles__ + 'inWaveType.arff'),
        runWeka('J48', 'twavetype', feedbackList,
            __tempDataFiles__ + 'inWaveType.arff'), # Q2
        # VVV Testing against training data just to check -T testing option.
        runWeka('J48', 'twavetype', feedbackList,
            __tempDataFiles__ + 'inWaveType.arff',
            nameOfTestingDataFile=(__tempDataFiles__ + 'inWaveType.arff')),
        # Try combination testing on training data file, not cross-validation.
        runWeka('OneR', 'twavetype', feedbackList,
            __tempDataFiles__ + 'inWaveType.arff'),
        runWeka('DecisionTableC', 'twavetype', feedbackList,
            __tempDataFiles__ + 'inWaveType.arff'),
        runWeka('CorrelationAttributeEval', 'tduplication', feedbackList,
            __tempDataFiles__ + 'CSC558Assn2Dupl.arff'), # Q7
        # ^^^ Parsed result of CorrelationAttributeEval needed for Q3 through Q6
        runWeka('CfsSubsetEval', 'tduplication', feedbackList, __tempDataFiles__
            + 'CSC558Assn2Dupl.arff'),
        runWeka('SimpleLinearRegression', 'tfreq', feedbackList,
            __tempDataFiles__ + 'inFreqType.arff'), 
        runWeka('LinearRegression', 'tfreq', feedbackList,
            __tempDataFiles__ + 'inFreqType.arff'), 
        runWeka('M5P', 'tfreq', feedbackList,
            __tempDataFiles__ + 'inFreqType.arff'), 
        runWeka('M5PNode2500', 'tfreq', feedbackList,
            __tempDataFiles__ + 'inFreqType.arff'), 
        # VVV Testing against training data just to check -T testing option.
        runWeka('M5PNode2500', 'tfreq', feedbackList,
            __tempDataFiles__ + 'inFreqType.arff',
            nameOfTestingDataFile=(__tempDataFiles__ + 'inFreqType.arff')),
        runWeka('DecisionTableR', 'tfreq', feedbackList,
            __tempDataFiles__ + 'inFreqType.arff'),
        runWeka('KMeans_4', 'tfreq', feedbackList,
            __tempDataFiles__ + 'inFreqType.arff'),
    ]
    for cor in coroutines:
        cor.__next__()      # Start them in parallel, not throttle back.
    while len(coroutines):
        try:
            results = coroutines.pop(0).send(None)      # Let them sync at the end
        except StopIteration:   # End of the coroutine.
            pass
    gblendc = time.process_time()
    gblendr = time.time()
    sys.stdout.write("TESTS ran in " + str(round(gblendr-gblstartr,2)) + " secs, "
            + str(round(gblendc-gblstartc,6)) + " processor srcs.\n")
    sys.stderr.write("TESTS ran in " + str(round(gblendr-gblstartr,2)) + " secs, "
            + str(round(gblendc-gblstartc,6)) + " processor srcs.\n")
    sys.stdout.flush()
    sys.stderr.flush()