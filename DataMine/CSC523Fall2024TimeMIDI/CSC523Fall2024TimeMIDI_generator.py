# * /************************************************************/
# * Author:             Dale E. Parson
# * Student coauthor:   Arek Gebka
# * Major:              Computer Science
# * Creation Date:      October 13-22, 2024
# * Due Date:           Saturday November 23 11:59 PM via "make turnitin"
# * Course:             CSC523 Scripting for Data Science
# * Professor Name:     Dr. Dale E. Parson
# * Assignment:         3
# * Filename:           CSC523Fall2024TimeMIDI_generator.py
# * Purpose:            Time-series analysis & clustering.
# * /************************************************************/

# STUDENT 1 (1%) Complete the above documentation comments. Fill in blanks.

'''
# STUDENT & PROFESSOR THE INCOMING TRAINING AND TESTING FILES HAVE THIS:
# movement  int     movement in range [0, 3], outermost temporal level
# channel   int     channel (performer/instrument) [0, 3] within each movement
# command   {noteon, noteoff}   we will filter out noteoff for mode analysis
# notenum   int     7-bit MIDI note number, not normalized to ttonic
# velocity  int     we will project away velocity, not needed in this project
# tick      int     time step with each (movement, channel) pair
# ttonic    int     tagged attr giving the tonic for a (movement, channel)
# tmode {Ionian,Mixolydian,Lydian,Aeolian,Dorian,Phrygian,Locrian,Chromatic}
# ^^^^^ The tagged attribute, target in OUTGOING data below vvvvv.

# THE OUTGOING TRAINING AND TESTING FILES HAVE THIS:
# movement  int     movement in range [0, 3], outermost temporal level
# channel   int     channel [0, 3] within each movement, SAME AS INCOMING ^^^
# notenum   int     offset from ttonic in octave-invariant range [0, 11]
# tick      int     time step with each (movement, channel) pair
# dtonic    int     tonic as most frequent of incoming notenum normed to [0, 11]
# lagNote_0 int     count of notes offset from 0 steps from dtonic
# lagNote_1 int     count of notes offset from 1 steps from dtonic
# lagNote_2 int     count of notes offset from 2 steps from dtonic
# lagNote_3 int     count of notes offset from 3 steps from dtonic
# lagNote_4 int     count of notes offset from 4 steps from dtonic
# lagNote_5 int     count of notes offset from 5 steps from dtonic
# lagNote_6 int     count of notes offset from 6 steps from dtonic
# lagNote_7 int     count of notes offset from 7 steps from dtonic
# lagNote_8 int     count of notes offset from 8 steps from dtonic
# lagNote_9 int     count of notes offset from 9 steps from dtonic
# lagNote_10 int        count of notes offset from 10 steps from dtonic
# lagNote_11 int        count of notes offset from 11 steps from dtonic
# tmode {Ionian,Mixolydian,Lydian,Aeolian,Dorian,Phrygian,Locrian,Chromatic}
# ^^^^^ The target attribute for classification.
# Each (movement, channel) subsection gets its own dtonic.
# The number of ticks to lag-count within a (movement, channel) is tuned
# by a kappa peak in predicting tmode. The current tick (lag 0) is always
# used; no more than 12 temporal predecessors are used in lagging.
'''

import sys
import gzip
import os
import csv
import re
import copy
import subprocess
import numpy as np
from datetime import datetime   # needed for datetime.now() timing
from sklearn.preprocessing import LabelEncoder
from math import log, sqrt
from pprint import pformat
from statistics import mean, median, mode, pstdev
from traceback import extract_stack
# https://docs.python.org/3/library/traceback.html

# THESE IMPORTS NEEDED TO USE SCIKIT-LEARN
# WE ARE USING NUMERIC REGRESSORS FOR WHICH WE CAN EXAMINE INTERNAL STRUCTURE.
# SEE https://scikit-learn.org/stable/modules/classes.html
import numpy    # numpy.ravel to flatten the Class attribute value lists.
# https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html
import sklearn
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyRegressor   # User for ZeroR-like baselines
from sklearn.dummy import DummyClassifier   # User for ZeroR-like baselines
from sklearn import tree     # for tree.plot_tree, tree.export_graphviz
from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor,    \
    BaggingRegressor, RandomForestClassifier, BaggingClassifier,            \
    AdaBoostClassifier
# from xgboost.sklearn import XGBClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB, CategoricalNB,   \
    ComplementNB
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
# https://scikit-learn.org/stable/modules/clustering.html#clustering
# https://scikit-learn.org/stable/api/sklearn.cluster.html
# https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#
# https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html
# https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html
# https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
# https://scikit-learn.org/stable/modules/generated/sklearn.cluster.OPTICS.html
from sklearn.cluster import KMeans, SpectralClustering, \
    AgglomerativeClustering, DBSCAN, OPTICS

# ERROR METRICS
# https://scikit-learn.org/stable/modules/classes.html#module-sklearn.metrics
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html
# https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html
# https://docs.scipy.org/doc/scipy-0.15.1/reference/generated/scipy.stats.pearsonr.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.PearsonRConstantInputWarning.html

# SET random_state FOR EVERY MODEL THAT HAS A random_state PARAMETER!!!
# That is important for consistency with the 'make test' reference files.
# Also, any random seed= or random_state= parameter must be 42 for consistency.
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
    '''
    Helper function to convert string to numeric if possible, else return None.
    Tries int first, then float.
    '''
    try:
        return int(cell.strip())  # Attempt to convert to integer
    except ValueError:
        try:
            return float(cell.strip())  # If not an integer, try float
        except ValueError:
            s = cell.strip()  # Discard leading & trailing whitespace
            return None if s == '' else s  # Return None for empty strings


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

def generate(tracefilename, arglist):
    '''
    arglist[0] and arglist[1] are train & test INCOMING file names
        per INCOMING in doc comments at top of this file.
    arglist[2] and arglist[3] are OUTGOING train & test files per above.
    '''
    # PARSON 1 (0%) Open the input files and csv wrapper objects.
    if len(arglist) != 4:
        raise ValueError('INVALID GENERATOR ARGS: ' + str(arglist))
        # Input TRAIN & TEST file names, then Output TRAIN & TEST
        # file names are mandatory. See INCOMING & OUTGOING comments
        # at top of this file.
    InputData = []
    for fname in (arglist[0], arglist[1]):
        InputData.append(list(readCSVfile(fname))) # [Header, Datarows] pairs
    if InputData[0][0] != InputData[1][0]:
        raise ValueError('MISMATCHED INPUT FILE HEADERS:\n\t'
            + str(InputData[0][0]) + '\n\t' + str(InputData[1][0]) + '\n')
    # seedless shuffle of data rows checks student sorting later on.
    InputData[0][1] = shuffle(InputData[0][1])
    InputData[1][1] = shuffle(InputData[0][1])
    tracefile = open(tracefilename, 'w', newline='')

    # STUDENT 2 (20%): Clean the incoming data.
    # For each of the data rows in InputData[0][1] and # InputData[1][1],
    # do the following (this may or may not be a for loop - it's up to you):
    # 2a: Filter out any row containing "noteoff" or None. There should be
    # none of the latter (ouch!) in the data; for this assignment noteoff
    # MIDI messages are redundant with noteon and are there to establish
    # synthesizer timing. We don't need them.
    # 2b. Call project(...) defined above, as in previous assignments,
    # to get rid of the "command" and "velocity" attribute columns
    # in the filtered data. We don't need "command" now that we have filtered
    # out "noteoff", and "velocity" is irrelevant to predicting musical mode.
    # Note that project(...) also returns new headers without "command"
    # and "velocity".
    # 2c. Assign new headers into InputData[0][0] and InputData[1][0],
    # and new data rows into InputData[0][1] and InputData[1][1], with
    # the results of filtering and project(...).
    # 2d. sort each of InputData[0][1] and InputData[1][1] in turn
    # on the sort key
    #   (row[movement_column], row[channel_column], row[ticks_column])
    # where row is each row of data in turn, and the row indices are
    # the column numbers for those respective attributes. The movement
    # is the primary sort key, channel the secondary within a movement,
    # and ticks is a temporal offset within a (movement, channel) section.
    # I will go over list.sort(key=...) in class when we start this.
    # 2e. Call writeCSVfile where the filename is arglist[0] with the
    # string 'CLEANED.' prepended onto the front of arglist[0] and WITH
    # POSSIBLE EXTENSION '.gz' removed if there is one, and
    # the other two arguments to writeCSVfile are InputData[0][0] and
    # InputData[0][1]. Do another call to writeCSVfile with the same
    # 'CLEANED.' prefix using arglist[1] (without any '.gz' -- write
    # an uncompressed .csv file), InputData[1][0], and InputData[1][1].
    # This is for an error check on STEP 1.
    #
    # SUMMARY STUDENT 2: InputData[0] nows holds incoming data that will
    # be the source of model training data, and InputData[1] holds the source
    # of model testing data.
        # Code goes here:
   # For each of the data rows in InputData[0][1] and InputData[1][1]
    for ix in (0, 1):  # Iterate over both datasets: train (0) and test (1)

        # 2a: Filter out rows containing "noteoff" in the "command" column or None values in any cell
        filtered_rows = [
            row for row in InputData[ix][1]
            if row[InputData[ix][0].index("command")] != "noteoff" and None not in row
        ]

        # 2b: Remove "command" and "velocity" attributes by calling the project() function
        attributes_to_remove = ["command", "velocity"]
        filtered_headers, _, filtered_rows = project(InputData[ix][0], attributes_to_remove, filtered_rows)

        # 2c: Assign the new headers and cleaned rows back into InputData
        InputData[ix][0] = filtered_headers
        InputData[ix][1] = filtered_rows

        # 2d: Sort rows by the sort key (movement_column, channel_column, tick_column)
        movement_column = InputData[ix][0].index("movement")
        channel_column = InputData[ix][0].index("channel")
        tick_column = InputData[ix][0].index("tick")

        InputData[ix][1].sort(
            key=lambda row: (row[movement_column], row[channel_column], row[tick_column])
        )

        # 2e: Write the cleaned and sorted data to a CSV file
        output_filename = "CLEANED." + arglist[ix].replace(".gz", "")
        writeCSVfile(output_filename, InputData[ix][0], InputData[ix][1])

    # Debugging lines of code
    trainOK = os.system('PYTHONPATH=. /usr/bin/python3.11 ./diffcsvWgz.py CLEANED.fall2024concert_train.csv CLEANED.fall2024concert_train.ref.csv')
    testOK = os.system('PYTHONPATH=. /usr/bin/python3.11 ./diffcsvWgz.py CLEANED.fall2024concert_test.csv CLEANED.fall2024concert_test.ref.csv')
    if trainOK != 0:
        sys.stderr.write('PROBLEM WITH CLEANED.fall2024concert_train.csv\n')
    if testOK != 0:
        sys.stderr.write('PROBLEM WITH CLEANED.fall2024concert_test.csv\n')
    if trainOK or testOK:
        sys.exit(trainOK | testOK)

    tracefile.write('CLEANING COMPLETED SUCCESSFULLY.\n')


    # STUDENT 3 (20%): Find the actual dtonic in each (movement, channel) section
    # as the statistical mode (from statistics import mode is already done) 
    # of (notenum % 12) for within each (movement, channel) section.
    # The MODULO 12 is to normalize the notenum into a single octave range.
    # 3a. Initialize a Python dict dtonicMap (a.k.a. map or hash table)
    # to map each (movement, channel) pair -> an empty list []. Do NOT assume
    # all movements are in the range [0, 3] and channels in range [0, 3].
    # See my handout "for ix" loop that sets dtonicMap = {}. Then, find
    # all movement values in InputData[ix][1], same for all channel
    # values, then initialize dtonicMap below to map to an initially
    # empty list for each (movement, channel) pair. You can use
    # a Python set of movements and a set of channels to collect their distinct
    # values by interating over each row of data in InputData[ix][1].
    # PSEUDOCODE FOR 3a:
    #   for every row of data in InputData[ix][1]
    #       add that row's movement into movement_set
    #       add that row's channel into channel_set
    #   for every movement in movement_set
    #       for every channel in channel_set
    #           set dtonicMap[(movement, channel) an empty list
    # 3b. For each row in InputData[ix][1], append that row's (notenum % 12)
    # into the list in dtonicMap[(movement, channel)] for the movement and
    # channel in that row. The movement_column and channel_column that you
    # previously set will still be correct because they came after the
    # project call. I have coded the line to find the index of notenum_column.
    # PSEUDOCODE FOR 3b:
    #   for every row of data in InputData[ix][1]
    #       get that row's movement
    #       get that row's channel
    #       get that row's notenum MODULO 12
    #       append MODULO'd notenum into dtonicMap[(movement, channel)]'s list

    # 3c. Replace each list in each dtonicMap[(movement, channel)] entry
    # with the result of calling statistics' mode(...) on that list.
    # PSEUDOCODE FOR 3c:
    #   for every key in dtonicMap.keys
    #       replace the list at dtonicMap[key] with the mode() of that list.
    for ix in (0, 1): # InputData[ix][1] holds the data. LEAVE LOOP INTACT.
        dtonicMap = {}      # LEAVE INTACT BEFORE YOUR CODE
        #notenum_column = InputData[ix][0].index('notenum')
        #movement_set = set([])  # The empty set, use movement_set.add(...)
        #channel_set = set([])
        # Your code goes in here, nested within the above "for ix" loop.
        notenum_column = InputData[ix][0].index('notenum')  # Get index of 'notenum'
        movement_column = InputData[ix][0].index('movement')  # Index of 'movement'
        channel_column = InputData[ix][0].index('channel')  # Index of 'channel'
        
        movement_set = set()  # Initialize an empty set for movements
        channel_set = set()  # Initialize an empty set for channels
        
        # 3a. Populate movement_set and channel_set with unique values
        for row in InputData[ix][1]:
            movement_set.add(row[movement_column])
            channel_set.add(row[channel_column])
        
        # Initialize dtonicMap with an empty list for each (movement, channel) pair
        for movement in movement_set:
            for channel in channel_set:
                dtonicMap[(movement, channel)] = []
        
        # 3b. Populate dtonicMap with (notenum % 12) values
        for row in InputData[ix][1]:
            movement = row[movement_column]
            channel = row[channel_column]
            notenum = row[notenum_column] % 12  # Normalize notenum within an octave
            dtonicMap[(movement, channel)].append(notenum)  # Append to the list
        
        # 3c. Replace each list in dtonicMap with the statistical mode of that list
        for key in dtonicMap.keys():
            dtonicMap[key] = mode(dtonicMap[key])  # Calculate mode for each list

        # LEAVE THIS ERROR CHECKING LOOP NESTED IN BOTTOM OF for ix in (0, 1)
        tracefile.write('Extracted dtonic by (movement,channel):\n')
        for key in sorted(dtonicMap.keys()): # LEAVE INTACT AFTER YOUR CODE
            tracefile.write(pformat((('train' if ix==0 else 'test'),
                key,dtonicMap[key])))
            tracefile.write('\n')

    # Some PARSON code:
    OutputHeader = [
        'movement', 'channel', 'notenum', 'tick', 'dtonic',
        'lagNote_0', 'lagNote_1', 'lagNote_2', 'lagNote_3',
        'lagNote_4', 'lagNote_5', 'lagNote_6', 'lagNote_7',
        'lagNote_8', 'lagNote_9', 'lagNote_10', 'lagNote_11',
        'tmode' # See OUTGOING at the top of this file.
    ]
    OutputData = [[OutputHeader, []], [OutputHeader, []]]
    safetyNet = 12**3   # avoid a negative relative-to-dtonic notenum
    tick_column = InputData[ix][0].index('tick')
    tmode_column = InputData[ix][0].index('tmode')
    for ix in (0, 1):
        for inrow in InputData[ix][1]:
            key = (inrow[movement_column], inrow[channel_column])
            dtonic = dtonicMap[key]
            relativeNoteNum = (inrow[notenum_column]-dtonic+safetyNet) % 12
            outrow = [inrow[movement_column], inrow[channel_column],
                relativeNoteNum, inrow[tick_column],
                    dtonic] + [0 for i in range(0,12)] + [inrow[tmode_column]]
            OutputData[ix][1].append(outrow)
            # No need to shuffle -- train & test data at [ix] are distinct.

    # STEP 3 PARSON. For the training set, find the optimal lag
    # distance backward from 0 up to -12 to add counters into each lagNote_n.
    # We need to be careful not to mutate OutputData[0][1] data because
    # this section will lag 1 too far in most cases, so we make copies of
    # the just-initialized OutputData[0][1]. We cannot partition
    # (movement, channel) subsections because each of those has a
    # unique tmode that will lead to over-fit models, so we just train
    # lags on a copy of the entire training set.
    # We need to find column indices in OutputData for the 1st time.
    # Lagging estimation is based only on training data.
    movement_column = OutputData[0][0].index('movement')
    channel_column = OutputData[0][0].index('channel')
    tick_column = OutputData[0][0].index('tick')
    notenum_column = OutputData[0][0].index('notenum')
    lagNote_0_column = OutputData[0][0].index('lagNote_0')
    tmode_column = OutputData[0][0].index('tmode')
    LagKappa = [0, 0] # stores [bestlag, bestkappa]
    trainingCopy = copy.deepcopy(OutputData[0][1])
    trainingCopy.sort(key=lambda row : (row[movement_column],
        row[channel_column], row[tick_column]))
        # ^^^ They should already be sorted by construction, being careful.
    tester = GaussianNB()
    # USE LATER tester = MultinomialNB()
    classLabels = sorted(set([row[tmode_column]
        for row in (OutputData[0][1] + OutputData[1][1])])) # Get them all.
    for lag in range(0, 13):
        for rowix in range(lag, len(trainingCopy)):
            # ^^^ Don't start where you can't lag back that far.
            # vvv Also, only lag out of your own (movement, channel)
            # because tmode is unique to those sections.
            if (((rowix-lag) < 0) or (trainingCopy[rowix][movement_column]
                    != trainingCopy[rowix-lag][movement_column])
                or (trainingCopy[rowix][channel_column]
                    != trainingCopy[rowix-lag][channel_column])):
                continue    # advance a row
            noted = trainingCopy[rowix-lag][notenum_column]
            # ^^^ normalized to tonic range [0, 11]
            trainingCopy[rowix][lagNote_0_column+noted] += 1
        listenerHeader, _, listenerData = project(OutputData[0][0],
            ['movement', 'channel', 'tick', 'dtonic'], trainingCopy)
        # Those ^^^ attributes make mapping score to tmode over-fit.
        listenerData = shuffle(listenerData, random_state=223523558)
        # ^^^ We need that so the (movement, channel) sections get distributed.
        nontargetHdr, target, nontarget = project(listenerHeader,
            ['tmode'], listenerData)
        target = numpy.ravel(target)
        halfway = len(nontarget) // 2
        nontargetTrain = nontarget[0:halfway]
        nontargetTest = nontarget[halfway:]
        targetTrain = target[0:halfway]
        targetTest = target[halfway:]
        feedbackList = []
        yield(['classifier', 'tryLag_' + str(lag),
            'gaussianNB', tester,
            nontargetTrain, targetTrain, nontargetTest, targetTest,
            nontargetHdr, 'tmode', classLabels, feedbackList, extract_stack()])
        # print('DEBUG after helpYield returns', feedbackList)
        if feedbackList[0][0] > LagKappa[1]:
            LagKappa = [lag, feedbackList[0][0]]
        else:           # kappa stayed same or declined
            break       # go out of outer for loop, lagging has peaked

    # STUDENT 4 (20%): is STEP 4 lagging OutputData[0][1] and OutputData[0][1].
    # STEP 4: Lag the official copies of OutputData[0][1] (training) and then
    # OutputData[1][1] (testing) using the lag value in LagKappa[0], which
    # is the lag achieved in STEP 3. You are basically adapting the LAG
    # STEP ONLY from the above loop to update lagNote_0_column+noted.
    # Do NOT run a model via a yield statement. Just update each
    # (movement, channel)'s section of OutputData[0][1], and then
    # OutputData[1][1] separately, using LagKappa[0] as the lag limit.
    # You do NOT need listenerHeader because it is for finding the best
    # LagKappa[0] value within a limit of 12. The InputData were already
    # sorted on (movement, channel, tick) and merged in that instance order
    # into OutputData, so you do not need to .sort(...), and since we already
    # have distinct, generated training data in OutputData[0][1] and
    # testing data in OutputData[1][1], DO NOT SHUFFLE. It would likely
    # create small diffs in the analyses.
    # I am starting your loops correctly:
    for ix in (0, 1):       # 0 is training data, 1 is testing
        datarows = OutputData[ix][1] # intead of trainingCopy above
        dataheader = OutputData[ix][0] 
        
        # Get column indices for necessary attributes
        movement_column = dataheader.index('movement')
        channel_column = dataheader.index('channel')
        tick_column = dataheader.index('tick')
        notenum_column = dataheader.index('notenum')
        lagNote_0_column = dataheader.index('lagNote_0')
        
        for lag in range(0, LagKappa[0]+1): # include LagKappa[0] value
            # Iterate over each row in datarows for lagging
            for row_index in range(len(datarows)):
                current_row = datarows[row_index]
                lagged_index = row_index - lag  # Calculate lagged index
                
                # Check if the lagged index is within bounds
                if lagged_index >= 0:
                    previous_row = datarows[lagged_index]
                    
                    # Ensure the lagged row is in the same (movement, channel)
                    if (current_row[movement_column] == previous_row[movement_column] and
                        current_row[channel_column] == previous_row[channel_column]):
                        
                        # Calculate offset of notenum from dtonic, normalized to [0, 11]
                        lagged_notenum = previous_row[notenum_column]
                        current_row[lagNote_0_column + lagged_notenum] += 1


    # END OF STUDENT 4

    for ix in (0, 1):
        writeCSVfile(arglist[ix+2], OutputData[ix][0], OutputData[ix][1])

    # STEP 5: References for the next section:
# https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html
# https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html
# https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.CategoricalNB.html
# https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.ComplementNB.html
# https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.BaggingClassifier.html
    CLASSIFIERS = (
        (GaussianNB(), 'GaussianNB'),
        (MultinomialNB(), 'MultinomialNB'),
        (CategoricalNB(), 'CategoricalNB'),
        (ComplementNB(), 'ComplementNB'),
        (DecisionTreeClassifier(random_state=223523558),
            'DecisionTreeClassifier'),
        (DecisionTreeClassifier(random_state=223523558, max_depth=5),
            'DecisionTreeClassifier_5'),
        (BaggingClassifier(random_state=223523558), 'BaggingClassfier'),
        (KNeighborsClassifier(n_neighbors=1), 'KNeighborsClassifier_1'),
        (KNeighborsClassifier(n_neighbors=2), 'KNeighborsClassifier_2'),
        (KNeighborsClassifier(n_neighbors=3), 'KNeighborsClassifier_3'),
        (KNeighborsClassifier(n_neighbors=4), 'KNeighborsClassifier_4'),
        (KNeighborsClassifier(n_neighbors=5), 'KNeighborsClassifier_5'),
    )
    # Project out the 'tmode' target column from features
    nontargetHdr, targetTrain, nontargetTrain = project(
        OutputData[0][0], ['tmode'], OutputData[0][1]
    )
    targetTrain = numpy.ravel(targetTrain)  # Flatten target array

    nontargetHdr, targetTest, nontargetTest = project(
        OutputData[1][0], ['tmode'], OutputData[1][1]
    )
    targetTest = numpy.ravel(targetTest)  # Flatten target array

    # Convert features to numeric
    import numpy as np
    nontargetTrain = np.array(nontargetTrain, dtype=float)
    nontargetTest = np.array(nontargetTest, dtype=float)

    # Encode target labels using LabelEncoder
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_targetTrain = label_encoder.fit_transform(targetTrain)  # Numeric encoding
    encoded_targetTest = label_encoder.transform(targetTest)

    # Decode numeric targets back to strings for compatibility
    decoded_targetTrain = label_encoder.inverse_transform(encoded_targetTrain)
    decoded_targetTest = label_encoder.inverse_transform(encoded_targetTest)

    # Store classifier labels as the original string classes
    # Adjust classifier labels based on target_train
    filtered_labels = list(set(target_train))  # Get unique labels from training data
    filtered_labels.sort()  # Ensure labels are sorted for consistency

    # Default initialization to prevent UnboundLocalError
    target_train = []
    target_test = []

    for classifier, classifierName in CLASSIFIERS:
        # Determine target type based on classifier type
        if isinstance(classifier, STRING_TARGET_CLASSIFIERS):
            target_train = decoded_targetTrain  # String targets
            target_test = decoded_targetTest
            target_type = "Decoded (String)"
        elif isinstance(classifier, NUMERIC_TARGET_CLASSIFIERS):
            target_train = encoded_targetTrain  # Numeric targets
            target_test = encoded_targetTest
            target_type = "Encoded (Numeric)"
        else:
            # Fallback to encoded as numeric
            target_train = encoded_targetTrain
            target_test = encoded_targetTest
            target_type = "Encoded (Numeric - Default)"

        # Special handling for BaggingClassifier
        if isinstance(classifier, BaggingClassifier):
            target_train = [str(t) for t in encoded_targetTrain]  # Convert numeric to string
            target_test = [str(t) for t in encoded_targetTest]
            target_type += " (Converted to String)"

        # Filter classifier labels to match target data
        filtered_labels = list(set(target_train))  # Get unique labels from training data
        filtered_labels.sort()  # Sort labels for consistency

        # Debugging output
        print(f"Classifier: {classifierName}, Target Type: {target_type}")
        print(f"Sample Targets (First 5): {target_train[:5]}")
        print(f"Filtered Labels: {filtered_labels}")

        # Yield configuration
        yield(['classifier', 'LagOnly',
               classifierName, classifier,
               nontargetTrain, target_train, nontargetTest, target_test,
               nontargetHdr, 'tmode', filtered_labels, feedbackList, extract_stack()])







    # Use decoded_targetTrain and decoded_targetTest for string compatibility if needed
    # Example:
    print("TargetTrain (type):", type(targetTrain[0]), type(decoded_targetTrain[0]))
    print("Encoded targets:", encoded_targetTrain[:5])
    print("Decoded targets:", decoded_targetTrain[:5])

    # STUDENT 5 (20%): Project away movement, channel, notenum, tick, dtonic],
    # leaving on the lagNote_0 through lagNote_11 and tmode intact.
    # Name the variables returned from project(...) as
    # nontargetHdrMin, nontargetTrainMin (training header and data),
    # nontargetHdrMin and nontargetTestMin (testing header and data).
    # The dataName (second field in the yield entry) is 'LagOnly'.
    # After projecting nontargetTrain and nontargetTest into
    # nontargetTrainMin and nontargetTestMin, with the nontargetHdrMin
    # returned by project(...), yield(...) your 13-tuple for this minimal
    # attribute set.
    # Define the columns to project away
    columns_to_remove = ['movement', 'channel', 'notenum', 'tick', 'dtonic']

    # Project the columns away in training data
    nontargetHdrMin, targetTrainMin, nontargetTrainMin = project(
        OutputData[0][0], columns_to_remove, OutputData[0][1]
    )

    # Project the columns away in testing data
    nontargetHdrMin, targetTestMin, nontargetTestMin = project(
        OutputData[1][0], columns_to_remove, OutputData[0][1]
    )

    # Yield the minimized dataset for each classifier with 'LagOnly' as dataName
    for classifier, classifierName in CLASSIFIERS:
        yield(['classifier', 'LagOnly',
               classifierName, classifier,
               nontargetTrainMin, targetTrain, nontargetTestMin, targetTest,
               nontargetHdrMin, 'tmode', classLabels, feedbackList, extract_stack()])

    # STEP 7:
    CLUSTERERS = [
        (KMeans(n_clusters=4,algorithm='lloyd',verbose=0,init='random',
            n_init=1000, max_iter=1000, random_state=220223523), 'kmeans_4'),
        ( DBSCAN(min_samples=6, eps=0.1), 'dbscan5_0.1'),
    ]
    AllData = OutputData[0][1] + OutputData[1][1]
    # print('DEBUG len AllData in generator:', len(AllData))
    keepers = ['movement', 'channel', 'dtonic', 'tmode']
    losers = set(OutputData[0][0]) - set(keepers)
    clHdr, _, clData = project(OutputData[0][0], losers, AllData)
    feedbackList = []
    clusterTableHdr = ['CL'] + clHdr # Table comes back in feedbackList
    for clusterer, cname in CLUSTERERS:
        yield(['cluster', 'Mv_Ch_TONIC_MODE', cname, clusterer,
            clData, clHdr, clHdr, None, (mode, mode),
            None, None,
            feedbackList, extract_stack()])
        tracefile.write('FIRST CLUSTER feedbackList '
            + 'Mv_Ch_TONIC_MODE ' + cname + '\n'
            + str(clusterTableHdr) + '\n'
            + pformat(feedbackList[0]) + '\n')

    # STEP 9:
    n_clusters=5
    while True:
        clusterer = KMeans(n_clusters=n_clusters, algorithm='lloyd',verbose=0,
            init='random',n_init=1000, max_iter=1000, random_state=220223523)
        cname = 'kmeans_' + str(n_clusters)
        yield(['cluster', 'Mv_Ch_TONIC_MODE', cname, clusterer,
            clData, clHdr, clHdr, None, (mode, mode),
            None, None,
            feedbackList, extract_stack()])
        # print('DEBUG feedbackList[0]', type(feedbackList[0]), feedbackList[0])
        feedbackList[0].sort(key=lambda row : (row[1], row[2]))
        tracefile.write('Mv_Ch_TONIC_MODE ' + cname + '\n'
            + str(clusterTableHdr) + '\n'
            + pformat(feedbackList[0]) + '\n')
        mvset = set([row[1] for row in feedbackList[0]])
        if mvset == {0, 1, 2, 3}:
            break

    # STUDENT 6 (19%) project  attribute 'channel' out of clHdr and clData
    # as defined above, and store the result of project back into
    # clHdr and clData. Using the dataName of 'Mv_TONIC_MODE', loop
    # over all clusterer, cname in CLUSTERERS and yield as in the
    # most recent yield above, again using 'Mv_TONIC_MODE' as the dataName.
    # Leave my call to tracefile.write intact as the last statement
    # in the "for clusterer, cname in CLUSTERERS:" loop.
    clusterTableHdr = list(filter(lambda attr : attr != 'channel',
        clusterTableHdr)) # keep this as is.
    #pass    # Your code goes here:
    # Define columns to remove, keeping only 'movement', 'dtonic', and 'tmode'
    columns_to_remove = ['channel']

    # Project the 'channel' attribute out of clHdr and clData
    clHdr, _, clData = project(clHdr, columns_to_remove, clData)
    
   # clusterTableHdr = list(filter(lambda attr: attr != 'channel', clusterTableHdr))


    # Loop over all clusterer, cname in CLUSTERERS and yield with 'Mv_TONIC_MODE' as dataName
    for clusterer, cname in CLUSTERERS:
        yield(['cluster', 'Mv_TONIC_MODE', cname, clusterer,
               clData, clHdr, clHdr, None, (mode, mode),
               None, None, feedbackList, extract_stack()])
        # Leave this line intact
        tracefile.write('FIRST CLUSTER feedbackList '
                        + 'Mv_TONIC_MODE ' + cname + '\n'
                        + str(clusterTableHdr) + '\n'
                        + pformat(feedbackList[0]) + '\n')

# FORMAT FOR CONFIG LIST TO yield() TO _main,
#   extract_stack() passed via yield for error messages:

# CLASSFIERS:
# configTable = [ # list of 13-tuples
#       ['classifier', dataName, classifierName, classifierObject,
#       nontargetDATAtrain, targetDATAtrain,
#       nontargetDATAtest, targetDATAtest,
#       nontargetNames, targetATTRname, classifierLabels,
#       feedbackList, extract_stack()]
#   ]
#   feedbackList comes back as [(kappa, confusion_matrix, treedepth)]

#       after being cleared.
# REGRESSORS:
# configTable = [ # list of 13-tuples
#       ['regressor', dataName, regressorName, regressorObject,
#       nontargetDATAtrain, targetDATAtrain,
#       nontargetDATAtest, targetDATAtest,
#       nontargetNames, targetATTRname, IGNORED,
#       feedbackList, extract_stack()]
#   ]
#   feedbackList comes back as [(CC, MAE, RMSE, modeldepth)]
#       after being cleared.
#       CC is correlation coefficient rounded to 6 places
#       MAE is Mean Absolure Error rounded to 6 places
#       RMSE is root mean squared error rounded to 6 places
#       modeldepth is depth for a decision tree, number of coefficients
#       for a linear expression with positional correspondence to non-target
#       attribute names, or None when not a tree or linear expression.

# CLUSTERERS:
# configTable = [ # list of 13-tuples
#       ['cluster', dataName, clustererName, clusterObject,
#       allDataRows, attributeNamesInOrderofDataRowsHeader,
#       attributeNamesInOrderofPresentation, IGNORED,
#       attributeReducersInOrderofPresentation, IGNORED, IGNORED,
#       feedbackList, extract_stack()]
#   ]
#   feedbackList comes back as [TwoDNestedTable]
#       after being cleared.
#   TwoDNestedTable holds:
#       ['CL'] + attributeNamesInOrderofPresentation in row[0] as header
#       [clusterNumber] + DataRows in attributeNamesInOrderofPresentation
#       Arguments into yield:
#           attributeNamesInOrderofDataRowsHeader is header for allDataRows
#           attributeNamesInOrderofPresentation is reorder of those ^^^
#               ^^^^^ None defaults to attributeNamesInOrderofDataRowsHeader.
#               ^^^^^ A subset of attribute names puts them first.
#           attributeReducersInOrderofPresentation are unary functions such as
#               mean, mode, median, etc. to be applied positionally
#               according to attributeNamesInOrderofPresentation.
#               These can be custom functions to select some type of centroid.
#               They are for presentation.
#               An argument of 2-tuple (reduceNums, reduceText) applies
#                   reduceNums to numeric columns and reduceText to nominals.
#               None signifies (round(mean(),6, mode) for numbers and text.
#
    tracefile.close()
    sys.exit(0)
