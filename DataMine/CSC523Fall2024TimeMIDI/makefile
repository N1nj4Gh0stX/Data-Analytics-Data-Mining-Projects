#       makefile for CSC523Fall2024TimeMIDI assignment 4 project
#       Dr. Dale Parson. Fall 2024

all:		test

TARGET = CSC523Fall2024TimeMIDI
GZIP = /usr/bin/gzip
include ./makelib
DPOS := $(DPARSON)
PARSONFILES := $(DPOS)/DataMine
PARSONTMP := $(DPOS)/tmp
# FOLLOWING SET floating point comparison tolerance in diffarff.py
# REL_TOL Relative tolerance of .01%, ABS_TOL Absolute tolerance of 10**-6.
REL_TOL = 0.0001
ABS_TOL = 0.000001

build:	test

test:	clean
	/bin/rm -f CSC523Fall2024TimeMIDITrace.txt CSC523Fall2024TimeMIDISummary.txt CSC523Fall2024TimeMIDISummary.sorted.txt
	PYTHONPATH=. $(PYTHON) CSC523Fall2024TimeMIDI_main.py CSC523Fall2024TimeMIDITrace.txt CSC523Fall2024TimeMIDIStructured.txt CSC523Fall2024TimeMIDISummary.txt CSC523Fall2024TimeMIDI_generator fall2024concert_train.csv.gz fall2024concert_test.csv.gz CSC523assn3_train_fullag.csv CSC523assn3_test_fullag.csv
	PYTHONPATH=. $(PYTHON) diffcsvWgz.py CLEANED.fall2024concert_train.csv CLEANED.fall2024concert_train.ref.csv
	PYTHONPATH=. $(PYTHON) diffcsvWgz.py CLEANED.fall2024concert_test.csv CLEANED.fall2024concert_test.ref.csv
	$(GZIP) CSC523assn3_train_fullag.csv
	$(GZIP) CSC523assn3_test_fullag.csv
	PYTHONPATH=. $(PYTHON) diffcsvWgz.py CSC523assn3_train_fullag.csv.gz CSC523assn3_train_fullag.ref.csv.gz
	PYTHONPATH=. $(PYTHON) diffcsvWgz.py CSC523assn3_test_fullag.csv.gz CSC523assn3_test_fullag.ref.csv.gz
	diff --ignore-trailing-space --strip-trailing-cr CSC523Fall2024TimeMIDITrace.txt CSC523Fall2024TimeMIDITrace.txt.ref > CSC523Fall2024TimeMIDITrace.txt.dif
	diff --ignore-trailing-space --strip-trailing-cr CSC523Fall2024TimeMIDISummary.txt CSC523Fall2024TimeMIDISummary.txt.ref > CSC523Fall2024TimeMIDISummary.txt.dif
	diff --ignore-trailing-space --strip-trailing-cr CSC523Fall2024TimeMIDIStructured.txt CSC523Fall2024TimeMIDIStructured.txt.ref > CSC523Fall2024TimeMIDIStructured.txt.dif
	grep DATA CSC523Fall2024TimeMIDISummary.txt.ref | sort -rn -t' ' -k17 --stable | sed -e 's/^DATA/\nDATA/' | grep CLASSIFIER >> CSC523Fall2024TimeMIDISummary.sorted.txt.ref

adaboost:
	grep AdaBoost CSC523Fall2024TimeMIDISummary.txt.dif |  sort -rn -t' ' -k18 --stable | cut -d" " -f1-4,17-18

genmidi:	clean
	$(JYTHON) genmidi.py
	/bin/mv MIDIdata/*.arff .
	/bin/rm -f fall2024concert_train.arff.gz fall2024concert_test.arff.gz
	$(GZIP) fall2024concert_train.arff
	$(GZIP) fall2024concert_test.arff

clean:	subclean
	/bin/rm -f junk* *.pyc CSC523Fall202[24]TimeMIDITrace.txt CSC523Fall202[24]TimeMIDIOut.txt
	/bin/rm -f *.tmp *.o *.dif *.out __pycache__/*
	/bin/rm -f ./MIDIdata/* DEBUG*arff* debug*
	/bin/rm -f CSC523Fall2024TimeMIDITrace.txt
	/bin/rm -f CSC523Fall2024TimeMIDIStructured.txt
	/bin/rm -f CSC523Fall2024TimeMIDISummary.txt
	/bin/rm -f CSC523assn3_train_fullag.csv.gz
	/bin/rm -f CSC523assn3_test_fullag.csv.gz
	/bin/rm -f CLEANED.fall2024concert_train.csv
	/bin/rm -f CLEANED.fall2024concert_test.csv
	/bin/rm -f CSC523assn3_train_fullag.csv.gz
	/bin/rm -f CSC523assn3_test_fullag.csv.gz
	/bin/rm -rf .jython_cache

STUDENT:
	grep 'STUDENT [0-9].*%' CSC523Fall2024TimeMIDI_generator.py
