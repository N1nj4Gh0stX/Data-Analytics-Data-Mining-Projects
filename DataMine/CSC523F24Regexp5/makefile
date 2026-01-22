#       makefile for CSC523 Fall2024 Assignment 5.
#       Derived from CSC558F24Assn2_Automated automated assignment 2 project.
#       Dr. Dale Parson. Fall 2024.

all:		test

TARGET = CSC523F24Regexp5
include ./makelib
DPOS := $(DPARSON)

build:

test:	clean
	/bin/ln -s $(DPARSON)/DataMine/CSC223f24FRQDassn2.arff.gz CSC223f24FRQDassn2.arff.gz
	PYTHONPATH=. $(PYTHON) CSC523F24Regexp5.py  2>&1| grep -v "WARNING: Failed to load implementation"  | grep -v "com.github.fommil"
	PYTHONPATH=. $(PYTHON) diffcsvWgz.py tempDataFiles/CSC558Assn2Dupl.arff $(DPARSON)/DataMine/CSC558Assn2Dupl.arff.gz
	bash diffParsedFiles.sh
	@echo "Tests PASS"

clean:	subclean
	/bin/rm -rf ./__pycache__/* rawAnalysis/* *.dif junk*
	/bin/rm -f CSC558Assn2Wavetype.arff.gz CSC558Assn2Dupl.arff.gz
	/bin/rm -rf parsedAnalysis/* tempDataFiles/* CSC223f24FRQDassn2.arff.gz

student:
	grep 'STUDENT .*%' CSC523F24Regexp5.py | sed -e 's/^ *//'
