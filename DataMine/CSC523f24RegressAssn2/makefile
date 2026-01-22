#       makefile for CSC523f24RegressAssn2 assignment 2 project
#       Dr. Dale Parson. Fall 2024.

all:		test

TARGET = CSC523f24RegressAssn2
include ./makelib
DPOS := $(DPARSON)

build:

test:	clean
	/bin/rm -f *.csv.ref CSC223f24FRQDassn2.csv.gz CSC523F24Assn2Useful.csv
	/bin/ln -s $(DPOS)/DataMine/CSC223f24FRQDassn2.csv.gz CSC223f24FRQDassn2.csv.gz
	/bin/ln -s $(DPOS)/DataMine/CSC523f24Assn2Structured.txt.ref CSC523f24Assn2Structured.txt.ref
	PYTHONPATH=. $(PYTHON) CSC523f24RegressAssn2_main.py CSC523f24Assn2Trace.txt CSC523f24Assn2Structured.txt CSC523f24Assn2Summary.txt CSC523f24RegressAssn2_generator CSC223f24FRQDassn2.csv.gz
	/bin/ln -s $(DPOS)/tmp/$(STUDENT)_CSC523F24Assn2Useful.csv CSC523F24Assn2Useful.csv
	-/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn2Useful.csv.ref CSC523F24Assn2Useful.csv.ref
	diff --ignore-trailing-space --strip-trailing-cr CSC523f24Assn2Trace.txt CSC523f24Assn2Trace.txt.ref > CSC523f24Assn2Trace.dif
	diff --ignore-trailing-space --strip-trailing-cr CSC523F24Assn2Useful.csv CSC523F24Assn2Useful.csv.ref > CSC523F24Assn2Useful.dif
	sed -e 's/^TIME[^D]*DATA/DATA/' < CSC523f24Assn2Structured.txt > CSC523f24Assn2Structured.tmp
	diff --ignore-trailing-space --strip-trailing-cr CSC523f24Assn2Structured.tmp CSC523f24Assn2Structured.txt.ref > CSC523f24Assn2Structured.dif
	diff --ignore-trailing-space --strip-trailing-cr CSC523f24Assn2Summary.txt CSC523f24Assn2Summary.txt.ref > CSC523f24Assn2Summary.dif
	grep DATA CSC523f24Assn2Summary.txt.ref | sort -rn -t' ' -k13rn | sed -e 's/^DATA/\nDATA/' | grep CLASSIFIER > CSC523f24RegressAssn2.sorted.ref
	echo '' >> CSC523f24RegressAssn2.sorted.ref
	#grep DATA CSC523f24Assn2Summary.ref | sort -rn -t' ' -k13rn | sed -e 's/^DATA/\nDATA/' | grep REGRESSOR >> CSC523f24RegressAssn2.sorted.ref
	@echo
	@echo "TESTS PASS. Make sure to complete README.txt before make turnitin."

links:	clean
	/bin/rm -f *.csv.ref CSC223f24FRQDassn2.csv.gz
	/bin/ln -s $(DPOS)/DataMine/CSC223f24FRQDassn2.csv.gz CSC223f24FRQDassn2.csv.gz
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn2Useful.csv.ref CSC523F24Assn2Useful.csv.ref
	/bin/ln -s $(DPOS)/DataMine/CSC523f24Assn2Structured.txt.ref CSC523f24Assn2Structured.txt.ref

cutoff:
		grep CUTOFF CSC523f24Assn2Trace.ref | sort -rn -t' ' -k6rn

student:
		grep 'STUDENT  *[1-9].*%' CSC523f24RegressAssn2_generator.py | sed -e 's/^ *//'
clean:	subclean
	/bin/rm -f junk* *.pyc __pycache__/*
	/bin/rm -f *.out *.o *.dif *.out *.tmp tmp*
	/bin/rm -f CSC523f24Assn2Structured.txt CSC523f24Assn2Summary.txt 
	/bin/rm -f CSC523f24Assn2Trace.txt *DEBUG*.csv
	/bin/rm -f CSC523F24Assn2Useful.csv 
	/bin/rm -f CSC523f24Assn2Structured.txt CSC523f24Assn2Summary.txt
	/bin/rm -f CSC523f24Assn2Trace.txt CSC523*.csv.ref
	/bin/rm -f *.csv.ref CSC223f24FRQDassn2.csv.gz
	/bin/rm -f CSC523f24DistributionsStructured.txt
	/bin/rm -f CSC523f24DistributionsSummary.txt
	/bin/rm -f CSC523f24DistributionsTrace.txt
	/bin/rm -f CSC523f24Assn2Structured.txt.ref
	/bin/rm -f $(DPOS)/tmp/$(STUDENT)_CSC523F24Assn2Useful.csv CSC523F24Assn2Useful.csv
