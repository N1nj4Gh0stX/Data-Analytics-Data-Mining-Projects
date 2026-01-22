#       makefile for CSC523f24ClassifyAssn1 assignment 4 project
#       Dr. Dale Parson. Fall 2023. Due December 8, 2023.

all:		test

TARGET = CSC523f24ClassifyAssn1
include ./makelib
DPOS := $(DPARSON)

build:

test:	clean
	/bin/rm -f *.csv.ref CSC523F24Assn1Handout.csv.gz
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1Handout.csv.gz CSC523F24Assn1Handout.csv.gz
	$(PYTHON) CSC523f24ClassifyAssn1_main.py CSC523f24DistributionsTrace.txt CSC523f24DistributionsStructured.txt CSC523f24DistributionsSummary.txt CSC523f24ClassifyAssn1_generator CSC523F24Assn1Handout.csv.gz
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1Student.csv.ref CSC523F24Assn1Student.csv.ref
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1StudentShuffled.csv.ref CSC523F24Assn1StudentShuffled.csv.ref
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1Tiny.csv.ref CSC523F24Assn1Tiny.csv.ref
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1MinAttrs.csv.ref CSC523F24Assn1MinAttrs.csv.ref
	diff --ignore-trailing-space --strip-trailing-cr CSC523F24Assn1Student.csv CSC523F24Assn1Student.csv.ref > CSC523F24Assn1Student.csv.dif
	diff --ignore-trailing-space --strip-trailing-cr CSC523F24Assn1StudentShuffled.csv CSC523F24Assn1StudentShuffled.csv.ref > CSC523F24Assn1StudentShuffled.csv.dif
	diff --ignore-trailing-space --strip-trailing-cr CSC523F24Assn1MinAttrs.csv CSC523F24Assn1MinAttrs.csv.ref > CSC523F24Assn1MinAttrs.csv.dif
	diff --ignore-trailing-space --strip-trailing-cr CSC523F24Assn1Tiny.csv CSC523F24Assn1Tiny.csv.ref > CSC523F24Assn1Tiny.csv.dif
	sed -e 's/^TIME[^D]*DATA/DATA/' < CSC523f24DistributionsStructured.txt > CSC523f24DistributionsStructured.tmp
	diff --ignore-trailing-space --strip-trailing-cr CSC523f24DistributionsStructured.tmp CSC523f24DistributionsStructured.txt.ref > CSC523f24DistributionsStructured.dif
	diff --ignore-trailing-space --strip-trailing-cr CSC523f24DistributionsSummary.txt CSC523f24DistributionsSummary.txt.ref > CSC523f24DistributionsSummary.dif
	grep DATA CSC523f24DistributionsSummary.txt.ref | sort -rn -t' ' -k13rn | sed -e 's/^DATA/\nDATA/' | grep CLASSIFIER > CSC523f24ClassifyAssn1.sorted.ref
	echo '' >> CSC523f24ClassifyAssn1.sorted.ref
	# grep DATA CSC523f24DistributionsSummary.ref | sort -rn -t' ' -k13rn | sed -e 's/^DATA/\nDATA/' | grep REGRESSOR >> CSC523f24ClassifyAssn1.sorted.ref
	@echo
	@echo "TESTS PASS. Make sure to complete README.txt before make turnitin."

links:
	/bin/rm -f *.csv.ref CSC523F24Assn1Handout.csv.gz
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1Handout.csv.gz CSC523F24Assn1Handout.csv.gz
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1Student.csv.ref CSC523F24Assn1Student.csv.ref
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1StudentShuffled.csv.ref CSC523F24Assn1StudentShuffled.csv.ref
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1Tiny.csv.ref CSC523F24Assn1Tiny.csv.ref
	/bin/ln -s $(DPOS)/DataMine/CSC523F24Assn1MinAttrs.csv.ref CSC523F24Assn1MinAttrs.csv.ref

cutoff:
		grep CUTOFF CSC523f24DistributionsTrace.ref | sort -rn -t' ' -k6rn

student:
		grep 'STUDENT  *[1-9]' CSC523f24ClassifyAssn1_generator.py
clean:	subclean
	/bin/rm -f junk* *.pyc __pycache__/*
	/bin/rm -f *.out *.o *.dif *.out *.tmp tmp*
	/bin/rm -f CSC523f24DistributionsStructured.txt CSC523f24DistributionsSummary.txt 
	/bin/rm -f CSC523f24DistributionsTrace.txt *DEBUG*.csv
	/bin/rm -f CSC523F24Assn1Student.csv CSC523F24Assn1StudentShuffled.csv
	/bin/rm -f CSC523F24Assn1MinAttrs.csv CSC523F24Assn1Tiny.csv
	/bin/rm -f CSC523f24DistributionsStructured.txt CSC523f24DistributionsSummary.txt
	/bin/rm -f CSC523f24DistributionsTrace.txt CSC523*.csv.ref
	/bin/rm -f *.csv.ref CSC523F24Assn1Handout.csv.gz
