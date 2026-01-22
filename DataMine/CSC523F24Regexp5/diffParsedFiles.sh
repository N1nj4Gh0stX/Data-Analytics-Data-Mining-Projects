#! /usr/bin/bash
# diffParsedFiles.sh compares files in parsedAnalysis to files in reffiles.
# D. Parson, 11/26/2024

diffs=0

for f in `ls ./parsedAnalysis`
do
	diff --ignore-trailing-space --strip-trailing-cr ./parsedAnalysis/$f reffiles/$f > $f.txt.dif
    if [ $? -ne 0 ]
    then
        echo
        echo "ERROR detected in ${f}" 1>&2
        echo "COMPARE ./parsedAnalysis/${f} reffiles/${f}"
        ls -lrt *.dif | tail -1 1>&2
        diffs=1
    fi
done
exit $diffs
