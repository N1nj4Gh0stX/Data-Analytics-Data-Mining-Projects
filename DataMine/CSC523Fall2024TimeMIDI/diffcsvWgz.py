# * /************************************************************/
# * Author:             Dale E. Parson
# * Creation Date:      September 7, 2024
# * Updated to work with .arff[.gz] files on 9/25/2025
# * Course:             Courses that create .csv.gz files not easily diffed.
# * Professor Name:     Dr. Dale E. Parson
# * Filename:           diffcsvWgz.py
# * /************************************************************/

import sys
from math import isclose
from arfflib_3_6 import readCSV, readARFF, ARFFtoCSV

__usage__ = 'python diffcsvWgz.py OUTPUT.csv[.gz] REFERENCE.csv[.gz]'

def __openCSVorARFF__(filename):
    try:
        if filename.endswith('.arff') or filename.endswith('.arff.gz'):
            attrmap, datarows = readARFF(filename, precision=6)
            # print('DEBUG datarows[0] BEFORE:',  datarows[0])
            attrmap, datarows, csvheader = ARFFtoCSV(attrmap, datarows)
            # print('\nDEBUG datarows[0] AFTER:',  datarows[0])
        elif filename.endswith('.csv') or filename.endswith('.csv.gz'):
            attrmap, datarows, csvheader, nameToCol, colToName, colToType = \
                readCSV(filename, precision=6)
        else:
            raise ValueError('INVALID file name not .csv[.gz] or .arff[.gz]: '
                + filename)
    except Exception as oops:
        sys.stderr.write('ERROR: ' + str(oops))
        sys.exit(1)
    return (csvheader, datarows)


if __name__ == '__main__':
    badrowlimit = 5
    badrowcount = 0
    if len(sys.argv) != 3 or sys.argv[1] == sys.argv[2]:
        raise SyntaxError('ERROR, USAGE: ' + __usage__)
    out_CSVheaderRow, out_dataset = __openCSVorARFF__(sys.argv[1])
    ref_CSVheaderRow, ref_dataset = __openCSVorARFF__(sys.argv[2])
    if out_CSVheaderRow != ref_CSVheaderRow:
        sys.stderr.write(str(sys.argv) + '\n')
        raise ValueError('ERROR attributes header mismatch between ' + sys.argv[1] + ' and '
            + sys.argv[2])
    if len(out_dataset) != len(ref_dataset):
        sys.stderr.write(str(sys.argv) + '\n')
        raise ValueError('ERROR data row count mismatch between ' + sys.argv[1]
            + ':' + str(len(out_dataset)) + ' and ' + sys.argv[2] + ':'
            + str(len(ref_dataset)))
    for ix in range(0, len(out_dataset)):
        if out_dataset[ix] != ref_dataset[ix]:
            # sys.stderr.write('ERROR: MISMATCH DATA AT ROW ' + str(ix+1) + ':\n\t< '
                # + str(out_dataset[ix]) + '\n\t> ' + str(ref_dataset[ix]) + '\n')
            if len(out_dataset[ix]) != len(ref_dataset[ix]):
                sys.stderr.write('\tlen of output row='
                    + str(len(out_dataset[ix])) + ' reference row='
                        + str(len(ref_dataset[ix])) + '\n')
                badrowcount += 1
            else:
                for col in range(0,len(out_dataset[ix])):
                    print(f"DEBUG: Column mismatch at index {ix+1}, attribute '{out_CSVheaderRow[col]}'")
                    print(f"DEBUG: Output value: {out_dataset[ix][col]}, Reference value: {ref_dataset[ix][col]}")
                    if out_dataset[ix][col] != ref_dataset[ix][col]:
                        print(f"DEBUG: Row mismatch detected at index {ix+1}")
                        print(f"DEBUG: Output row: {out_dataset[ix]}")
                        print(f"DEBUG: Reference row: {ref_dataset[ix]}")
                        if (isinstance(out_dataset[ix][col],str) 
                            or isinstance(ref_dataset[ix][col],str)
                            or not isclose(out_dataset[ix][col],
                                ref_dataset[ix][col],
                                    rel_tol=.01, abs_tol=.001)):
                            sys.stderr.write('\tMismatch at attribute '
                                + out_CSVheaderRow[col] + ' < '
                                + str(out_dataset[ix][col]) + ' > '
                                + str(ref_dataset[ix][col])
                                + ' LINE ' + str(ix+1)
                                + '\n')
                            badrowcount += 1
            if badrowcount == badrowlimit:
                sys.stderr.write(str(sys.argv) + '\n')
                raise ValueError('FIRST ' + str(badrowcount)
                    + ' ROW MISMATCH ERRORS, COMPARISON STOPPED ON '
                    + sys.argv[1] + ' AND ' + sys.argv[2])
    if badrowcount > 0:
        sys.stderr.write(str(sys.argv) + '\n')
        raise ValueError('TOTAL ' + str(badrowcount)
            + ' ROWS MISMATCH ERRORS ON ' + sys.argv[1] + ' AND '
            + sys.argv[2])
    sys.exit(0)
        
