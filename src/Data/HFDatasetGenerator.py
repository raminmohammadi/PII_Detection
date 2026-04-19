import os, sys, datetime
from HFDatasetFormatter import *

if __name__ == '__main__':

    if len(sys.argv) < 2:
        raise ValueError(f"Insufficient arguments are passed.")
    
    dataset_name = sys.argv[1]
    datapoint_type = sys.argv[2]
    to_json = sys.argv[3].capitalize() == 'True'
    Slength = int(sys.argv[4])
    min_non_zero_ratio = float(sys.argv[5])    
    sentence_split = sys.argv[6] == 'True'
    
    if datapoint_type == 'sentence':
        if len(sys.argv) > 3:
            warnings.warn('For datapoint type sentence, extra arguments are passed which will be ignored.')            

        hf_dataset_formatter = HFDatasetFormatter(dataset_name=dataset_name,
                                                  to_json = to_json,
                                                  Slength = Slength,
                                                  min_non_zero_ratio = min_non_zero_ratio,
                                                  datapoint_type=datapoint_type,
                                                 sentence_split=sentence_split)
    elif datapoint_type == 'document':
        
        if len(sys.argv) < 4:
            raise ValueError('For datapoint type document, insufficient arguments are passed.')
        
        min_sentence_count = int(sys.argv[7])
        max_sentence_count = int(sys.argv[8])

        hf_dataset_formatter = HFDatasetFormatter(dataset_name=dataset_name,
                                                  datapoint_type=datapoint_type,
                                                  to_json = to_json,
                                                  Slength = Slength,
                                                  min_non_zero_ratio = min_non_zero_ratio,
                                                  sentence_split = sentence_split,
                                                  min_sentence_count=min_sentence_count,
                                                  max_sentence_count=max_sentence_count)
        print(hf_dataset_formatter.bad_files)
    else:
        raise ValueError(f"Unsupported datapoint type: {datapoint_type} is passed.")