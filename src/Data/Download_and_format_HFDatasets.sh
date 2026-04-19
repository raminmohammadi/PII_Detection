#!/bin/bash

# The following 2 lines will generate all 16 datasets in 2 versions
# python3 HFDatasetGenerator.py 'all' 'sentence'
python3 HFDatasetGenerator.py 'all' 'document' 'False' '64' '0.1' 'True' '5' '10'

# # exs. for individual datasets 
# python3 HFDatasetGenerator.py 'conll2003' 'sentence'
# python3 HFDatasetGenerator.py 'tner/fin' 'sentence'
# python3 HFDatasetGenerator.py 'conll2003' 'document' '10' '20'
# python3 HFDatasetGenerator.py 'tner/fin' 'document' '10' '20'

# # exs. for incorrect inputs(failing scenarios)
# python3 HFDatasetGenerator.py 'new_dataset_not_added_to_assets' 'sentence'
# python3 HFDatasetGenerator.py 'conll2003' 'document'
# python3 HFDatasetGenerator.py 'conll2003' 'sentence' '10' '20'
