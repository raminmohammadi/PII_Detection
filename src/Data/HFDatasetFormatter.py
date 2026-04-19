import os, sys, json, random, datetime, re
import pandas as pd
import numpy as np
from datasets import load_dataset
from nltk.tokenize import sent_tokenize, word_tokenize
import mlflow
import logging, warnings
from typing import List
from dataclasses import dataclass

#contains the required global variables
from HFDatasetFormatter_assets import *

## Setup log directory
current_directory = os.getcwd()
log_directory = os.path.join(current_directory, r'logs')
if not os.path.exists(log_directory):
    os.makedirs(log_directory)
    
## Setup logger
logger = logging.getLogger(__name__)
if not logger.handlers:

    file_hand_fd = logging.FileHandler(os.path.join(log_directory, '5414_HFDatasetFormatter.log'))
    custom_format = logging.Formatter('%(asctime)s : %(name)s : %(levelname)s : %(message)s')
    file_hand_fd.setFormatter(custom_format)
    logger.addHandler(file_hand_fd)
    logger.setLevel(logging.DEBUG)
    
@dataclass
class HFDatasetFormatter:
    """This Class does the following.
    1. Downloads a public dataset from https://huggingface.co/datasets/
    2. Formats it's NER tags as required for our PII Detection Model's calibration.
    3. Saves each datapoint(sentence or document, see args) as a json file.
    
    Note:
    1. Currently supports 16 datasets- keys in DATASET_TO_SUBSET_MAPPER in HFDatasetFormatter_assets
    2. For each new dataset, add it's name, subset names to DATASET_TO_SUBSET_MAPPER in HFDatasetFormatter_assets
    3. If new dataset has new NER Tags, update the UNIFIED_ENCODING_SMALL schema in HFDatasetFormatter_assets
    4. If new dataset has raw(unencoded) NER Tags, add it's name to RAW_DATASETS list in HFDatasetFormatter_assets
       e.g., 
       - encoded tags: [1, 1, 2, 3, 0, 0]
       - raw/unencoded tags: ['O', 'O', 'B-PER', 'I-PER' , '[PAD]', '[PAD]']
    5. If new dataset has NER tags in non-IOB2 notation, they are updated to match IOB2 notation.
       e.g.
       - For Privy dataset, the NER tags BILOU notaion are mapped to IOB2 notation.
           - `L` is given the same encoding as `I`
           - `U` is given the same encoding as `B`
       - For datasets without any notation for NER tags, all tags are encoding with `-B`
           e.g.,
           - `PER` -> `B=PER`, `LOC` -> `B-LOC`
    ------------------------------------------------------------------------------------
    
    Attributes:
        dataset_name: str, huggingface dataset name which is typically of the format `<project_name>/<dataset_name>`
        datapoint_type: str, {'sentence', 'document'}
            - 'sentence': 1 datapoint = 1 sentence
            - 'document': 1 datapoint = 1 document                
        min_sentence_count: int, default=None. Lower bound for `n`(please see below)
        max_sentence_count: int, default=None. Upper bound for `n`(please see below)
        
        n: random integer in the range [`min_sentence_count`, `max_sentence_count`] 
            - When `datapoint_type` = `document`, `n` is generated for each document and `n` random sentences(without repetition)
              are merged to create one document.
        
        subset_name: str, subset name
        default_mapping: dict id->tag, default NER encoding
        UNIFIED_ENCODING_SMALL: dict tag->id, new NER encoding for PII Detection
        is_rawtags: bool, True if the default NER tags are not encoded
        
    Methods:
        download_and_remap(): This is the main method.
    """
    
    dataset_name: str
    datapoint_type: str
    to_json: bool
    Slength: int
    min_non_zero_ratio: float
    min_sentence_count: int = None
    max_sentence_count: int = None
    sentence_split: bool = False
    bad_files = []
    

    def __post_init__(self):
        
        mlflow.set_tracking_uri("./mlruns")
        
        #mlflow.set_experiment(f"{self.dataset_name}")
        #self.experiment_id = mlflow.create_experiment(f"{self.dataset_name}")
    
        current_time = datetime.datetime.now().strftime("%y%m%d_%H%M%S")
        experiment_name = f"{self.dataset_name}_{current_time}"    
        self.experiment_id = mlflow.create_experiment(f"{experiment_name}")
        
        if self.dataset_name in DATASET_TO_SUBSET_MAPPER.keys():
            
            logger.info(f"Downloading dataset: '{self.dataset_name}' from Hugging Face...")
            self.download_and_remap(self.dataset_name, self.datapoint_type)
        
        elif self.dataset_name == 'all':
            
            logger.info(f" Downloading all datasets in DATASET_TO_SUBSET_MAPPER from Hugging Face...")
            for dataset_name in list(DATASET_TO_SUBSET_MAPPER.keys()):
                self.download_and_remap(dataset_name, self.datapoint_type)
        else:
            logger.error(f"The dataset: '{self.dataset_name}' is not supported. See instructions in docstring for adding new datasets.\n\n")
            raise ValueError(f"The dataset: '{self.dataset_name}' is not supported. See instructions in docstring for adding new datasets.")

        
    def download_and_remap(self,
                           dataset_name: str,
                           datapoint_type: str):
        """Downloads a huggingface dataset and formats datapoints as per `datapoint_type`.
        -----
        Args:
            dataset_name: str, huggingface dataset name which is typically of the format `<project_name>/<dataset_name>`
            datapoint_type: str, {'sentence', 'document'}
                - 'sentence': 1 datapoint = 1 sentence
                - 'document': 1 datapoint = 1 document           
        Returns:
            None: creates json files at  ./datasets_as_sentences/<dataset_name>/<split>/
                  e.g.: ./datasets_as_sentences/<dataset_name>/<split>/<example_#>-<dataset_name>-<subset_name>-<split>.csv
        """
        
        try:
            subset_names = DATASET_TO_SUBSET_MAPPER[dataset_name]
            default_mapping = DEFAULT_ENCODINGS[dataset_name]         
            is_rawtags = dataset_name in RAW_DATASETS
        except Exception as e:
            logger.error(f"Error: {e}")
            logger.error(f"The dataset: '{dataset_name}' might not be specified in DEFAULT_ENCODINGS. See instructions in docstring.\n\n")
            raise ValueError(f"Error:{e}")
            raise ValueError(f"The dataset: '{dataset_name}' might not specified in DEFAULT_ENCODINGS. See instructions in docstring.")
            
        if not subset_names:
            subset_names = [None]
            logger.info(f"The dataset: '{dataset_name}' has no listed subsets in DATASET_TO_SUBSET_MAPPER.")
            
        for subset_idx, subset_name in enumerate(subset_names): # looping over each subset

            with mlflow.start_run(experiment_id=self.experiment_id,
                                  run_name= f"{dataset_name}_subset_{subset_idx+1}"):
                
                params = {
                    "dataset_name": dataset_name,
                    "subset_name": subset_name,
                    "datapoint_type": self.datapoint_type,
                    "min_sentence_count": self.min_sentence_count,
                    "max_sentence_count": self.max_sentence_count,
                    "subset_name": subset_name,
                    "is_rawtags": is_rawtags,
                    "n_NERtags": len(DEFAULT_ENCODINGS[dataset_name].keys())
                }
                try:
                    logger.info(f"Downloading subset: '{subset_name}'...")
                    
                    dataset = load_dataset(dataset_name, subset_name)
                    dataset.set_format(type="pandas")
                    
                    logger.info(f"Downloaded subset: '{subset_name}'.")
                except Exception as e:
                    
                    logger.error(f"Error while downloading subset: {subset} - {e}\n\n")
                    raise ValueError(f"Error while downloading subset: {subset} - {e}")

                params['split_names'] = ",".join(list(dataset.keys())) 
                for split in dataset.keys(): # looping over each split : typically {train, validation, test} 
                            
                    if dataset_name == 'Babelscape/wikineural' and 'en' not in split:
                        continue
                    
                    if dataset_name == 'tner/tweetner7':
                        if split not in ['train_all', 'validation_2020', 'validation_2021', 'test_2020', 'test_2021',]:
                            continue
                    
                    df = dataset[split][:]
                    
                    if 'test' in split or 'production' in split:
                        params[f"n_test"] = df.shape[0]
                    elif 'train' in split:
                        params[f"n_train"] = df.shape[0]  
                    elif 'val' in split:
                        params[f"n_validation"] = df.shape[0]
                    else:
                        params[f"n_{split}"] = df.shape[0]
                    logger.info(f"Formatting split: {split}, size: {df.shape}") 
    
                    if dataset_name == 'joelito/mapa': # special case
                        df = df[df['language']=='en']
    
                    if dataset_name == 'conll2012_ontonotesv5': # special case
    
                        if datapoint_type == 'sentence':
                            df = pd.DataFrame({'text': [ " ".join(d['words']) for arr in df['sentences'] for d in arr],
                                               'ner_tags': [d['named_entities'].tolist() for arr in df['sentences'] for d in arr]})
                        elif datapoint_type == 'document':
                            df['text'] = df['sentences'].apply(lambda row: ' '.join([' '.join(dic['words']) for dic in row]) )
                            df['ner_tags'] = df['sentences'].apply(lambda row: np.concatenate([dic['named_entities'] for dic in row]))
                    else: # for rest all datasets
    
                        # normalizing column names
                        if 'ner_tags' not in df.columns:
                            df = df.rename(columns={'ner_tags': 'ner_tags',
                                                    'tags': 'ner_tags',
                                                    'coarse_grained': 'ner_tags',
                                                    'ner': 'ner_tags' })
                            if 'ner_tags' not in df.columns:
                                logger.error(f"'ner_tags' not found in column names. Update the rename\
                                map for ner_tags with the column from {df.columns}.\n\n")
                                raise ValueError(f"'ner_tags' not found in column names. Update\
                                the rename map for ner_tags with the column from {df.columns}.")
                                
                        if 'tokens' not in df.columns:
                            df = df.rename(columns={'words': 'tokens',
                                                    'split_text': 'tokens'})
                            if 'tokens' not in df.columns:
                                logger.error(f"'tokens' not found in column names.\
                                Update the rename map for tokens with the column from {df.columns}.\n\n")
                                raise ValueError(f"'tokens' not found in column names.\
                                Update the rename map for tokens with the column from {df.columns}.")
                        
                        df['text'] = df['tokens'].str.join(" ")

                    # Remapping NER tags
                    if is_rawtags: 
                        logger.info(f"{dataset_name} is specified to have raw tags.")
                        try:
                            df['ner_tags'] = df['ner_tags'].apply(lambda seq: mapper(seq,
                                                                                     is_rawtags))
                        except Exception as e:
                            logger.error(f"Error while remapping NER tags - {e}")
                            logger.error("Check instructions in docstring for new datasets.\n\n")
                    else:
                        logger.info(f"{dataset_name} is specified to have encoded tags.")
                        try:
                            df['ner_tags'] = df['ner_tags'].apply(lambda seq: mapper(seq,
                                                                                     is_rawtags,
                                                                                    default_mapping))
                        except Exception as e:
                            logger.error(f"Error while remapping NER tags - {e}")
                            logger.error("Check instructions in docstring for new datasets.\n\n")
    
                    df = df[['text', 'ner_tags']]

                    if datapoint_type == 'sentence':
                        
                        try:
                            logger.info(f"Saving datapoints as sentences into json files...")
                            logger.info(f"Dataset size is {df.shape}")
                            self.save_sentences_to_txt(df, dataset_name.split('/')[-1],  subset_name, split)
                            logger.info(f"Successfully saved datapoints as sentences into json files")
                        except Exception as e:
                            logger.error(f"Error in fuction 'save_sentences_to_txt()' - {e}\n\n")
                    
                    elif datapoint_type == 'document':
                    
                        try:
                            logger.info(f"Saving datapoints as documents into json files...")
                            self.merge_sentences_and_save_to_jsons(df, dataset_name.split('/')[-1],  subset_name, split)
                            logger.info(f"Successfully saved datapoints as documents into json files")
                        except Exception as e:
                            logger.error(f"Error in fuction 'merge_sentences_and_save_to_jsons()' - {e}\n\n")
                mlflow.log_params(params)
                
            dataset.cleanup_cache_files() #deletes cache files to save memory
            if self.datapoint_type == "sentence":
                logger.info(f"Successfully daved dataset: {dataset_name} at './datasets_as_sentences/'\n\n")
            elif self.datapoint_type=="document":
                logger.info(f"Successfully daved dataset: {dataset_name} at './datasets_as_documents/'\n\n")
            
        
    def save_sentences_to_txt(self,
                                dataframe: pd.DataFrame,
                                dataset_name: str,
                                subset_name: str,
                                split: str):
        """Saves each row(sentence) of the dataframe into a json file"""

        # creates folder if not exist
        if 'val' in split:
            split = 'validation'
        elif 'train' in split:
            split = 'train'
        else:
            split = 'test'
        if not os.path.exists(os.path.join("../../../PII_detection_data/datasets_as_sentences_IOB_short", split) ):
            os.makedirs(os.path.join("../../../PII_detection_data/datasets_as_sentences_IOB_short", split))

        for idx, row in dataframe.iterrows():
            text = row['text']
            entities = row['ner_tags']
            months = ['january', 'february', 'march', 'april', 'may', 'june', 'july',
                  'august', 'september', 'october', 'november', 'december']
            
            terms = text.split()
            updated_words = []
            updated_entities = []
            for word, entity in zip(terms, entities):
                word, entity = fixTagsIDX(word, entity)
                if len(word) == 0:
                    continue
                if word[0] == 'the':
                    entity[0] = 1
                    updated_words.extend(word)
                    updated_entities.extend(entity)
                elif is_valid_date(word[0]):
                    entity[0] = 8
                    updated_words.extend(word)
                    updated_entities.extend(entity)
                elif word[0].lower() in months:
                    entity[0] = 8
                    updated_words.extend(word)
                    updated_entities.extend(entity)
                elif is_valid_full_year(word[0]):
                    entity[0] = 8
                    updated_words.extend(word)
                    updated_entities.extend(entity)                
                else:
                    updated_words.extend(word)
                    updated_entities.extend(entity)

            words = []
            entities_ = []
            prev_tag = None
            for i, (word, tag) in enumerate(zip(updated_words, updated_entities)):
                if word.lower() == 'the':
                    tag = 1
                if prev_tag == None:
                    words.append(word)
                    entities_.append(tag)
                    if tag != 1 and tag % 2 == 0:
                        prev_tag = tag  
                elif prev_tag == 8:
                    if is_valid_year(str(word)):
                        words.append(word)
                        entities_.append(9)
                        if tag != 1 and tag % 2 == 0:
                            prev_tag = tag
                    elif is_valid_month(str(word)):
                        words.append(word)
                        entities_.append(9)
                        if tag != 1 and tag % 2 == 0:
                            prev_tag = tag
                elif prev_tag and tag == prev_tag:
                    words.append(word)
                    entities_.append(tag + 1)
                    # prev_tag = tag
                elif tag == 1 or tag != prev_tag:
                    words.append(word)
                    entities_.append(tag)
                    prev_tag = None
                else:
                    words.append(word)
                    entities_.append(tag)
                    if tag % 2 == 0:
                        prev_tag = tag                    
                    
            text = ' '.join(words)
            subsets = splitData(text, entities_, to_json = self.to_json, number_of_words = self.Slength,
                                sentence_split = self.sentence_split, min_non_zero_ratio = self.min_non_zero_ratio)
            if len(subsets)==0:
                continue
            for i, merged_data in enumerate(subsets):
                if self.to_json:
                    json_file_name = os.path.join("../../../PII_detection_data/datasets_as_sentences_json", 
                                                  split, f"_{dataset_name}_{idx}_{i}.json")
                    with open(json_file_name, 'w') as json_file:
                        json.dump(merged_data, json_file, indent=4)
                else:
                    file_name = os.path.join("../../../PII_detection_data/datasets_as_sentences_IOB_short", 
                                             split, f"_{dataset_name}_{idx}_{i}.txt")
                    with open(file_name, 'w') as text_file:
                        text_file.write(merged_data)
                        text_file.close()
                        
    def merge_sentences_and_save_to_jsons(self,
                                          dataframe: pd.DataFrame,
                                          dataset_name: str,
                                          subset_name: str,
                                          split: str):
        """Randomly merges n sentences(without repetition) into a text and saves it
        as a json file until the entire dataframe is consumed.

        `n` is a random number chosen in range [`min_sentence_count`, `max_sentence_count`]    
        """

        num_rows = len(dataframe)
        file_idx = 0

        while num_rows > 0:
            n = random.randint(self.min_sentence_count, self.max_sentence_count)
            num_samples = min(n, num_rows)

            sampled_rows = dataframe.sample(num_samples, replace=False)
            sampled_rows = sampled_rows[pd.notna(sampled_rows['ner_tags'])]

            merged_text = " ".join(sampled_rows['text'])
            concatenated_entities = np.concatenate(sampled_rows['ner_tags'].values)
                
            if (len(merged_text.split()) == len(concatenated_entities)):
                months = ['january', 'february', 'march', 'april', 'may', 'june', 'july',
                  'august', 'september', 'october', 'november', 'december']
                terms = merged_text.split()
                updated_words = []
                updated_entities = []

                for word, entity in zip(terms, concatenated_entities):
                    word, entity = fixTagsIDX(word, entity)
                    if len(word) == 0:
                        continue
                    if word[0].lower() == 'the':
                        entity[0] = 1
                        updated_words.extend(word)
                        updated_entities.extend(entity)
                    elif is_valid_date(word[0]):
                        entity[0] = 8
                        updated_words.extend(word)
                        updated_entities.extend(entity)
                    elif word[0].lower() in months:
                        entity[0] = 8
                        updated_words.extend(word)
                        updated_entities.extend(entity)
                    elif is_valid_full_year(word[0]):
                        entity[0] = 8
                        updated_words.extend(word)
                        updated_entities.extend(entity)                
                    else:
                        updated_words.extend(word)
                        updated_entities.extend(entity)

                if dataset_name in ['few-nerd', 'broad_twitter_corpus', 'fin', 'polyglot_ner']:
                    words = []
                    entities_ = []
                    prev_tag = None
                    for i, (word, tag) in enumerate(zip(terms, concatenated_entities)):
                        if word.lower() == 'the':
                            tag = 1
                        if prev_tag == None:
                            if is_valid_year(str(word)):
                                words.append(word)
                                entities_.append(8)
                                prev_tag = tag  
                            else:
                                words.append(word)
                                entities_.append(tag)
                                if tag != 1 and tag % 2 == 0:
                                    prev_tag = tag  
                        elif prev_tag == 8:
                            if is_valid_year(str(word)):
                                words.append(word)
                                entities_.append(9)
                                if tag != 1 and tag % 2 == 0:
                                    prev_tag = tag
                            elif is_valid_month(str(word)):
                                words.append(word)
                                entities_.append(9)
                                if tag != 1 and tag % 2 == 0:
                                    prev_tag = tag
                            else:
                                words.append(word)
                                entities_.append(tag)
                                if tag != 1 and tag % 2 == 0:
                                    prev_tag = tag
                        elif prev_tag and tag == prev_tag:
                            words.append(word)
                            if tag != 1:
                                entities_.append(tag + 1)
                            else:
                                entities_.append(tag)
                                prev_tag = None
                        elif tag == 1 or tag != prev_tag:
                            words.append(word)
                            entities_.append(tag)
                            prev_tag = None
                        else:
                            words.append(word)
                            entities_.append(tag)
                            if tag % 2 == 0:
                                prev_tag = tag    

                    
                                
                    text = ' '.join(words)
                    subsets = splitData(text, entities_, to_json = self.to_json, number_of_words = self.Slength,
                                        sentence_split = self.sentence_split, min_non_zero_ratio = self.min_non_zero_ratio)
                
                else:
                    text = ' '.join(updated_words)
                    subsets = splitData(text, updated_entities, to_json = self.to_json, number_of_words = self.Slength,
                                        sentence_split = self.sentence_split, min_non_zero_ratio = self.min_non_zero_ratio)

                if len(subsets)==0:
                    print('the size was 0')
                    continue
                    
                for i, merged_data in enumerate(subsets):
                    if self.to_json:
                        json_file_name = os.path.join("../../../PII_detection_data/datasets_as_sentences_json", 
                                                      split, f"_{dataset_name}_{num_rows}_{i}.json")
                        with open(json_file_name, 'w') as json_file:
                            json.dump(merged_data, json_file, indent=4)
                    else:
                        file_name = os.path.join("../../../PII_detection_data/datasets_as_sentences_IOB_short", 
                                                 split, f"_{dataset_name}_{num_rows}_{i}.txt")
                        with open(file_name, 'w') as text_file:
                            text_file.write(merged_data)
                            text_file.close()
                        
                               
                num_rows -= num_samples
                file_idx += 1
            else:
                print('bad file')
                self.bad_files[dataset_name].append(file_idx)

def is_valid_date(x):
    # American, European, and hyphenated date formats
    pattern = r'^(0?[1-9]|1[0-2])[\/\.-](0?[1-9]|1\d|2\d|3[01])[\/\.-]((19|20)\d{2}|[0-9]{2})$|^((19|20)\d{2}|[0-9]{2})[\/\.-](0?[1-9]|1[0-2])[\/\.-](0?[1-9]|1\d|2\d|3[01])$'
    return bool(re.match(pattern, x))

def split_text_with_tags(texts, tags, max_words=64):
    updated_splits = []
    updated_tags = []
    new_split = None
    new_tag = []
    
    for text, tag in zip(texts, tags):
        if len(np.unique(tag)) == 1 and np.unique(tag) == 1:
            continue
        if len(text.split(" ")) > max_words:
            updated_splits.extend([" ".join(text.split()[j*max_words:(j+1)*max_words]) for j in range((len(text.split()) // max_words) + 1)])
            updated_tags.extend([tag[j*max_words:(j+1)*max_words] for j in range((len(tag) // max_words) + 1)])
        if len(text.split(" ")) == max_words:
            updated_splits.append(text)
            updated_tags.append(tag)
        if len(text.split(" ")) <= 1 or text == "":
            continue
        if len(text.split(" ")) < max_words and not new_split:
            new_split = text
            new_tag.extend(tag)
        elif len(text.split(" ")) < max_words and new_split:
            new_split += " "
            new_split += text
            new_tag.extend(tag)
            if len(new_split.split(" ")) >= max_words:
                updated_splits.append(new_split)
                updated_tags.append(new_tag)
                new_split = None
                new_tag = []
                
    if new_split:
        if len(np.unique(new_tag)) == 1 and np.unique(new_tag) == 1:
            return updated_splits, updated_tags
            
        updated_splits.append(new_split)
        updated_tags.append(new_tag)
        new_split = None
        new_tag = []   

    return updated_splits, updated_tags

def splitData(texts, entities, number_of_words = 64, to_json = False, 
              sentence_split = True, min_non_zero_ratio = 0.2):
    # texts = re.split(';|\. ', texts)
    if sentence_split:
        texts = sent_tokenize(texts)
    else:
        texts = [texts]
    lengths = [len(s.split()) for s in texts] 
    j = 0
    tags = []
    for k in lengths:
        tags.append(entities[j:j+k])
        j+=k
    del j

    texts, tags = split_text_with_tags(texts, tags, max_words=number_of_words)

    if to_json:
        splits = [{'text':text.strip(), 'entities': ",".join([str(x) for x in tag])} for text, 
              # tag in zip(texts, tags) if (len(tag) == len(text.strip().split())) & (len(tag) > 6) & (isDense(tag) | contains_patient_info(tag))]    
              tag in zip(texts, tags) if (len(tag) == len(text.strip().split())) & (len(np.unique(tag)) > 1)] # & (isDense(tag)) | contains_patient_info(tag))] 
    else:
        # splits = [text.strip() + "<TEXT_ENDS_HERE>" + ",".join([str(x) for x in tag]) for text, 
        #       tag in zip(texts, tags) if (len(tag) == len(text.strip().split())) & (len(tag) > 6) & (isDense(tag) | contains_patient_info(tag))]

        splits = [text.strip() + "<TEXT_ENDS_HERE>" + ",".join([str(x) for x in tag]) for text, 
              tag in zip(texts, tags) if (len(tag) == len(text.strip().split())) & (len(np.unique(tag)) > 1)] # & (isDense(tag)) | contains_patient_info(tag))]

    return splits

def contains_patient_info(l):
    freq = dict((x,(l.count(x)/len(l))) for x in set(l))
    # if any([x in freq for x in [2, 6, 7, 16, 17, 24, 25, 26, 27, 28, 29, 30, 31, 32, 36, 37, 38, 39]]):
    if any([x in freq for x in [16, 17, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]]):
        return True
    else:
        return False
        

def flatten_list(t):
    flattened = []
    for i, item in enumerate(t):
        if isinstance(item[0], list):
            flattened.extend(flatten_list(item))
        else:
            flattened.append(item)
    return flattened

def flatten_texts(t):
    flattened = []
    for item in t:
        if isinstance(item, list):
            flattened.extend(flatten_texts(item))
        else:
            flattened.append(item)
    return flattened
    
def isDense(l):
    freq = dict((x,(l.count(x)/len(l))) for x in set(l))
    if 1 in freq:
        if freq[1] >= 0.5:
            return False
        else:
            return True
    else:
        return True


def splitComplicatedWords(x):
    if x['entity'] == 'OTHER':
        return ['OTHER'] * len(x['term'])
    elif x['entity'] == 'DATE':
        tags = ['B-DATE' if any([j in x['term'][i] for j in ['/', '-']]) else 'OTHER' for i in range(len(x['term']))]
        return tags
    else:
        if (isinstance(x['term'], list) and len(x['term']) == 1) or isinstance(x['term'], str):
            return ['B-'+x['entity']]
        else:
            tag = x['entity']
            tags = ['B-'+tag if i == 0 else 'I-'+tag for i in range(len(x['term']))]
            return tags

def splitComplicatedWordsIdx(word, tag):
    word = re.split()
    if x['entity'] == 0:
        return [0] * len(x['term'])
    elif x['entity'] == 8:
        tags = [8 if '/' in x['term'][i] else 0 for i in range(len(x['term']))]
        return tags
    else:
        if (isinstance(x['term'], list) and len(x['term']) == 1) or isinstance(x['term'], str):
            return [x['entity']]
        tag = x['entity']
        tags = [tag if i == 0 else tag+1 for i in range(len(x['term']))]
        return word, tags

def splitWord(word):
    # Define the regular expression pattern
    pattern = r'[#:=;, ]'
    # Find all occurrences of the pattern, including delimiters
    result = re.findall(r'[^#:=;,\s]+|[#:=;, ]', word)
    result = [x for x in result if x not in [' ', ',']]
    return result
    
def fixTagsIDX(word, tag):
    # Define the regular expression pattern
    pattern = r'[#:;, ]'
    # Find all occurrences of the pattern, including delimiters
    result = re.findall(r'[^#:;,\s]+|[#:;, ]', word)
    result = [x for x in result if x not in [' ', ',', "\"", "'", "''","``", "`"]]
    if tag == 1:
        return result, [1] * len(result)
    else:
        if (isinstance(result, list) and len(result) == 1) or isinstance(result, str):
            return result, [tag]
        tags = [tag if i == 0 else tag+1 for i in range(len(result))]
        return result, tags


# def tagger(x):
#     try:
#         return UNIFIED_ENCODING_MEDICAL[x]
#     except:
#         return UNIFIED_ENCODING_MEDICAL['OTHER']

# def mapper(entities, is_rawtags, default_mapping = None):
#     if is_rawtags:
#         entities = [tagger(id) for id in entities]
#     else:
#         entities = [tagger(default_mapping[id]) for id in entities]
#     return entities


def tagger(x):
    try:
        return UNIFIED_ENCODING_MEDICAL_IOB_SHORT[x]
    except:
        return UNIFIED_ENCODING_MEDICAL_IOB_SHORT['OTHER']

def mapper(entities, is_rawtags, default_mapping = None):
    if is_rawtags:
        entities = [tagger(id) for id in entities]
    else:
        entities = [tagger(default_mapping[id]) for id in entities]
    return entities

def drop_empty(tags, texts):
    idxs = []
    for i, (tag, text) in enumerate(zip(tags, texts)):
        if len(tag) == 0:
            idxs.append(i)

    for idx in reversed(idxs):  
        del tags[idx]
        del texts[idx]
        
    return tags, texts


def is_valid_month(month_str):
    # Define a regular expression pattern to match 01 to 12
    pattern = r'^(0?[1-9]|1[0-2])$'
    return bool(re.match(pattern, month_str))
        
    
def is_valid_year(year_str):
    # Define a regular expression pattern to match years between 1900 and 2024
    pattern = r'^(19\d{2}|20[01]\d|202[0-4])$|^(\d{2})$'
    return bool(re.match(pattern, year_str)) and year_str != "00"

def is_valid_full_year(year_str):
    # Define a regular expression pattern to match years between 1900 and 2024
    pattern = r'^(19\d{2}|20[01]\d|202[0-4])$'
    return bool(re.match(pattern, year_str))
    
    