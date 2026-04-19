import sys, os
sys.path.append("../src/Data/")
from NERTagger import *
from HFDatasetFormatter_assets import *
from HFDatasetFormatter import drop_empty, tagger, mapper, splitComplicatedWords, flatten_texts, flatten_list, splitWord, is_valid_month, is_valid_year
import os
from dataclasses import dataclass, field
import glob
import pickle
from tqdm import tqdm, tqdm_pandas

import sys
from sklearn.model_selection import train_test_split
import dask
import dask.dataframe as dd
from dask.distributed import Client
from dask import delayed, compute

@dataclass
class AWSDataGenerator:
    files : field(default_factory = list)
    top_ethnicities_usa = ['white (non-hispanic)', 'african american/black', 'hispanic/latino', 'asian (including various asian ethnicities)',
                           'native american/alaska native', 'two or more races', 'other (including middle eastern, pacific islander, etc.)',
                           'german', 'irish', 'mexican', 'italian', 'polish', 'french', 'scottish', 'puerto rican', 'american indian', 'chinese',
                           'filipino', 'korean', 'japanese', 'vietnamese', 'indian (asian indian)', 'russian', 'cuban', 'dominican (dominican republic)',
                           'salvadoran', 'honduran', 'guatemalan', 'nicaraguan', 'colombian', 'venezuelan', 'peruvian', 'ecuadorian', 'brazilian',
                           'bolivian', 'chilean', 'uruguayan', 'paraguayan', 'argentinian', 'pakistani', 'bangladeshi', 'nigerian', 'jamaican', 
                           'haitian', 'trinidadian and tobagonian', 'guyanese', 'arab', 'iranian', 'hispanic', 'latino', 'caucasian', 'dominican', 'indian']
    
    clinicians_suffix = ['md','do','dds','dmd','dvm','dpm','pharmd','dc','psyd','dnp',
                         'dcn','dpt','od','dpsy','dsn','dhsc','dba','dha','dhed','dpa',
                         'ccp','pac','np','dnp','pa','gnp', 'cc', 'rn', 'ct']
    to_json: bool
    dataSet_name: str
    Slength: int
    IOB: bool
    min_non_zero_ratio: float


    def __post_init__(self):
        train_files = self.files[:int(0.6 * len(self.files))]
        dev_files = self.files[int(0.6 * len(self.files)):int(0.8 * len(self.files))]
        test_files = self.files[int(0.8 * len(self.files)):]
        
        for split_files, split_name in zip([train_files, dev_files, test_files], ['train', 'validation', 'test']):
            client = Client()
            delayed_dfs = [delayed(self.process)(dd.read_csv(file)) for file in split_files]
            # Trigger parallel execution using dask.compute
            split_dataframes = pd.concat(compute(*delayed_dfs)) 
            client.close()
            groups = split_dataframes.groupby("Sentence#")
            for idx, group in tqdm(enumerate(groups), colour = 'blue'):
                sentenceName = group[0]
                texts = " ".join(group[1]['term'])
                entities = group[1]['entity'].tolist()
                splits = splitData(texts, entities, number_of_words = self.Slength,
                                   to_json = self.to_json, sentence_split=True, 
                                   min_non_zero_ratio=self.min_non_zero_ratio)
                
                if len(splits) == 0:
                    print("Splits were empty")
                    continue
                else:
                    self.save_sentences_to_txt(splits, self.dataSet_name, split_name, sentenceName)


    def process(self, df):
        df['term'] = df['term'].apply(lambda x: re.sub(r'[^\w,./:;=% ]', "", str(x)))
        df.reset_index(drop=True, inplace=True)
        df = self.findPatientIndex(df)
        df['term'] = df['term'].apply(lambda x: self.replace_periods(x))
        df['entity'] = df.apply(lambda x: self.fixDateTags(x), axis=1)
        df['entity'] = df.apply(lambda x: self.fixIDTags(x), axis=1)
        df['entity'] = df.apply(lambda x: self.fixAgeTags(x), axis=1)
        df['entity'] = df.apply(lambda x: self.fixDatesTagsByValues(x), axis=1)
        # df['term'] = df['term'].apply(lambda x: re.split("=|,| ", str(x)))
        df['term'] = df['term'].apply(lambda x: splitWord(str(x)))

        df = df[df['term'].apply(lambda x: len(x) > 0)]
        if self.IOB:
            df['entity'] = df.apply(lambda x: splitComplicatedWords(x), axis=1) 
            df = df.explode(['term', 'entity']).reset_index(drop=True)
        else:
            df = df.explode('term')
        df = df[~df['term'].isin([',', '|', '=', ''])]
        df.reset_index(drop=True, inplace=True)
        # df['term'] = df['term'].apply(lambda x: re.split(r'([A-Za-z]+:)(.*)', str(x)))
        # if self.IOB:
        #     df['tags'] = df.apply(lambda x: splitComplicatedWords(x), axis=1) 
        #     df = df.explode(['term', 'tags']).reset_index(drop=True)
        # else:
        #     df = df.explode('term')
        # df = df[~df['term'] in[',', '|', '=', ''])]
        # df.reset_index(drop=True, inplace=True)
        to_drop_idx = self.deduplicate(df)
        df['term'] =  df['term'].apply(lambda x: str(x).replace("\(",
                                                           "").replace("(",
                                                                       "").replace("\)",
                                                                                   "").replace(")",
                                                                                               ""))

        df = df.drop(to_drop_idx)
        df.reset_index(drop=True, inplace=True)
        df['entity'] = df['entity'].apply(self.fixDeIOB)
        df = self.fix_tags(df)
        df = self.find_Doctors(df)
        df = self.find_DOB(df)           
        df = self.fix_Age(df)
        df = self.fix_ID(df)
        df = self.fix_Emails(df)
        df = self.fix_Gender(df)
        df = self.fix_Ethnicity(df)
        df = self.find_Patients(df)
        df = self.fixDates(df)
        
        df.loc[(df['entity'].isin(['B-NAME', 'I-NAME'])) & (df['term'].str.len() < 3), 'entity'] = 'OTHER'
        mrn_list = df.loc[df['entity'].isin(['B-MRN', 'I-MRN'])]['term'].tolist()
        mrn_list = [x.replace("MGH", "") for x in mrn_list if len(x) > 5]
        df.loc[df['entity'].isin(['B-MRN', 'I-MRN']), 'entity'] = 'OTHER'
        df.loc[df['term'].isin(mrn_list), 'entity'] = 'B-MRN'       
        df.loc[(df['term'] == 'M.D.') & (df['entity'].isin(['B-PATIENT', 'I-PATIENT'])), 'entity'] = 'OTHER'
        df.loc[(df['term'] == 'MGH') & (df['entity'].isin(['B-PATIENT', 'I-PATIENT'])), 'entity'] = 'B-ADDRESS'

        prev_tag = None
        for i in range(len(df)):
            if prev_tag:
                if df.loc[i, 'term'].lower() in ['and', 'the']:
                    df.loc[i, 'entity'] = 'OTHER'
                    prev_tag = None
                    continue
                if df.loc[i, 'term'].lower() == 'mgh':
                    df.loc[i, 'entity'] = 'B-ADDRESS'
                    prev_tag = 'B-ADDRESS'
                    continue
                if df.loc[i, 'entity'] == 'OTHER':
                    prev_tag = None
                    continue
                if prev_tag.split('-')[-1] == df.loc[i, 'entity'].split('-')[-1]:
                    if prev_tag == 'B-DATE':
                        if any([j in df.loc[i, 'term'] for j in ['/', '-']]):
                            df.loc[i, 'entity'] = 'B-DATE'
                            prev_tag = df.loc[i, 'entity']
                            continue                    
                    # if df.loc[i, 'entity'].startswith('I-'):
                    #     prev_tag = df.loc[i, 'entity']
                    #     continue
                    else:
                        df.loc[i, 'entity'] = df.loc[i, 'entity'].replace('B-', 'I-')
                        prev_tag = df.loc[i, 'entity']
                        continue
                else:
                    prev_tag = df.loc[i, 'entity']
                    continue
            elif df.loc[i, 'entity'] == 'OTHER':
                prev_tag = None
                continue
            else:
                prev_tag = df.loc[i, 'entity']
                continue
        
        df['entity'] = df['entity'].apply(lambda seq: mapper([seq],
                                                             is_rawtags = True)[0])
        to_drop_idx = self.deduplicate(df)
        df = df.drop(to_drop_idx)
        df.reset_index(drop=True, inplace=True)

        try:
            df.drop(['Unnamed: 0', 'POS'], inplace=True, axis=1)
        except:
            df.drop(['Unnamed: 0'], inplace=True, axis=1) 
        return df

    def read_file(self, file):
        df = pd.read_csv(file)
        try:
            df.drop(['Unnamed: 0', 'POS'], inplace=True, axis=1)
        except:
            df.drop(['Unnamed: 0'], inplace=True, axis=1)        
        df.drop_duplicates(inplace=True)
        return df
    
    def contains_only_alphabet(self, input_string):
        return input_string.isalpha()

    def contains_digit(self, input_string):
        return any(char.isdigit() for char in input_string)

    def contains_only_digit_1(self, input_string):
        # Define the regular expression pattern
        pattern = re.compile("^1+$")
        
        # Use the pattern to match the input string
        match = pattern.match(input_string)
        
        # Check if the entire string matches the pattern
        return bool(match)


    def fixDateTags(self, x):
        if '-' in str(x['term']) and not self.is_valid_date(str(x['term']).replace('-','/')) and x['entity'] in ['B-DATE', 'I-DATE']:
            return 'OTHER'
        else:
            return x['entity']

    def is_valid_date(self, x):
        pattern = r'^(0?[1-9]|1[0-2])\/(0?[1-9]|1\d|2\d|3[01])\/((19|20)\d{2}|[0-9]{2})$'
        return bool(re.match(pattern, x))

    def fixDatesTagsByValues(self, x):
        if x['entity'] == 'OTHER' and self.is_valid_date(x['term']):
            return 'B-DATE'
        else:
            return x['entity']


    def replace_periods(self, x):
        # Define titles used before names
        titles = ["Ms", "Mrs", "Miss", "Mr", "Dr", "Sir", "Madam"]
        # Construct a regular expression pattern to match titles followed by a period
        pattern = r'\b((?:{})\.)'.format('|'.join(titles))
        # Replace periods with your desired punctuation
        replaced_text = re.sub(pattern, lambda m: m.group(1).replace('.', ' '), x)
        return replaced_text
    
                                                         
    
    def fixIDTags(self, x):
        if (self.contains_only_digit_1(str(x['term'])) or str(x['term']).isalpha()) and x['entity'] in ['B-ID', 'I-ID']:
            return 'OTHER'
        else:
            return x['entity']


    def fixAgeTags(self, x):
        if self.contains_only_alphabet(str(x['term'])) and x['entity'] in ['B-AGE', 'I-AGE']:
            return 'OTHER'
        else:
            return x['entity']    


    def deduplicate(self, df):
        to_drop = []
        for i in range(len(df)-1):
            range_ = min(df.shape[0]-1 - i, 5)
            for j in range(1, range_):
                if df.loc[i, 'term'] == df.loc[i+j, 'term'] and df.loc[i, 'Sentence#'] == df.loc[i+j, 'Sentence#']:
                    if df.loc[i, 'entity'] == 'OTHER' and df.loc[i+j, 'entity'] != 'OTHER':
                        to_drop.append(i)
                    elif df.loc[i, 'entity'] != 'OTHER' and df.loc[i+j, 'entity'] != 'OTHER':
                        to_drop.append(i+j)
                    elif df.loc[i+j, 'entity'] == 'OTHER' and df.loc[i, 'entity'] != 'OTHER':
                        to_drop.append(i+j)
                    elif df.loc[i, 'entity'] == 'OTHER' and df.loc[i+j, 'entity'] == 'OTHER':
                        to_drop.append(i+j)
                else:
                    continue
        return list(set(to_drop))


    def fix_tags(self, df):    
        for i in range(df.shape[0]-1):  
            if df.loc[i, 'entity'] in ['B-ID', 'I-ID'] and ('/' in df.loc[i, 'term'] or len(df.loc[i, 'term']) <= 5):
                df.loc[i, 'entity'] = 'OTHER'
            elif str(df.loc[i, 'term']).lower()=='phd' and len(str(df.loc[i-1, 'term']).split(" ")) >1:
                df.loc[i-1, 'entity'] = 'B-DOCTOR'     
            elif str(df.loc[i, 'term']).lower() =='mrn' and df.loc[i+1, 'entity'] in ['B-ID', 'B-PHONE_OR_FAX', 'I-ID', 'I-PHONE_OR_FAX']:
                df.loc[i+1, 'entity'] = 'B-MRN'
            elif str(df.loc[i, 'term']).lower() =='mr' and str(df.loc[i+1, 'term']).isdigit():
                df.loc[i+1, 'entity'] = 'B-MRN'
            elif " ".join(df.loc[i:i+2, 'term']).lower() =='medical record #' and str(df.loc[i+3, 'term']).isdigit():
                df.loc[i+3, 'entity'] = 'B-MRN'
            elif str(df.loc[i, 'term']).lower() =='gender' and str(df.loc[i+1, 
                                                                   'term']).lower().replace(":", "") in ['male',
                                                                                                         'female',
                                                                                                         'binary',
                                                                                                         'queer',
                                                                                                         'agender',
                                                                                                         'bigender',
                                                                                                         'transgender',
                                                                                                        'man',
                                                                                                        'woman']:
                df.loc[i+1, 'entity'] = 'B-GENDER'
            elif str(df.loc[i, 'term']).lower().replace(":", "") =='race' and df.loc[i+1, 'term'] in self.top_ethnicities_usa:
                df.loc[i+1, 'entity'] = 'B-RACE'
            elif df.loc[i, 'entity'] in ['B-AGE', 'I-AGE'] and "-" in str(df.loc[i, 'term']) and 'y' not in str(df.loc[i, 'term']):
                df.loc[i, 'entity'] = 'OTHER'
            elif df.loc[i, 'entity'] in ['B-PROFESSION', 'I-PROFESSION'] and self.contains_digit(str(df.loc[i, 'term'])):
                df.loc[i, 'entity'] = 'OTHER'
            
        return df


    def find_Doctors(self, df):
        for i in range(df.shape[0]-1):  
            if df.loc[i, 'term'].lower().replace('.',"").replace(":","").replace("-", "") in ['dr',
                                                                                              'pcp',
                                                                                              'physician',
                                                                                              'cc',
                                                                                              'consult',
                                                                                              'therapist',
                                                                                              'nurse', 
                                                                                             'intern',
                                                                                             'insertion',
                                                                                             'operator',
                                                                                             'monitor']:
                for k in range(1, 5):
                    if df.loc[i+k, 'entity'] in ['B-NAME', 'I-NAME']:
                        df.loc[i+k, 'entity'] = 'B-DOCTOR'     
                    else:
                        break
            elif df.loc[i, 'term'].lower().replace('.',"").replace(":","").replace("-", "").replace("'s","") == 'doctor' and\
            df.loc[i+1, 'term'].lower().replace('.',"").replace(":","").replace("-", "") == 'name':
                for k in range(2, 4):
                    if df.loc[i+k, 'entity'] in ['B-NAME', 'I-NAME', 'OTHER']:
                        df.loc[i+k, 'entity'] = 'B-DOCTOR'     
                    else:
                        break
            elif df.loc[i, 'term'].lower().replace('.',"").replace(":","").replace("-", "") in self.clinicians_suffix:
                for k in range(1, 5):
                    if len(df.loc[i-k, 'term']) == 1:
                        continue
                    if df.loc[i-k, 'entity'] in ['B-NAME', 'I-NAME']:
                        df.loc[i-k, 'entity'] = 'B-DOCTOR'
                    else:
                        break   
        return df


    def find_DOB(self, df):
        for i in range(df.shape[0]-1):  
            if str(df.loc[i, 'term']).lower() in ['dob', 'birthday'] and df.loc[i+1, 'entity'] in ['B-DATE', 'I-DATE']:
                df.loc[i+1, 'entity'] = 'B-DOB'
        return df
    
    
    def fix_Age(self, df):
        for i in range(df.shape[0]-1):  
            if df.loc[i, 'entity'] in ['B-AGE', 'I-AGE'] and ('y' not in str(df.loc[i, 'term']).lower() and\
                                                'y' not in str(df.loc[i+1, 'term']).lower() and\
                                                'age' not in str(df.loc[i+1, 'term']).lower()):
                df.loc[i, 'entity'] = 'OTHER'
        return df


    
    def fix_ID(self, df):
        for i in range(df.shape[0]-1):  
            if df.loc[i, 'entity'] in ['B-ID', 'I-ID'] and ('/' in df.loc[i, 'term'] or\
                                               len(df.loc[i, 'term']) <= 5):
                df.loc[i, 'entity'] = 'OTHER'
        return df
        
    
    def fix_Emails(self, df):
        for i in range(df.shape[0]-1):  
            if df.loc[i, 'entity'] not in ['B-EMAIL', 'I-EMAIL'] and '@' in df.loc[i, 'term'] and\
            len(df.loc[i, 'term']) > 8 and not any([x in df.loc[i, 'term'] for x in '0123456789']) and\
            '.' in df.loc[i, 'term']:
                df.loc[i, 'entity'] = 'B-EMAIL'
            elif df.loc[i, 'entity'] in ['B-EMAIL', 'I-EMAIL'] and '@' not in df.loc[i, 'term']:
                df.loc[i, 'entity'] = 'OTHER'
        return df

    
    def fix_Gender(self, df):
        for i in range(df.shape[0]-1):  
            if df.loc[i, 'entity'] not in ['B-GENDER', 'I-GENDER'] and\
            df.loc[i, 'term'].lower().replace(":","").replace(".", "") in [ 'male', 'female',
                                                                           'binary','queer',
                                                                           'agender','bigender',
                                                                           'transgender']:
                df.loc[i, 'entity'] = 'B-GENDER'
        return df


    def fix_Ethnicity(self, df):
        for i in range(df.shape[0]-1):  
            if df.loc[i, 'entity'] not in ['B-RACE', 'I-RACE'] and\
            df.loc[i, 'term'].lower().replace(":","").replace(".","") in self.top_ethnicities_usa:
                df.loc[i, 'entity'] = 'B-RACE'
        return df

    
    def find_Patients(self, df):
        for i in range(df.shape[0]-1):  
            if str(df.loc[i, 'term']).lower().replace(":", "").replace(".", "") == 'patient':
                j = None
                for k in range(1,5):
                    if df.loc[i+k, 'entity'] in ['B-NAME', 'I-NAME']:
                        j = k
                    else:
                        break
                if j:
                    df.loc[i+1:i+j, 'entity'] = 'B-PATIENT'

            else:
                if df.loc[i, 'entity'] in ['B-NAME', 'I-NAME'] and len(df.loc[i, 'term']) >=3 and ~df.loc[i, 'term'].isupper():
                    j = None
                    range_ = min(df.shape[0]-1 - i, 10)
                    for k in range(range_):
                        if df.loc[i+k, 'entity'] in ['B-MRN', 'B-DOB', 'B-GENDER', 'I-MRN', 'I-DOB', 'I-GENDER']:
                            j = k
                            break
                        if j and df.loc[i+k, 'entity'] not in ['B-MRN', 'B-DOB', 'B-GENDER', 'I-MRN', 'I-DOB', 'I-GENDER']:
                            continue
                    if j:
                        df.loc[i, 'entity'] = 'B-PATIENT'  
        return df


    def findPatientIndex(self, df):
        idxs = df.loc[df['term'].str.lower().str.contains('start_of_record')].index
        for i in idxs:
            range_ = df.shape[0] - i
            if "," in df.loc[i+1, 'term'] and df.loc[i+1, 'entity'] in ['OTHER', 'B-NAME', 'I-NAME']:
                df.loc[i+1, 'entity'] = 'B-PATIENT'
            else:
                if range_ > 2:
                    if "name" in str(df.loc[i+1, 'term']).lower() and df.loc[i+2, 'entity'] in ['OTHER', 'B-NAME', 'I-NAME']:
                        df.loc[i+2, 'entity'] = 'B-PATIENT'
                        if df.loc[i+3, 'entity'] in ['OTHER', 'B-NAME', 'I-NAME']:
                            df.loc[i+3, 'entity'] = 'B-PATIENT'                        
                        continue
                if range_ > 3:
                    if "name" in str(df.loc[i+2, 'term']).lower() and df.loc[i+3, 'entity'] in ['OTHER', 'B-NAME', 'I-NAME']:
                        df.loc[i+3, 'entity'] = 'B-PATIENT'
                        if df.loc[i+4, 'entity'] in ['OTHER', 'B-NAME', 'I-NAME']:
                            df.loc[i+4, 'entity'] = 'B-PATIENT'     
                        continue
                if range_ > 4:
                    if "name" in str(df.loc[i+3, 'term']).lower() and df.loc[i+4, 'entity'] in ['OTHER', 'B-NAME', 'I-NAME']:
                        df.loc[i+4, 'entity'] = 'B-PATIENT'
                        if df.loc[i+5, 'entity'] in ['OTHER', 'B-NAME', 'I-NAME']:
                            df.loc[i+5, 'entity'] = 'B-PATIENT'     
                        continue
                if range_ > 5:
                    if "name" in str(df.loc[i+4, 'term']).lower() and df.loc[i+5, 'entity'] in ['OTHER', 'B-NAME', 'I-NAME']:
                        df.loc[i+5, 'entity'] = 'B-PATIENT'
                        if df.loc[i+6, 'entity'] in ['OTHER', 'B-NAME', 'I-NAME']:
                            df.loc[i+6, 'entity'] = 'B-PATIENT' 
                        continue
        return df


    def fixDates(self, df):
        months = ['january', 'february', 'march', 'april', 'may', 'june', 'july',
                  'august', 'september', 'october', 'november', 'december']
        
        idxs = df.loc[df['term'].str.lower().isin(months)].index
        for i in idxs:
            if str(df.loc[i, 'term']).lower() != 'may':
                df.loc[i, 'entity'] = 'B-DATE'
            for k in range(1, 2):
                if is_valid_month(df.loc[i+k, 'term']):
                    if str(df.loc[i, 'term']).lower() == 'may':
                        df.loc[i, 'entity'] = 'B-DATE'
                    df.loc[i+k, 'entity'] = 'I-DATE'
                    for j in range(1, 2):
                        if is_valid_year(df.loc[i+k+j, 'term']):
                            df.loc[i+k+j, 'entity'] = 'I-DATE'
                            break
        return df




    def save_sentences_to_txt(self,
                            subsets, 
                            dataset_name: str,
                            split: str,
                            idx: str):
        """Saves each row(sentence) of the dataframe into a json file"""
        
        # creates folder if not exist
        if 'val' in split:
            split = 'validation'
        elif 'train' in split:
            split = 'train'
        else:
            split = 'test'
            
        if self.to_json:
            if not os.path.exists(os.path.join("../../../PII_detection_data/datasets_aws_json", split) ):
                os.makedirs(os.path.join("../../../PII_detection_data/datasets_aws_json", split))
        else:
            if not os.path.exists(os.path.join("../../../PII_detection_data/datasets_as_sentences_IOB_short", split) ):
                os.makedirs(os.path.join("../../../PII_detection_data/datasets_as_sentences_IOB_short", split))
                    
        for i, merged_data in enumerate(subsets):
            if self.to_json:
                json_file_name = os.path.join("../../../PII_detection_data/datasets_aws_json", 
                                              split, f"_{dataset_name}_{idx}_{i}.json")
                with open(json_file_name, 'w') as json_file:
                    json.dump(merged_data, json_file, indent=4)
            else:
                file_name = os.path.join("../../../PII_detection_data/datasets_as_sentences_IOB_short", 
                                         split, f"_{dataset_name}_{idx}_{i}.txt")
                with open(file_name, 'w') as text_file:
                    text_file.write(merged_data)
                    text_file.close()

    def fixDeIOB(self, x):
        if 'B-B-' in str(x):
            return str(x).replace('B-B-', 'B-')
        if 'I-I-' in str(x):
            return str(x).replace('I-I-', 'I-')
        if 'I-B-' in str(x):
            return str(x).replace('I-B-', 'B-')
        else:
            return x


    
