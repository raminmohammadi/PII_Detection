import os, json, re
import pandas as pd
import numpy as np
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
from typing import List
from tqdm import tqdm
from HFDatasetFormatter import isDense, splitComplicatedWords, drop_empty, flatten_texts, flatten_list, splitData

class NERTagger:
    """A class to tag Named Entities. 
    ---------------------------------
    
    Methods:
        tag_sentences(): Tags all words in each sentence(file)
        get_tagsDF(): gets the dataframe containing sentence_id, terms and entities across all sentence(files)
    """
    
    def __init__(self,
                 files: List[str],
                 encoding: dict,
                 dataset_name: str,
                 Slength: int,
                 min_non_zero_ratio: float,
                 save_to_json: bool = True,
                 output_dir_name: str = "/home/ml_user/Documents/PII_detection_data/",
                sentence_split: bool = False):
        """
        Args:
            files: list of file paths
            encoding: dict, encoding map for NER tags
            save_to_json: bool, if each tagged sentence should be saved as a json file
            output_dir_name: str, output directory name
        """
        
        self.files = files
        self.encoding = encoding
        self.save_to_json = save_to_json
        self.output_dir_name = output_dir_name
        self.bad_files = []
        self.Slength = Slength
        self.dataset_name = dataset_name
        self.sentence_split = sentence_split
        self.min_non_zero_ratio = min_non_zero_ratio
        
        
    def tag_sentences(self) -> None:
        """For each sentence (file) extracts terms, entities, start ids, end ids and
        passes them to Tagger() to tag each word in the text.
        """
            
        for sentence_id, file in enumerate(tqdm(self.files)):
            with open(file, 'r') as f:
                sample_file = f.read()
                
            text_chunk = sample_file[sample_file.find('<TEXT><![CDATA[')+\
            len('<TEXT><![CDATA['):sample_file.rfind(']]></TEXT>')]
            tags_chunk = sample_file[sample_file.find('<TAGS>')+len('<TAGS>'):sample_file.rfind('</TAGS>')]
            
            text_chunk = text_chunk.replace('^', ' ')
            tag_sentences = re.findall('<(.*)/>', tags_chunk)
            
            # extracted
            terms = [re.search('text="(.*?)"', tag_sentence).group(1) for tag_sentence in tag_sentences]
            entities = [re.search('TYPE="(.*?)"', tag_sentence).group(1) for tag_sentence in tag_sentences]

            words = []
            updated_entities = []
            for word, entity in zip(terms, entities):
                word, entity = fixTags(word, entity)
                words.extend(word)
                updated_entities.extend(entity)

            # tags each word in the sentence(file)
            words, fixed_entities = self.POSTagger(text_chunk, words, updated_entities)
            
            # encoding the tags
            entity_ids = [self.tagger(entity) for entity in fixed_entities] 


            words_ = []
            entities_ = []
            prev_tag = None
            for i, (word, tag) in enumerate(zip(words, entity_ids)):
                if prev_tag == None:
                    words_.append(word)
                    entities_.append(tag)
                    if tag != 1 and tag % 2 == 0:
                        prev_tag = tag  
                elif prev_tag and tag == prev_tag:
                    words_.append(word)
                    entities_.append(tag + 1)
                elif tag == 1 or tag != prev_tag:
                    words_.append(word)
                    entities_.append(tag)
                    prev_tag = None
                else:
                    words_.append(word)
                    entities_.append(tag)
                    if tag % 2 == 0:
                        prev_tag = tag   

            if self.save_to_json:
                if not os.path.exists(self.output_dir_name):
                    os.makedirs(self.output_dir_name)

                text = ' '.join(words_)
                if len(text.split()) == len(entities_):
                    texts = splitData(text, entities_, to_json = self.save_to_json,
                                      number_of_words = self.Slength, sentence_split = self.sentence_split,
                                     min_non_zero_ratio = self.min_non_zero_ratio)
                    for i, merged_data in enumerate(texts):
                        with open(f"{self.output_dir_name}/{self.dataset_name}/{file.split('/')[-1][:-4]}_{i}.json", "w") as f:
                            json.dump(merged_data, f)
            else:
                text = ' '.join(words)
                if len(text.split()) == len(entities_):
                    texts = splitData(text, entities_, number_of_words = self.Slength,
                                      sentence_split = self.sentence_split,
                                     min_non_zero_ratio = self.min_non_zero_ratio)
                    for i, merged_data in enumerate(texts):
                        try:
                            file_name = f"{self.output_dir_name}/{self.dataset_name}/{file.split('/')[-1][:-4]}_{i}.txt"
                            with open(file_name, 'w') as text_file:
                                text_file.write(merged_data)
                            print(f"Content successfully written to {file_name}")
                        except Exception as e:
                            print(f"Error occurred while writing to file: {e}")

                else:
                    self.bad_files[file].append(idx)
            
    def POSTagger(self,
                  text: str,
                  terms: List[str],
                  entities: List[str]) -> None:
        
        """Tags each word in the text chuck of each file.
        
        Args: 
            sentence_text: str, The text chunk 
            sentence_terms: list, The list of terms extracted by tagger()
            sentence_entities: list, The list of entities extracted by tagger()
        """
        
        # words = self.normalize_whitespace(self.remove_line_separator_chars(text.strip())).split()
        # Define the regular expression pattern
        pattern = r'[#:, ]'
        # Find all occurrences of the pattern, including delimiters
        words = re.findall(r'[^#:,\s]+|[#:, ]',
                           self.normalize_whitespace(self.remove_line_separator_chars(text.strip())))
        
        words = [x for x in words if x not in [' ', ',']]
        fixed_entities = ['OTHER'] * len(words)
        entities_maps = {term:tag for term, tag in zip(terms, entities)}
        new_entities_maps = {}
        for key, value in entities_maps.items():
            if len(key.split()) == 1:
                new_entities_maps[key] = value
            else:
                for new_key in key.split():
                    new_entities_maps[new_key] = entities_maps[key]

        for i, word in enumerate(words):
            try:
                fixed_entities[i] = new_entities_maps[word]
            except:
                try:
                    fixed_entities[i] = new_entities_maps[word.strip(',|.|#|:')] 
                except:
                    pass

        return words, fixed_entities


    def tagger(self, x):
        try:
            return self.encoding[x]
        except:
            return self.encoding['OTHER']

    def normalize_whitespace(self, text):
        """
        This function normalizes whitespaces, removing duplicates.
        """
        corrected = str(text)
        corrected = re.sub(r"( ){2,}",r" ", corrected)
        return corrected.strip(" ")
    
    def remove_line_separator_chars(self, text):
        corrected = str(text)
        corrected = re.sub(r"([\n\t]+)"," ", corrected)
        return corrected


def fixTags(word, tag):
    # Define the regular expression pattern
    pattern = r'[#:, ]'
    # Find all occurrences of the pattern, including delimiters
    result = re.findall(r'[^#:,\s]+|[#:, ]', word)
    result = [x for x in result if x not in [' ', ',']]
    if tag == 'OTHER':
        return result, ['OTHER'] * len(result)
    else:
        if (isinstance(result, list) and len(result) == 1) or isinstance(result, str):
            return result, ['B-'+tag]
        tags = ['B-'+ tag if i == 0 else 'I-'+tag for i in range(len(result))]
        return result, tags
