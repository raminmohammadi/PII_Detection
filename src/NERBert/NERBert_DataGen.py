import os, sys, json
import numpy as np
import pandas as pd

import tensorflow as tf
import tensorflow_io as tfio
import tensorflow_hub as hub
import tensorflow_text as tf_text
from tensorflow.keras.utils import pad_sequences

from transformers import BertTokenizerFast
from tensorflow.data.experimental import AutoShardPolicy

from dataclasses import dataclass
import logging, warnings

from NERBert_assets import *

@dataclass
class DataGen:
    """Data Generator Class for BERT NER Model."""

    train_data_path: str
    dev_data_path: str
    batchSize: int
    batchSizeDev: int
    hf_tokenizer_name: str
    seqLen: int = 512
    shuffle_buffer_size = 1000
    
    def __post_init__(self):

        AUTOTUNE = tf.data.AUTOTUNE
        
        # huggingface tokenizer for bert
        self.tokenizer = BertTokenizerFast.from_pretrained(self.hf_tokenizer_name)

        self.raw_train_ds = (tf.data.Dataset.list_files(str(self.train_data_path + '/*.json'))
                             .map(map_func = lambda file: self.parse_json(file),
                                  num_parallel_calls = AUTOTUNE))
                             
        self.raw_dev_ds = (tf.data.Dataset.list_files(str(self.dev_data_path + '/*.json'))
                             .map(map_func = lambda file: self.parse_json(file),
                                  num_parallel_calls = AUTOTUNE))
        
        AUTOTUNE = tf.data.AUTOTUNE
        self.train_ds =  (self.raw_train_ds
                         .map(map_func = lambda text, ner_tags: (text, self.align_tags(text, ner_tags)),
                              num_parallel_calls = AUTOTUNE)
                         .shuffle(buffer_size=self.shuffle_buffer_size)
                         .batch(self.batchSize)
                         .cache()
                         .prefetch(buffer_size=AUTOTUNE))
                             
        self.dev_ds =  (self.raw_dev_ds
                        .map(map_func = lambda text, ner_tags: (text, self.align_tags(text, ner_tags)),
                             num_parallel_calls = AUTOTUNE)
                        .batch(self.batchSizeDev)
                        .cache()
                        .prefetch(buffer_size=AUTOTUNE))

    def parse_json(self, json_file):
        """Reads data from a json file."""

        # data in binary string format
        raw_data = tf.io.read_file(json_file)
        
        Specs = {"text": tf.TensorSpec(tf.TensorShape([]), tf.string, name="text"),
                 "ner_tags": tf.TensorSpec(tf.TensorShape([None,]), tf.int32, name="ner_tags")}

        json_data = tfio.experimental.serialization.decode_json(raw_data, specs=Specs)
        text, ner_tags = json_data["text"], json_data["ner_tags"]
        
        return text, ner_tags
                           
    def align_tags(self, text, ner_tags):
        """Wrapper for the `align_tags` function."""
            
        return tf.py_function(func = self.align_tags_py,
                              inp = [text, ner_tags],
                              Tout = tf.int32)
    
    def align_tags_py(self, text, ner_tags):
        """Aligns the NER tags(labels) with the tokens from BERT's WordPiece Tokenizer."""

        # tensors to numpy arrays
        text = text.numpy().decode("utf-8")
        ner_tags = ner_tags.numpy()
    
        # dictionary of input_ids, attention_mask, token_type_ids
        tokenized_input = self.tokenizer(text.split(), is_split_into_words=True)

        # indices of words each token belongs to 
        word_ids = tokenized_input.word_ids()

        # Adjusting NER ner_tags as per the tokenization process(word-piece)
        adjusted_tags = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None or word_idx == previous_word_idx:
                adjusted_tags.append(0)
            else:
                adjusted_tags.append(ner_tags[word_idx])
            previous_word_idx = word_idx

        # padding  with 0s to match the sequence length of BERT outputs
        padded_tags = pad_sequences([adjusted_tags],
                                    maxlen=self.seqLen,
                                    padding="post",
                                    truncating="post")
        return padded_tags[0]