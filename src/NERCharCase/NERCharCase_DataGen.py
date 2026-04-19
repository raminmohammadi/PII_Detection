import os, json, re
import numpy as np
import tensorflow as tf
import tensorflow_io as tfio
from tensorflow.data.experimental import AutoShardPolicy

from NERCharCase_embeddings import CharEmbedding, CaseEmbedding

from dataclasses import dataclass
import logging, warnings

@dataclass
class DataGen:
    """Data Generator Class for Character-Casing NER Model"""
    
    train_data_path: str
    dev_data_path: str
    batchSize: int
    batchSizeDev: int
    Slength: int = 512 # max length of a sentence
    Wlength: int = 24 # max length of a word
    oov_char: str = 'UNK'
    pad_char: str = 'PAD'

    def __post_init__(self):


        AUTOTUNE = tf.data.AUTOTUNE
        
        # instantiate case embedding object
        self.char_embedder = CharEmbedding(pad_char = self.pad_char,
                                           oov_char = self.oov_char,
                                           Wlength = self.Wlength)
        
        # instantiate char embedding object
        self.case_embedder = CaseEmbedding(pad_char = self.pad_char,
                                           oov_char = self.oov_char,
                                           Slength = self.Slength)
        
        # raw train dataset object
        self.raw_train_ds = (tf.keras.utils.text_dataset_from_directory(self.train_data_path,
                             labels=None, shuffle = True,
        batch_size=self.batchSize).map(map_func = lambda file: self.customStandardization(file),
                            num_parallel_calls=AUTOTUNE))
        
        #raw dev dataset object
        self.raw_dev_ds = (tf.keras.utils.text_dataset_from_directory(self.dev_data_path,
                           labels=None, shuffle = True,
        batch_size=self.batchSizeDev).map(map_func = lambda file: self.customStandardization(file),
                        num_parallel_calls=AUTOTUNE))

    
        # preprocessing, padding and batching
        self.train_ds = (self.raw_train_ds
                        .map(lambda text, tags: (self.preprocess_text(text),
                                                 tf.expand_dims(tags, axis=2)),
                        num_parallel_calls=AUTOTUNE)
        )
        
        # preprocessing, padding and batching
        self.dev_ds = (self.raw_dev_ds
                      .map(lambda text, tags: (self.preprocess_text(text),
                                               tf.expand_dims(tags, axis=2)),
                        num_parallel_calls=AUTOTUNE)
        )
        
        self.train_ds = self.train_ds.cache().prefetch(buffer_size=AUTOTUNE)
        self.dev_ds = self.dev_ds.cache().prefetch(buffer_size=AUTOTUNE)
        
        options = tf.data.Options()
        options.experimental_distribute.auto_shard_policy = AutoShardPolicy.DATA       
        self.train_ds = self.train_ds.with_options(options)
        self.dev_ds = self.dev_ds.with_options(options)
                       

    def customStandardization(self, input_data:tf.Tensor):
        data = tf.strings.split(input_data, sep = '<TEXT_ENDS_HERE>', name = 'split_text_tags')
        rt = tf.RaggedTensor.from_nested_row_lengths(data.flat_values, data.nested_row_lengths())
        return rt.flat_values[::2], tf.cast(tf.strings.to_number(tf.strings.split(rt.flat_values[1::2], ',')),
                                            tf.int32).to_tensor(shape = [None, self.Slength])

    def preprocess_text(self, text: tf.Tensor):
        """Wrapper for the preprocess_text_py() function"""
        
        case_embedding, char_embedding =  tf.py_function(
                                            func = self.preprocess_text_py,
                                            inp = [text],
                                            Tout = (tf.int32, tf.int32)
                                        )

        return case_embedding, char_embedding    


    def padChars(self, characters):
        if len(characters) < self.Slength:
            characters += [[self.char_embedder.char2Idx[self.pad_char]] * self.Wlength] * (self.Slength - len(characters))
        return characters[:self.Slength]

    
    def preprocess_text_py(self, text_batch: tf.Tensor):
        """A Python function to create Casing and Character Embeddings for text

        Returns: A tuple (case_embedding, char_embedding)
        
            case_embedding: 1-D list 
            char_embedding: 2-D list
        """

        case_embedding = [self.case_embedder.get_case_embedding([text.numpy().decode('utf-8').split()])[0] for text in text_batch]
        char_embedding = [self.padChars([self.char_embedder.get_char_embedding(word) for word in text.numpy().decode('utf-8').lower().split()]) for text in text_batch]
        return np.array(case_embedding), np.array(char_embedding)
      