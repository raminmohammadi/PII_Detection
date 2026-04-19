import os, json, re
import numpy as np
import tensorflow as tf
import tensorflow_io as tfio
from tensorflow import keras
from tensorflow.data.experimental import AutoShardPolicy
from dataclasses import dataclass
from tensorflow.keras.layers import TextVectorization 
import logging, warnings
import tensorflow_text as tf_text

# English vocabulary
en_vocab = open('vocabs.txt', 'r').read().split()

# Mapping from tag IDs to medical tags
ID2MEDICALTAG = {0:'[PAD]', 1:'OTHER', 2:'NAME', 3:'ADDRESS', 
            4: 'SSN', 5:'DATE', 6:'AGE', 7:'PHONE', 8:'EMAIL',
            9:'ID', 10:'ORG', 11:'PLATE_NUMBER', 
            12: 'PROFESSION', 13:'GENDER', 14:'DOCTOR', 15: 'PATIENT',
            16: 'MRN', 17: 'DOB', 18: 'URL', 19:'CREDIT_CARD', 20:'RACE'}

# @dataclass
# class TransformerDataGenWordLevel:
#     """Data Generator Class for Character-Casing NER Model"""
    
#     train_data_path: str
#     dev_data_path: str
#     batchSize: int
#     batchSizeDev: int
#     Slength: int = 512 # max length of a sentence
#     oov_char: str = 'UNK'
#     pad_char: str = 'PAD'
#     max_tokens: int = 400000

#     def __post_init__(self):

#         AUTOTUNE = tf.data.AUTOTUNE
        
#         # raw train dataset object
#         self.raw_train_ds = (tf.keras.utils.text_dataset_from_directory(self.train_data_path,
#                              labels=None, shuffle = True,
#         batch_size=self.batchSize).map(map_func = lambda file: self.customStandardization(file),
#                             num_parallel_calls=AUTOTUNE))
#         self.train_texts = self.raw_train_ds.map(lambda x, y: x)       

        
#         #raw dev dataset object
#         self.raw_dev_ds = (tf.keras.utils.text_dataset_from_directory(self.dev_data_path,
#                            labels=None, shuffle = True,
#         batch_size=self.batchSizeDev).map(map_func = lambda file: self.customStandardization(file),
#                         num_parallel_calls=AUTOTUNE))

#         self.vectorizer_layer = TextVectorization(standardize=self.textStandardization, 
#                                               output_mode = 'int',
#                                              max_tokens = self.max_tokens)
#         self.vectorizer_layer.adapt(self.train_texts)

#         self.lookup_layer = keras.layers.StringLookup(vocabulary=self.vectorizer_layer.get_vocabulary())


        
#         # preprocessing, padding and batching
#         self.train_ds = (self.raw_train_ds
#                         .map(lambda text, tags: (self.lowercase_and_convert_to_ids(text).to_tensor(),
#                                                  tags.to_tensor()),
#                         num_parallel_calls=AUTOTUNE)

#         )
        
#         # preprocessing, padding and batching
#         self.dev_ds = (self.raw_dev_ds
#                       .map(lambda text, tags: (self.lowercase_and_convert_to_ids(text).to_tensor(),
#                                                tags.to_tensor()),
#                         num_parallel_calls=AUTOTUNE)

#         )
        
#         self.train_ds = self.train_ds.cache().prefetch(buffer_size=AUTOTUNE)
#         self.dev_ds = self.dev_ds.cache().prefetch(buffer_size=AUTOTUNE)
        
#         options = tf.data.Options()
#         options.experimental_distribute.auto_shard_policy = AutoShardPolicy.DATA       
#         self.train_ds = self.train_ds.with_options(options)
#         self.dev_ds = self.dev_ds.with_options(options)
       

#     def customStandardization(self, input_data:tf.Tensor):
#         data = tf.strings.split(input_data, sep = '<TEXT_ENDS_HERE>', name = 'split_text_tags')
#         rt = tf.RaggedTensor.from_nested_row_lengths(data.flat_values, data.nested_row_lengths())
#         return rt.flat_values[::2], tf.cast(tf.strings.to_number(tf.strings.split(rt.flat_values[1::2], ',')),
#                                             tf.int32)

#     def textStandardization(self, input_data):
#         data = tf.strings.lower(input_data)
#         data = tf.strings.strip(data)
#         data = tf.strings.regex_replace(data, r'\.+', '.')
#         data = tf.strings.regex_replace(data, r"\d{1,2}/\d{1,2}/\d{2,4}", "<DATE>")
#         data = tf.strings.regex_replace(data, r'www.[^\s]+', '<URL>')
#         data = tf.strings.regex_replace(data, r'[\w.+-]+@[\w-]+\.[\w.-]+', '<EMAIL>')
#         data = tf.strings.regex_replace(data, r"\d{3,4}[.-]\d{3}[.-]\d{4}", "<PHONE>")
#         data = tf.strings.regex_replace(data, r"\d{1,2}:\d{1,2}:\d{1,2}", "<TIME>")
#         data = tf.strings.regex_replace(data, r"\d{1,2}/\d{2,4}", "<DATE>")
#         data = tf.strings.regex_replace(data, r"([\n\r\t]+)", " ") #Remove line separator characters
#         data = tf.strings.regex_replace(data, r'[^\x00-\x7F]+', "") #Remove non_ASCII Characters
#         data = tf.strings.regex_replace(data, r"([A-Z])(\.)([A-Z])|\.", ' ') #Remove . between words
#         data = tf.strings.regex_replace(data, r'[^A-Za-z ]+', ' ')
#         data = tf.strings.regex_replace(data, r" +", " ") #normalize White Spaces
#         return data


#     def lowercase_and_convert_to_ids(self, texts):
#         tokens = tf.strings.split(texts)
#         tokens = tf.strings.lower(tokens)
#         return self.lookup_layer(tokens)




@dataclass
class TransformerDataGenWordLevel:
    """Data Generator Class for Character-Casing NER Model"""
    
    train_data_path: str
    dev_data_path: str
    batchSize: int
    batchSizeDev: int
    Slength: int = 512 # max length of a sentence
    oov_char: str = 'UNK'
    pad_char: str = 'PAD'
    max_tokens: int = 400000

    def __post_init__(self):


        AUTOTUNE = tf.data.AUTOTUNE
        
        # raw train dataset object
        self.raw_train_ds = (tf.keras.utils.text_dataset_from_directory(self.train_data_path,
                             labels=None, shuffle = True,
        batch_size=self.batchSize).map(map_func = lambda file: self.customStandardization(file),
                            num_parallel_calls=AUTOTUNE))
        self.train_texts = self.raw_train_ds.map(lambda x, y: x)       

        
        #raw dev dataset object
        self.raw_dev_ds = (tf.keras.utils.text_dataset_from_directory(self.dev_data_path,
                           labels=None, shuffle = True,
        batch_size=self.batchSizeDev).map(map_func = lambda file: self.customStandardization(file),
                        num_parallel_calls=AUTOTUNE))

        self.vectorizer_layer = TextVectorization(standardize=self.textStandardization, 
                                                  output_mode = 'int',
                                                  ragged = False,
                                                  max_tokens = self.max_tokens)
        self.vectorizer_layer.adapt(self.train_texts)

        self.lookup_layer = keras.layers.StringLookup(vocabulary=self.vectorizer_layer.get_vocabulary())


        # preprocessing, padding and batching
        self.train_ds = (self.raw_train_ds
                        .map(lambda text, tags: (self.vectorizer_layer(text),
                                                 tags.to_tensor()),
                        num_parallel_calls=AUTOTUNE)

        )

        # preprocessing, padding and batching
        self.dev_ds = (self.raw_dev_ds
                      .map(lambda text, tags: (self.vectorizer_layer(text),
                                               tags.to_tensor()),
                        num_parallel_calls=AUTOTUNE)

        )


        # preprocessing, padding and batching
        self.train_ds = (self.train_ds
                        .map(lambda text, tags: (self.padwordsIdxs(text),
                                                 self.padwordsIdxs(tags)),
                        num_parallel_calls=AUTOTUNE)

        )

        # preprocessing, padding and batching
        self.dev_ds = (self.dev_ds
                      .map(lambda text, tags: (self.padwordsIdxs(text),
                                               self.padwordsIdxs(tags)),
                        num_parallel_calls=AUTOTUNE)

        )
        
        # # preprocessing, padding and batching
        # self.train_ds = (self.raw_train_ds
        #                 .map(lambda text, tags: (self.lowercase_and_convert_to_ids(text).to_tensor(),
        #                                          tags.to_tensor()),
        #                 num_parallel_calls=AUTOTUNE)

        # )
        
        # # preprocessing, padding and batching
        # self.dev_ds = (self.raw_dev_ds
        #               .map(lambda text, tags: (self.lowercase_and_convert_to_ids(text).to_tensor(),
        #                                        tags.to_tensor()),
        #                 num_parallel_calls=AUTOTUNE)

        # )


        # # preprocessing, paddi1ng and batching
        # self.train_ds = (self.raw_train_ds
        #         .map(lambda text, tags: self.preprocess_text(text, tags),
        #         num_parallel_calls=AUTOTUNE)

        # )

        # # preprocessing, padding and batching
        # self.dev_ds = (self.raw_dev_ds
        #               .map(lambda text, tags: self.preprocess_text(text, tags),
        #                 num_parallel_calls=AUTOTUNE)

        # )
        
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
                                            tf.int64)

    def textStandardization(self, input_data):
        data = tf.strings.lower(input_data)
        data = tf.strings.strip(data)
        data = tf.strings.regex_replace(data, r'\.+', '.')
        data = tf.strings.regex_replace(data, r"\d{1,2}/\d{1,2}/\d{2,4}", "<DATE>")
        data = tf.strings.regex_replace(data, r'www.[^\s]+', '<URL>')
        data = tf.strings.regex_replace(data, r'[\w.+-]+@[\w-]+\.[\w.-]+', '<EMAIL>')
        data = tf.strings.regex_replace(data, r"\d{3,4}[.-]\d{3}[.-]\d{4}", "<PHONE>")
        data = tf.strings.regex_replace(data, r"\d{1,2}:\d{1,2}:\d{1,2}", "<TIME>")
        data = tf.strings.regex_replace(data, r"\d{1,2}/\d{2,4}", "<DATE>")
        data = tf.strings.regex_replace(data, r"([\n\r\t]+)", " ") #Remove line separator characters
        data = tf.strings.regex_replace(data, r'[^\x00-\x7F]+', "") #Remove non_ASCII Characters
        data = tf.strings.regex_replace(data, r"([A-Z])(\.)([A-Z])|\.", ' ') #Remove . between words
        data = tf.strings.regex_replace(data, r'[^A-Za-z ]+', ' ')
        data = tf.strings.regex_replace(data, r" +", " ") #normalize White Spaces
        return data


    def lowercase_and_convert_to_ids(self, texts):
        tokens = tf.strings.split(texts)
        tokens = tf.strings.lower(tokens)
        tokens = self.lookup_layer(tokens)
        tokens = self.padwordsIdxs(tokens.numpy().tolist())
        return tokens

    def preprocess_text(self, text: tf.Tensor, tags: tf.Tensor):
        """
        Preprocesses text and tags.

        Args:
            text (tf.Tensor): Input text tensor.
            tags (tf.Tensor): Input tags tensor.

        Returns:
            tuple: Tuple containing preprocessed text and tags.
        """
        word_idxs, tags = tf.py_function(
                                        func=self.tokenize_batch,
                                        inp=[text, tags],
                                        Tout=(tf.int64, tf.int64)
                                    )
        return word_idxs, tags


    def padwordsIdxs(self, words_idxs):
        """
        Pads word indices.

        Args:
            words_idxs: List of word indices.

        Returns:
            list: Padded list of word indices.
        """
        if len(words_idxs) < self.Slength:
            words_idxs += [0] * (self.Slength - len(words_idxs))
        return words_idxs[:self.Slength]

    def padwordsIdxs(self, tokens):
        """
        Pads word indices.
    
        Args:
            words_idxs: List of word indices.
    
        Returns:
            list: Padded list of word indices.
        """
        words_idxs = []
        for words_idx in tokens:
            words_idx = words_idx.numpy().tolist()
            if len(words_idx) < Slength:
                words_idx += [0] * (Slength - len(words_idx))
            words_idxs.append(words_idx[:Slength])
        return words_idxs

    # def tokenize_batch(self, batch_texts, batch_tags):
    #     """
    #     Tokenizes batch of texts and matches labels.

    #     Args:
    #         batch_texts: Batch of texts.
    #         batch_tags: Batch of tags.

    #     Returns:
    #         tuple: Tuple containing tokenized word indices and tokens.
    #     """
    #     word_idxs = [self.lowercase_and_convert_to_ids(text) for text in batch_texts.numpy()]
    #     tags_idxs = [self.padwordsIdxs(tags.tolist()) for tags in batch_tags.numpy()]
    #     # for tags in batch_tags:
    #         # print(self.padwordsIdxs(tags.numpy().tolist()))
    #     # for text, tags in zip(batch_texts.numpy(), batch_tags.numpy()):
    #     #     word_idx = self.lowercase_and_convert_to_ids(text.decode('utf-8'))
    #     #     print(word_idxs)
    #     #     word_idxs.append(word_idx)
    #     #     tags_idxs.append(tags.tolist())

    #     # word_idxs = np.vstack(word_idxs)
    #     # tags_idxs = np.vstack(tags_idxs)
    #     return np.array(word_idxs), np.array(tags_idxs)

    def tokenize_batch(self, batch_texts, batch_tags):
        word_idxs = []
        tags_idxs = []
        for text, tags in zip(batch_texts.numpy(), batch_tags.numpy()):
            try:
                word_idxs.append(self.lowercase_and_convert_to_ids(text))
                tags_idxs.append(self.padwordsIdxs(tags.tolist()))
            except:
                continue
        return np.array(word_idxs), np.array(tags_idxs)

    # def train_datagen(self):
    #     while True:
    #         for texts, tags in self.raw_train_ds.take(1):
    #             words_idxs, tags_idxs = self.tokenize_batch(texts, tags)
    #         yield tf.expand_dims(words_idxs, axis=0), tf.expand_dims(tags_idxs, axis=0)


    # def dev_datagen(self):
    #     while True:
    #         for texts, tags in self.raw_dev_ds.take(1):
    #             words_idxs, tags_idxs = self.tokenize_batch(texts, tags)
    #         yield tf.expand_dims(words_idxs, axis=0), tf.expand_dims(tags_idxs, axis=0)

    def train_datagen(self):
        for texts, tags in self.raw_train_ds:
            words_idxs, tags_idxs = self.tokenize_batch(texts, tags)
            yield tf.expand_dims(words_idxs, axis=0), tf.expand_dims(tags_idxs, axis=0)
    
    def dev_datagen(self):
        for texts, tags in self.raw_dev_ds:
            words_idxs, tags_idxs = self.tokenize_batch(texts, tags)
            yield tf.expand_dims(words_idxs, axis=0), tf.expand_dims(tags_idxs, axis=0)
