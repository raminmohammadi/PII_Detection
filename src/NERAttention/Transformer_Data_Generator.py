import os, json, re
import numpy as np
import tensorflow as tf
import tensorflow_io as tfio
from tensorflow import keras
from tensorflow.data.experimental import AutoShardPolicy
from dataclasses import dataclass
# from tensorflow.keras.layers import TextVectorization 
import logging, warnings

from tokenizer import *
# import tensorflow_text as tf_text

# Mapping from tag IDs to medical tags
ID2MEDICALTAG = {0: '[PAD]', 1: 'OTHER', 2: 'NAME', 3: 'ADDRESS',
                 4: 'SSN', 5: 'DATE', 6: 'AGE', 7: 'PHONE', 8: 'EMAIL',
                 9: 'ID', 10: 'ORG', 11: 'PLATE_NUMBER',
                 12: 'PROFESSION', 13: 'GENDER', 14: 'DOCTOR', 15: 'PATIENT',
                 16: 'MRN', 17: 'DOB', 18: 'URL', 19: 'CREDIT_CARD', 20: 'RACE'}

mapping_index = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4, 8: 5, 9: 5,
                 10: 6, 11: 6, 12: 7, 13: 7, 14: 8, 15: 8, 16: 9, 17: 9, 18: 10,
                 19: 10, 20: 11, 21: 11, 22: 12, 23: 12, 24: 13, 25: 13, 26: 14,
                 27: 14, 28: 15, 29: 15, 30: 16, 31: 16, 32: 17, 33: 17, 34: 18,
                 35: 18, 36: 19, 37: 19, 38: 20, 39: 20}

# class TokenizerModel(tf.keras.Model):
#     """
#     Tokenizer model for tokenizing input texts.
#     """

#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#         # Initialize FastWordpieceTokenizer with English vocabulary
#         self.tokenizer = tf_text.FastWordpieceTokenizer(vocab=en_vocab, 
#                                                         no_pretokenization=True)

#     @tf.function(input_signature=[
#         tf.TensorSpec(shape=[1, ], dtype=tf.string, name='input')
#     ])
#     def call(self, input_tensor):
#         """
#         Tokenizes input tensor.
        
#         Args:
#             input_tensor (tf.Tensor): Input tensor.
        
#         Returns:
#             dict: Dictionary containing 'tokens' tensor.
#         """
#         return {'tokens': tf.expand_dims(self.tokenizer.tokenize(input_tensor).flat_values, axis=0)}

# # Define a Keras model.
# tokenizer_model = TokenizerModel()


@dataclass
class TransformerDataGen:
    """Data Generator Class for Character-Casing NER Model."""
    train_data_path: str
    dev_data_path: str
    batchSize: int
    batchSizeDev: int
    Slength: int = 512  # max length of a sentence
    oov_char: str = 'UNK'
    pad_char: str = 'PAD'
    tokenizer = WordPieceTokenizer()

    def __post_init__(self):
        AUTOTUNE = tf.data.AUTOTUNE
        
        # raw train dataset object
        self.raw_train_ds = (tf.keras.utils.text_dataset_from_directory(self.train_data_path,
                             labels=None, shuffle=True,
                             batch_size=self.batchSize).map(map_func=lambda file: self.customStandardization(file),
                                                            num_parallel_calls=AUTOTUNE))
        self.train_texts = self.raw_train_ds.map(lambda text, tag: text)
        
        # raw dev dataset object
        self.raw_dev_ds = (tf.keras.utils.text_dataset_from_directory(self.dev_data_path,
                           labels=None, shuffle=True,
                           batch_size=self.batchSizeDev).map(map_func=lambda file: self.customStandardization(file),
                                                            num_parallel_calls=AUTOTUNE))

        # preprocessing, padding, and batching
        self.train_ds = (self.raw_train_ds
                .map(lambda text, tags: self.preprocess_text(text, tags),
                num_parallel_calls=AUTOTUNE)
        )

        self.dev_ds = (self.raw_dev_ds
                      .map(lambda text, tags: self.preprocess_text(text, tags),
                        num_parallel_calls=AUTOTUNE)
        )
              
        self.train_ds = self.train_ds.take(AUTOTUNE).cache()
        self.dev_ds = self.dev_ds.take(AUTOTUNE).cache()
        
        self.train_ds = self.train_ds.prefetch(buffer_size=AUTOTUNE)
        self.dev_ds = self.dev_ds.prefetch(buffer_size=AUTOTUNE)
        
        options = tf.data.Options()
        options.experimental_distribute.auto_shard_policy = AutoShardPolicy.DATA       
        self.train_ds = self.train_ds.with_options(options)
        self.dev_ds = self.dev_ds.with_options(options)
                       
    def customStandardization(self, input_data: tf.Tensor):
        """
        Perform custom standardization on input data.

        Args:
            input_data (tf.Tensor): Input tensor.

        Returns:
            tuple: Tuple containing split text and tags.
        """
        data = tf.strings.split(input_data, sep='<TEXT_ENDS_HERE>', name='split_text_tags')
        rt = tf.RaggedTensor.from_nested_row_lengths(data.flat_values, data.nested_row_lengths())
        tokens = rt.flat_values[::2]
        tags = tf.cast(tf.strings.to_number(tf.strings.split(rt.flat_values[1::2], ',')), tf.int64)
        tokens = tf.strings.lower(tokens, encoding='utf-8')
        return tokens, tags

    def preprocess_text(self, text: tf.Tensor, tags: tf.Tensor):
        """
        Preprocesses text and tags.

        Args:
            text (tf.Tensor): Input text tensor.
            tags (tf.Tensor): Input tags tensor.

        Returns:
            tuple: Tuple containing preprocessed text and tags.
        """
        word_idxs, attention_masks_idxs, tags = tf.py_function(
                                    func=self.tokenize_batch,
                                    inp=[text, tags],
                                    Tout=(tf.int64, tf.int64, tf.int64)
                                )
        return tf.expand_dims(word_idxs, axis=0), tf.expand_dims(attention_masks_idxs, axis=0), tf.expand_dims(tags, axis=0)

    def tokenize_batch(self, batch_texts, batch_tags):
        """
        Tokenizes batch of texts and matches labels.

        Args:
            batch_texts: Batch of texts.
            batch_tags: Batch of tags.

        Returns:
            tuple: Tuple containing tokenized word indices and tokens.
        """
        word_idxs = []
        tags_idxs = []
        attention_masks_idxs = []
        for text, tags in zip(batch_texts.numpy(), batch_tags.numpy()):
            res = self.tokenize_and_match_labels(text, tags)
            word_idxs.append(res[0])
            attention_masks_idxs.append(res[1])
            tags_idxs.append(res[2])
        return word_idxs, attention_masks_idxs, tags_idxs

    def tokenize_and_match_labels(self, text, tags):
        """
        Tokenizes input text and matches labels.

        Args:
            text: Input text.
            tags: Input tags.

        Returns:
            tuple: Tuple containing tokenized word indices and tokens.
        """
        # Create tags_ with [0] at the beginning and end
        tags_ = [0] + list(tags) + [0]
        
        # Tokenize the input text
        tokenizer_results = self.tokenizer.preprocess_sentences([text.decode('utf-8')])
        
        # Get token IDs from the tokenizer output
        token_ids = tokenizer_results['input_ids'][0]
        attention_masks = tokenizer_results['attention_masks'][0]
        
        # Create final_tags by repeating each tag for each token in token_ids
        final_tags = [tag if i == 0 else tag + 1 for token_id, tag in zip(token_ids, tags_) for i, _ in enumerate(token_id)]
        
        # Flatten token_ids
        token_ids = [t for token in token_ids for t in token]

        # Apply padding to token_ids and final_tags
        token_ids = self.padwordsIdxs(token_ids)
        attention_masks = self.padwordsIdxs(attention_masks)
        final_tags = self.padwordsIdxs(final_tags)
        
        return token_ids, attention_masks, final_tags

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
