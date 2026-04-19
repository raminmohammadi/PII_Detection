
import tensorflow_transform as tft
import tensorflow as tf
from NERCharCase_embeddings import CharEmbedding, CaseEmbedding

# Keys
_LABEL_KEY = 'entities'
_TEXT_KEY = 'text'
pad_char = 'PAD'
oov_char = 'UNK'
Slength = 32
Wlength = 12

case2Idx = {'numeric': 1, 'allLower':2, 'allUpper':3, 'initialUpper':4,
            'mainly_numeric':5, 'contains_digit': 6, 'UNK':7, 'PAD':0}

characters_list = " 0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,-_()[]{}!?:;#'\"/\\%$`&=*+@^~|><"
char_list = tf.constant([char.encode() for char in characters_list])
char_idx = tf.constant(list(range(2, len(characters_list)+2)), dtype=tf.int64)

init = tf.lookup.KeyValueTensorInitializer(char_list, values=char_idx)
char_table = tf.lookup.StaticVocabularyTable(
                init,
                num_oov_buckets=1,
                name = 'lookup')

@tf.function
def pad_character_tensors(characters: tf.Tensor, Wlength = 12):
    
    # Input tensor
    # input_tensor = tf.constant(characters)
    # Calculate the amount of padding needed on each side
    pad_length = Wlength - tf.shape(characters)[0]
    # Use tf.pad to pad the input tensor
    padded_tensor = tf.pad(characters, paddings=[[0, pad_length]], constant_values=0)
    return padded_tensor


# def get_index(inputs: tf.Tensor):
#     # Create a dictionary mapping characters to their indices in char_list
#     char_to_idx = {char.encode(): idx+2 for idx, char in enumerate(characters_list)}
#     char_to_idx['PAD'.encode()] = 0
#     char_to_idx['UNK'.encode()] = 1
#     char_indices_inner = []
#     for char in inputs:
#         try:
#             char_indices_inner.append(char_to_idx[char.numpy()])
#         except:
#             char_indices_inner.append(char_to_idx['UNK'.encode()])
#     return tf.constant(char_indices_inner, dtype=tf.int64, shape = [1, ])


def get_index(inputs: tf.Tensor):
    # Create a dictionary mapping characters to their indices in char_list
    char_to_idx = {char.encode(): idx+2 for idx, char in enumerate(characters_list)}
    char_to_idx['PAD'.encode()] = 0
    char_to_idx['UNK'.encode()] = 1
    char_indices_inner = []
    for char in inputs:
        try:
            char_indices_inner.append(char_to_idx[char.numpy()])
        except:
            char_indices_inner.append(char_to_idx['UNK'.encode()])
            
    if len(char_indices_inner) < Wlength:
        char_indices_inner.extend([char_to_idx['PAD'.encode()]] * (Wlength - len(char_indices_inner)))
    else:
        char_indices_inner = char_indices_inner[:Wlength]
    return tf.constant(char_indices_inner, dtype=tf.int64, shape = [1, Wlength])

# @tf.function
# def word_to_char(text):
       
#     # Split Sentence into words and then characters
#     word_characters = tf.strings.unicode_split(tf.strings.split(text), input_encoding='UTF-8')
#     char_indices = tf.map_fn(get_index, word_characters, fn_output_signature=tf.TensorSpec(shape=(1, Wlength),
#                                                                                            dtype=tf.int64,
#                                                                                            name=None))

#     # mapped = tf.map_fn(pad_character_tensors, char_indices)

#     # char_indices = tf.ragged.map_flat_values(lambda x: get_index(x), word_characters)

#     return word_characters

@tf.function
def word_to_char(text):
       
    # Split Sentence into words and then characters
    word_characters = tf.strings.unicode_split(tf.strings.split(text), input_encoding='UTF-8')
    with tf.init_scope():
        init = tf.lookup.KeyValueTensorInitializer(
                keys=tf.constant([x for x in list(characters_list)]),
                values=tf.constant(list(range(2, len(characters_list) + 2)), dtype=tf.int64))
        table = tf.lookup.StaticVocabularyTable(
            init, num_oov_buckets = 1, experimental_is_anonymous = True)    
        
    rt = tf.RaggedTensor.from_nested_row_lengths(word_characters.flat_values, word_characters.nested_row_lengths())
    char_indices = table[word_characters.flat_values]
    return char_indices


def preprocessing_fn(inputs):
    outputs = {}
    outputs['text_chars'] = word_to_char(inputs['text'])
    outputs['text'] = inputs['text']
    outputs['entities'] = inputs['entities']
    return outputs
