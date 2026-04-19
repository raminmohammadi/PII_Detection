import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as tf_text

from NERBert_assets import *

def get_model(bert_model_name: str,
              seqLen: int,
              n_tags: int):
    """Builds an NER Model with body as BERT pretrained model and head as a classifer with # classes = # NER tags."""
    
    # selecting preprocessor and encoder as per `ber_model_name`
    tfhub_handle_preprocess = BERT_PREPROCESSORS[bert_model_name]
    tfhub_handle_encoder = BERT_MODELS[bert_model_name]

    #Input Layer
    raw_text_input = tf.keras.layers.Input(shape=(), dtype=tf.string, name='raw_text_input')

    # Tokenize the text to word pieces.
    bert_preprocess = hub.load(tfhub_handle_preprocess)
    tokenizer = hub.KerasLayer(bert_preprocess.tokenize, name='BERT_tokenizer')
    tokens = [tokenizer(raw_text_input)]
    packer = hub.KerasLayer(bert_preprocess.bert_pack_inputs,
                            arguments=dict(seq_length=seqLen),
                            name='BERT_packer')
    encoder_inputs = packer(tokens)

    # BERT Encoder Model as Keras Layer
    encoder = hub.KerasLayer(tfhub_handle_encoder, trainable=True, name='BERT_encoder')
    outputs = encoder(encoder_inputs)
    
    net = outputs['sequence_output']
    net = tf.keras.layers.Dropout(0.1)(net)
    net = tf.keras.layers.Dense(units=n_tags, activation=None, name='classifier')(net)

    return tf.keras.Model(raw_text_input, net)