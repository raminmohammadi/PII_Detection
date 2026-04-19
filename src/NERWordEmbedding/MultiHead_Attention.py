import os, glob, ast, sys
import numpy as np
from dataclasses import dataclass
import pandas as pd
import tensorflow as tf
from tqdm import tqdm
import logging, warnings
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dropout, Dense, Layer, Embedding


def get_angles(pos, i, d):
    """
    @pos: int, Position of an object in the input sequence, 
    @i: int, indicating the dimension of the positional encoding - 0 through legth of vecotr (number of words)
    @d: int, Dimension of the output embedding space
    @does: calculate the angle of a given word based on its index using (pos / 10000^(2*i/d))
    """
    return (pos / 10000**(2*i/d))

def create_padding_mask(seq): 
    """
    Arguments:
        seq -- (n, m) matrix
    
    Returns:
        mask -- (n, 1, 1, m) binary tensor
        
    """
    
    seq = tf.cast(tf.math.equal(seq, 0), tf.float32)
    return seq[:, tf.newaxis, tf.newaxis, :] 


def positional_encoding(positions, d):
    """
    @positions - maximum number of positions to encode
    @d encoding size
    @does: creates a matrix of postion * d. The sine and cosine functions have values in [-1, 1],
    which keeps the values of the positional encoding matrix in a normalized range.
    As the sinusoid for each position is different, you have a unique way of encoding
    each position.You have a way of measuring or quantifying the similarity between different
    positions, hence enabling you to encode the relative positions of words.
    """    
    angle_rads = get_angles(np.arange(positions)[:, np.newaxis],
                            np.arange(d)[np.newaxis, :],
                            d)
    
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    pos_encoding = angle_rads[np.newaxis, ...]
    return tf.cast(pos_encoding, dtype=tf.float32)

def positional_encoding(length, depth):
    """
    @length: int, number words within the predefined vocabulary
    @depth: int, maximum number of positions within a document/text. Per paper: 
    The positional encodings have the same dimension dmodel as the embeddings,
    so that the two can be summed. 
    """
    depth = depth/2

    positions = np.arange(length)[:, np.newaxis]     # (seq, 1)
    depths = np.arange(depth)[np.newaxis, :]/depth   # (1, depth)

    angle_rates = 1 / (10000**depths)         # (1, depth)
    angle_rads = positions * angle_rates      # (pos, depth)

    pos_encoding = np.concatenate(
      [np.sin(angle_rads), np.cos(angle_rads)],
      axis=-1) 

    return tf.cast(pos_encoding, dtype=tf.float32)


def FullyConnected(inner_layer_dim, embedding_dim):
    """
    @inner_layer_dim: int, inner-layer has dimensionality. default = 2048
    @embedding_dim: int, dimensionality of input and output. default = d_model = 512
    @does: Generate a fully connected network. 
    """
    return tf.keras.Sequential([
        Dense(inner_layer_dim, activation = 'relu'),
        Dense(embedding_dim)
    ])
    
    
class EncoderLayer(tf.keras.layers.Layer):
     
    """
    Encoder part starts with multiheadattention- when given same input for Query,key,values(q,k,v)
    becomes a self attention model. followed by layer norm of residual connections 
    (normalized_output_1 and normalized_output_2 in call method)
    @embedding_dim: int, output dimension of the embedding layer
    @num_heads: int, Number of attention heads within each attention layer
    @fully_connected_dim: int, number of nodes within fully connected layer
    @dropout_rate: float, indicating the dropOut ratio
    @layernorm_eps: float, Normalization layer epsilons' value
    """   
    def __init__(self, embedding_dim, num_heads, fully_connected_dim,
                 dropout_rate = 0.3, layernorm_eps = 1e-6):
        super(EncoderLayer, self).__init__()
        self.num_heads = num_heads
        self.multihead_attention = MultiHeadAttention(num_heads = num_heads,
                                                      key_dim = embedding_dim)
        
        self.fully_connected = FullyConnected(fully_connected_dim, embedding_dim)
        self.layerNorm1 = LayerNormalization(epsilon = layernorm_eps)
        self.add1 = tf.keras.layers.Add()
        self.layerNorm2 = LayerNormalization(epsilon = layernorm_eps)
        self.add2 = tf.keras.layers.Add()
        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)
    
    def call(self, x, training):
        
        """
        @x is a tensor of input size  (batch_size, seq_len)
        @training is a boolean value for dropout layer to be active while training and not in predicting 
        @mask - takes the dimensions of x, to determine padding is not part of input.
        
        output shape - (batch_size, input_seq_len, embedding_dim)
        
        """        
        attention_output, attention_scores = self.multihead_attention(x, x, x,
                                                                      return_attention_scores = True)
        
        attention_output = self.dropout1(attention_output, training = training)
        add_output1 = self.add1([x, attention_output])
        normalized_output_1 = self.layerNorm1(add_output1)
        
        ffn_output = self.fully_connected(normalized_output_1)
        ffn_output = self.dropout2(ffn_output, training = training)
        add_output2 = self.add2([ffn_output, normalized_output_1])
        normalized_output_2 = self.layerNorm1(add_output2)
        
        return normalized_output_2
    
    
    

class Encoder(tf.keras.layers.Layer):
    """
    The encoder architecture starts by adding embedding to the positional encoding of the embedding layer
    @num_layers: int, Number of attention layers - eg. paper default is 6
    @embedding_dim: int, output dimension of the embedding layer
    @num_heads: int, Number of attention heads within each attention layer
    @fully_connected_dim: int, number of nodes within fully connected layer
    @input_vocab_size: int, number words within the predefined vocabulary
    @maximum_position_encoding: int, maximum number of positions within a document/text. Per paper: To facilitate 
    these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of
    dimension dmodel = 512.
    @dropout_rate: float, indicating the dropOut ratio
    @layernorm_eps: float, Normalization layer epsilons' value
    """
    def __init__(self, num_layers, embedding_dim, num_heads, fully_connected_dim, input_vocab_size, 
                 maximum_position_encoding, dropout_rate = 0.3, layernorm_eps = 1e-6):
        
        
        super(Encoder, self).__init__()
        
        self.num_layers = num_layers
        self.embedding_dim = embedding_dim
        
        self.embedding = Embedding(input_dim = input_vocab_size,
                                   output_dim = embedding_dim, 
                                   trainable = True)
        
        self.pos_encoding = positional_encoding(length = input_vocab_size,
                                               depth = maximum_position_encoding)
        # self.pos_encoding = positional_encoding(max_len = input_vocab_size,
        #                                d_model = maximum_position_encoding)
        
        self.enc_layers = [EncoderLayer(embedding_dim = embedding_dim, num_heads = num_heads,
                                        fully_connected_dim = fully_connected_dim, dropout_rate = dropout_rate,
                                        layernorm_eps = layernorm_eps) for _ in range(num_layers)]
        
        self.dropout = Dropout(dropout_rate)
        
        
    def call(self, x, training):
        
        """
        @x is a tensor of input size  (batch_size, seq_len)
        @training is a boolean value for dropout layer to be active while training and not in predicting 
        @mask - takes the dimensions of x, to determine padding is not part of input.
        
        output shape - (batch_size, input_seq_len, embedding_dim)
        
        """
        seq_length = tf.shape(x)[1]
        x = self.embedding(x)
        
        # original transformer paper section 3.4 - 
        # https://papers.nips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf
        # not explained by google why do we use sqrt(model)
        # this is not required but It is to make the positional encoding relatively smaller. 
        # This means the original meaning in the embedding vector won’t be lost when we add them together.  
        # This factor sets the relative scale of the embedding and positonal_encoding.
        x *= tf.math.sqrt(tf.cast(self.embedding_dim, tf.float32))
        # adding scaled embedding to positional embedding
        x += self.pos_encoding[tf.newaxis, :seq_length, :]
        x = self.dropout(x, training = training)
        
        for i in range(self.num_layers): 
            x = self.enc_layers[i](x, training = training)
        return x

        
class MultiHeadAttentionModel(tf.keras.Model):
    """
    this impliments encoder(self attention) architecture from transformer paper "Attention is all you need"
    followed by a couple of dense layers to learn features from attention architecture. 
    outputs - prob of belonging to a class (batch_size, 1)
    @num_layers: int, Number of attention layers - eg. paper default is 6
    @embedding_dim: int, output dimension of the embedding layer
    @num_heads: int, Number of attention heads within each attention layer
    @fully_connected_dim: int, number of nodes within fully connected layer
    @input_vocab_size: int, number words within the predefined vocabulary
    @maximum_position_encoding: int, maximum number of positions within a document/text. Per paper: To facilitate 
    these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of
    dimension dmodel = 512.
    @ks_vocab: list, list of all vocabularies developed/found over the training dataset
    @dropout_rate: float, indicating the dropOut ratio
    @layernorm_eps: float, Normalization layer epsilons' value
    """  
    
    def __init__(self, num_tags, num_layers, embedding_dim, num_heads, fully_connected_dim, 
                 maximum_position_encoding, ks_vocab, dropout_rate = 0.3, layernorm_eps = 1e-6):
        super(MultiHeadAttentionModel, self).__init__()
        
        
        # self.vectorizer_layer = TextVectorization(vocabulary = ks_vocab,
        #                                           output_mode='int',
        #                                           output_sequence_length = maximum_position_encoding)

            
        self.encoder = Encoder(num_layers = num_layers, embedding_dim = embedding_dim,
                               num_heads = num_heads, fully_connected_dim = fully_connected_dim,
                               maximum_position_encoding = maximum_position_encoding,
                               dropout_rate = dropout_rate, layernorm_eps = layernorm_eps,
                               input_vocab_size = len(ks_vocab))
        
        self.gbap = tf.keras.layers.GlobalAveragePooling1D()
        self.fc1 = Dense(32, activation = 'tanh')
        self.fc2 = Dense(num_tags, activation = 'softmax')
        self.training = True
        
    def call(self, batch):
        # x = self.vectorizer_layer(batch)
        x = self.encoder(batch, training = self.training)
        x = self.gbap(x)
        
        x = self.fc1(x)
        x = self.fc2(x)
        return x
    